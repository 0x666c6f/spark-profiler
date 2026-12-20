import argparse
import json
import os
import re
import sqlite3
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import detectors, collector, dashboard, memory_budget, monitoring, startup_parser, trace_analyzer, weight_ledger


def ids(value):
    return tuple(int(i.strip().lstrip('L')) for i in value.split(',') if i.strip())


def monitoring_rows(mon):
    if not mon:
        return {}
    nodes = [mon['ab']['a'],mon['ab']['b']] if mon.get('ab') else [mon['node']]
    rows = dict(mtp_buckets=[dict(node=n['label'],bucket=k,**v) for n in nodes if n['mtp'].get('available')
                             for k,v in n['mtp']['buckets'].items()],
                ttft_segments=[dict(node=n['label'],source=n['ttft']['source'],segment=k,**v) for n in nodes if n.get('ttft')
                               for k,v in n['ttft']['segments'].items()])
    if mon.get('ab'):
        rows['ab_deltas'] = mon['ab']['rows']
    return rows


def write_tables(path,tables):
    db = sqlite3.connect(path)
    try:
        with db:
            db.execute('BEGIN')
            for name,rows in tables.items():
                db.execute(f'DROP TABLE IF EXISTS {name}')
                keys = list(dict.fromkeys(k for row in rows for k in row))
                if not keys:
                    continue
                columns = ','.join('"'+k+'"' for k in keys)
                db.execute(f'CREATE TABLE {name} ({columns})')
                db.executemany(f'INSERT INTO {name} VALUES ({",".join("?" for k in keys)})',
                               [[json.dumps(r[k]) if isinstance(r.get(k),(dict,list)) else r.get(k) for k in keys] for r in rows])
    finally:
        db.close()


def write_report(out,report):
    out.mkdir(exist_ok=True,parents=True)
    (out/'report.json').write_text(json.dumps(report,allow_nan=False))
    (out/'report.html').write_text(dashboard.render(report))
    trace = report['trace']
    write_tables(out/'summary.sqlite',dict(detectors=report.get("detectors",[]),kernels=trace['rows'],buckets=trace['buckets'],pairs=trace['pairs'],
                                          layers=report['weights']['layers'],phases=report['startup'].get('phases',[]),
                                          summary=[{k:v for k,v in trace.items() if isinstance(v,(float,int))}],
                                          **monitoring_rows(report.get('monitoring'))))


def write_compare(out,report):
    out.mkdir(exist_ok=True,parents=True)
    ab = report['monitoring']['ab']
    (out/'report.json').write_text(json.dumps(report,allow_nan=False))
    (out/'report.html').write_text(dashboard.render(report))
    for key in ('a','b'):
        (out/f'snapshot-{key}.json').write_text(json.dumps(ab[key],allow_nan=False,indent=1))
    write_tables(out/'summary.sqlite',monitoring_rows(report['monitoring']))


def node_summary(args,key,node,label):
    """Snapshot > local telemetry > Prometheus for one side of a comparison."""
    breakdown = monitoring.load_breakdown(getattr(args,'memory_'+key,None))
    snapshot, telemetry = getattr(args,'snapshot_'+key,None), getattr(args,'telemetry_'+key,None)
    if snapshot:
        summary = monitoring.load_snapshot(snapshot,key=='b')
        summary['label'] = label or summary.get('label')
        if breakdown:
            summary['host_ram'] = monitoring.host_ram(breakdown=breakdown,**_ram_bytes(summary['host_ram']))
        return summary
    if telemetry:
        return monitoring.local_summary(monitoring.load_records(telemetry),node,label,args.nominal_k,breakdown)
    if not args.prom_url:
        return monitoring.empty_summary(node,label,'No --prom-url, snapshot or telemetry supplied',args.nominal_k)
    return monitoring.prom_summary(args.prom_url,node,label,monitoring.parse_duration(args.window),
                                   monitoring.parse_duration(args.step),args.end,args.nominal_k,breakdown,args.timeout)


def _ram_bytes(ram):
    gib = lambda v: v*2**30 if v is not None else None
    return dict(total=gib(ram.get('mem_total_gib')),available=gib(ram.get('mem_available_gib')),
                min_available=gib(ram.get('min_available_gib')),source=ram.get('source'))


def monitoring_args(p,ab):
    p.add_argument('--prom-url',default=None if not ab else os.getenv('SPARK_PROM_URL','http://127.0.0.1:9090'),
                   help='Prometheus base URL (read-only GET queries)')
    p.add_argument('--window',default='1h',help='lookback, e.g. 30m, 1h, 1d')
    p.add_argument('--step',default='30s',help='query_range step aligned with concurrency')
    p.add_argument('--end',type=float,help='window end as Unix seconds (default now)')
    p.add_argument('--nominal-k',type=float,default=monitoring.NOMINAL_K,help='nominal MoE top-k')
    p.add_argument('--timeout',type=float,default=10)
    p.add_argument('--node-b',default='spark-b')
    p.add_argument('--label-a')
    p.add_argument('--label-b')
    for key in ('a','b'):
        p.add_argument(f'--snapshot-{key}',type=Path,help='offline node summary JSON (snapshot-*.json or report.json)')
        p.add_argument(f'--telemetry-{key}',type=Path,help='local JSON/JSONL telemetry or capture directory')
        p.add_argument(f'--memory-{key}',type=Path,help='weights/KV/scratch JSON or report.json for the RAM breakdown')


def print_compare(ab):
    a,b = ab['a']['label'],ab['b']['label']
    print(f"{'Metric':40} {a[:18]:>18} {b[:18]:>18}  Δ (A vs B)")
    for r in ab['rows']:
        f = lambda v: '—' if v is None else f'{v:.4g}'
        mark = {'a':' ◀ A','b':' ▶ B'}.get(r['better'],'')
        print(f"{(r['group']+' · '+r['metric'])[:40]:40} {f(r['a']):>18} {f(r['b']):>18}  {r['badge']}{mark}")
    for n in (ab['a'],ab['b']):
        for e in n.get('errors') or []:
            print(f"note [{n['label']}]: {e}")


def main():
    parser = argparse.ArgumentParser(prog='spark-prof')
    sub = parser.add_subparsers(dest='action',required=True)
    sub.add_parser('startup').add_argument('--log',required=True)
    server = sub.add_parser('serve')
    server.add_argument('--host',choices=['127.0.0.1'],default='127.0.0.1')
    server.add_argument('--port',type=int,default=8787)
    server.add_argument('--report-dir',required=True)
    live = sub.add_parser('capture')
    live.add_argument('--mode',choices=['sample','vllm','perf','nsys'],default='sample')
    live.add_argument('--duration',type=float,default=10)
    live.add_argument('--port',type=int,default=8000)
    live.add_argument('--out-dir',required=True)
    live.add_argument('command',nargs=argparse.REMAINDER)
    ab = sub.add_parser('compare',help='Spark A vs Spark B serving telemetry (read-only Prometheus or offline snapshots)')
    ab.add_argument('--node-a',default='spark-a')
    monitoring_args(ab,True)
    ab.add_argument('--out-dir',type=Path,required=True)
    for name in ('weights','sensitivity','analyze'):
        p = sub.add_parser(name)
        if name != "sensitivity":
            p.add_argument("--profile",choices=("prod","stock"),default="prod")
        p.add_argument('--model-dir',type=Path,required=True)
        p.add_argument('--protect-layers',type=ids,default=os.getenv('MOE_3BIT_PROTECT_LAYERS','0,1,26,27'),help='zero-based MoE ordinals')
        p.add_argument('--candidate',type=ids,default=weight_ledger.REFERENCE,help='global pattern indices')
        p.add_argument('--scores',help='offline plugin JSON keyed by global layer with Hessian, NMSE or KL measurements')
        p.add_argument('--prune',type=float,default=.35)
        p.add_argument('--shortlist',type=int,default=40704)
        p.add_argument('--mtp',action=argparse.BooleanOptionalAction,default=True)
        p.add_argument('--q2',action=argparse.BooleanOptionalAction,default=True)
        if name=='sensitivity':
            p.add_argument('--measure',type=Path,help='Run offline GB10 calibration and Humming audit in this output directory')
    p.add_argument('--live-request',type=Path,help='HTTP usage and timings for measured-only reporting')
    p.add_argument('--trace',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    for flag in ('prefill-profile','kernels','startup-log'):
        p.add_argument('--'+flag,type=Path)
    p.add_argument('--meminfo',default='/proc/meminfo')
    p.add_argument('--kv-bytes',type=int,default=16*2**30)
    p.add_argument('--tokens',type=int)
    p.add_argument('--node',default='spark-a',help='Prometheus target label of the analyzed node')
    p.add_argument('--telemetry',type=Path,help='local JSON/JSONL telemetry or capture directory')
    p.add_argument('--ab-compare',action='store_true',help='add a Spark A vs B comparison (A is --node)')
    monitoring_args(p,False)
    args = parser.parse_args()
    if args.action=='serve':
        handler = partial(SimpleHTTPRequestHandler,directory=args.report_dir)
        with ThreadingHTTPServer((args.host,args.port),handler) as http:
            http.serve_forever()
        return
    if args.action=='compare':
        a = node_summary(args,'a',args.node_a,args.label_a)
        b = node_summary(args,'b',args.node_b,args.label_b)
        report = dict(kind='ab_compare',monitoring=dict(node=a,ab=monitoring.compare(a,b)))
        write_compare(args.out_dir,report)
        print_compare(report['monitoring']['ab'])
        print(f"\nWrote {args.out_dir/'report.json'} and {args.out_dir/'report.html'}")
        return
    if args.action=='capture':
        command = args.command
        return collector.capture(args.out_dir,args.port,args.duration,args.mode,
                                 command[1:] if command[:1]==['--'] else command)
    if args.action=='startup':
        print(json.dumps(startup_parser.parse(args.log),indent=2))
        return
    if args.action=='sensitivity' and args.measure:
        import subprocess
        import sys
        args.measure.mkdir(parents=True,exist_ok=True)
        subprocess.run([sys.executable,'-B',Path(__file__).resolve().with_name('run_audit.py'),
                        args.model_dir.resolve()],cwd=args.measure,check=True)
        args.scores=args.measure/'sensitivity_scores.json'
    w = weight_ledger.ledger(args.model_dir,args.protect_layers,args.prune,args.scores,args.candidate,
                             args.shortlist,args.mtp,args.q2,getattr(args,"profile","prod"))
    if args.action=='sensitivity' and args.scores:
        scores=w['comparison']['local_scores']
        source=Path(args.scores).with_name('server.log')
        if source.exists() and 'pattern' in scores.get('provenance',{}):
            from .live import protection
            print(json.dumps(protection(scores,startup_parser.parse(source))))
            return
    if args.action!='analyze':
        print(json.dumps(w if args.action=='weights' else w['comparison']))
        return
    def sibling(explicit,name):
        path = args.trace.with_name(name)
        return explicit or (path if path.exists() else None)
    profile = sibling(args.prefill_profile,'prefill_profile.json')
    kernels = sibling(args.kernels,'kernels.json')
    log = sibling(args.startup_log,'server_startup.log')
    profile = json.loads(profile.read_text()) if profile else {}
    tokens = re.search(r'(\d+) execute',profile.get('scope',''))
    count = args.tokens if args.tokens is not None else int(tokens[1]) if tokens else None
    trace = trace_analyzer.analyze(args.trace,profile,json.loads(kernels.read_text()) if kernels else [],
                                   json.loads((args.model_dir/'params.json').read_text()),count)
    report = dict(weights=w,trace=trace,profile=profile,startup=startup_parser.parse(log) if log else {},
                  memory=memory_budget.budget(w,profile,args.meminfo,args.kv_bytes,count))
    target = weight_ledger.ledger(args.model_dir,mtp=args.mtp) if args.profile=="stock" else w
    if args.prom_url or args.telemetry or args.snapshot_a:
        args.telemetry_a = args.telemetry
        node = node_summary(args,'a',args.node,args.label_a)
        if not args.memory_a:
            # Pair live RAM with the modeled weights / KV / scratch split from memory_budget.
            m, ram = report['memory'], _ram_bytes(node['host_ram'])
            if ram['total'] is None:
                ram = dict(total=m['total'],available=m['available'],min_available=None,source='meminfo')
            node['host_ram'] = monitoring.host_ram(breakdown=memory_budget.ram_breakdown(m),**ram)
        report['monitoring'] = dict(node=node,ab=monitoring.compare(node,node_summary(args,'b',args.node_b,args.label_b))
                                    if args.ab_compare else None)
    report["detectors"] = detectors.detect(report,target)
    if args.live_request:
        from .live import measured
        measured(report,json.loads(args.live_request.read_text()))
    write_report(args.out_dir,report)
    print(json.dumps({k:v for k,v in trace.items() if isinstance(v,(float,int))},indent=2))
    print(f"\nOptimization Detectors ({args.profile})")
    print(f"{'Status':10} {'Severity':9} {'Opportunity':40} Estimated impact")
    for d in report['detectors']:
        print(f"{d['status']:10} {d['severity']:9} {d['title']:40} {d['estimated_impact']}")
