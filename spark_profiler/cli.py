import argparse
import json
import os
import re
import sqlite3
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import detectors, collector, dashboard, memory_budget, startup_parser, trace_analyzer, weight_ledger


def ids(value):
    return tuple(int(i.strip().lstrip('L')) for i in value.split(',') if i.strip())


def write_report(out,report):
    out.mkdir(exist_ok=True,parents=True)
    (out/'report.json').write_text(json.dumps(report,allow_nan=False))
    (out/'report.html').write_text(dashboard.render(report))
    trace = report['trace']
    db = sqlite3.connect(out/'summary.sqlite')
    try:
        with db:
            db.execute('BEGIN')
            for name,rows in dict(detectors=report.get("detectors",[]),kernels=trace['rows'],buckets=trace['buckets'],pairs=trace['pairs'],
                                  layers=report['weights']['layers'],phases=report['startup'].get('phases',[]),
                                  summary=[{k:v for k,v in trace.items() if isinstance(v,(float,int))}]).items():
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
    args = parser.parse_args()
    if args.action=='serve':
        handler = partial(SimpleHTTPRequestHandler,directory=args.report_dir)
        with ThreadingHTTPServer((args.host,args.port),handler) as http:
            http.serve_forever()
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
