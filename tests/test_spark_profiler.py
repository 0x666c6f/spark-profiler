import json
import math
import unittest
from decimal import Decimal
from pathlib import Path

from spark_profiler.memory_budget import budget
from spark_profiler.startup_parser import parse
from spark_profiler.trace_analyzer import analyze, sweep, cpu_report
from spark_profiler.weight_ledger import ledger

ROOT = Path(__file__).resolve().parents[1]

SAMPLE = ROOT/'samples/nemochonk-8k-prefill'


def setUpModule():
    import tempfile
    import struct
    global MODEL, TRACE
    folder = tempfile.TemporaryDirectory(dir=ROOT)
    unittest.addModuleCleanup(folder.cleanup)
    MODEL = Path(folder.name)
    TRACE = MODEL / 'trace.json'
    with (SAMPLE / 'events.jsonl').open() as stream:
        names = json.loads(next(stream))
        events = [dict(ph='X', name=names[i], cat=cat, ts=ts, dur=dur, pid=pid, tid=tid,
                       args=dict(correlation=corr, grid=grid))
                  for i, cat, ts, dur, pid, tid, corr, grid in map(json.loads, stream)]
    TRACE.write_text(json.dumps(dict(traceEvents=events)))

    pattern = 'M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-'
    params = dict(hybrid_layer_pattern=pattern, dim=3072, vocab_size=262144,
                  n_heads=32, n_kv_heads=8, head_dim=128, dsa=dict(head_dim=128),
                  residual=dict(wide_residual=dict(num_residuals=4)),
                  moe=dict(num_experts=512, num_experts_per_tok=10,
                           expert_hidden_dim=4096, expert_latent_dim=768),
                  gdp=dict(n_qk_heads=16, qk_head_dim=128, n_v_heads=32,
                           v_head_dim=128, num_householder=1))
    (MODEL / 'params.json').write_text(json.dumps(params))
    # Sparse shard exercises real offsets and byte accounting without model data.
    shard = MODEL / 'consolidated-001.safetensors'
    header = {}
    offset = 0
    for i, kind in enumerate(pattern):
        if kind == 'E':
            size = 512 * 4096 * 768
            header[f'layers.{i-1}.mlp.experts.weight'] = dict(
                shape=[512,4096,768], dtype='U8', data_offsets=[offset, offset+size])
            offset += size
    total = offset + 2 * 262144 * 3072
    header['output.weight'] = dict(shape=[262144,3072], dtype='BF16', data_offsets=[offset,total])
    data = json.dumps(header).encode()
    with shard.open('wb') as stream:
        stream.write(struct.pack('<Q', len(data)) + data)
        stream.truncate(8 + len(data) + total)
    index = dict(metadata=dict(total_size=total), weight_map={k: shard.name for k in header})
    (MODEL / 'consolidated.safetensors.index.json').write_text(json.dumps(index))


class SweepTests(unittest.TestCase):
    def test_duplicates_and_triples(self):
        intervals = [(0,10,'A'),(2,7,'A'),(4,12,'B'),(7,9,'C'),(12,13,'B'),(20,21,'D')]
        r = sweep(intervals)
        self.assertEqual(r['gpu_wall_ms'],14/1e6)
        self.assertEqual(r['gaps'],[(13,20)])
        self.assertEqual(r['total_overlap_ms'],13/1e6)
        self.assertEqual({x['name']:round(x['exclusive_ms']*1e6) for x in r['rows']},
                         dict(A=4,B=3,C=0,D=1))
        self.assertEqual([x['ms'] for x in r['pairs']],[6e-6,2e-6,2e-6])
        for x in r['rows']:
            removed = sweep(i for i in intervals if i[2]!=x['name'])
            self.assertAlmostEqual(r['gpu_wall_ms']-removed['gpu_wall_ms'],x['incremental_wall_ms'])

    def test_threshold_and_nested_cpu(self):
        r = cpu_report([(0,20000,'outer',1,'cpu_op'),(5000,13000,'cudaStreamSynchronize',1,'cuda_runtime')],
                       [(0,5000),(6000,13000)])
        self.assertEqual(r['gap_count'],1)
        self.assertEqual(r['cause_ms'],{'sync_stall':.007})
        self.assertEqual(r['ops'][0]['self_ms'],.012)

    def test_real_trace(self):
        profile = json.loads((SAMPLE/'prefill_profile.json').read_text())
        result = analyze(TRACE,profile,[],
                         json.loads((MODEL/'params.json').read_text()))
        self.assertEqual(result['reconciliation_ns'],0)
        self.assertLessEqual(result['gpu_wall_ms'],result['summed_kernel_ms'])
        for row in result['rows']+result['buckets']:
            self.assertLessEqual(row['exclusive_ms'],row['incremental_wall_ms'])
            self.assertLessEqual(row['incremental_wall_ms'],row['summed_ms'])
        self.assertEqual(result['section_ns'],{k:v['ns'] for k,v in profile['groups'].items()})
        for row in result['buckets']:
            key = row['name'].replace('LM head / Q2 / MTP','LM head GEMM')
            self.assertEqual(round(row['summed_ms']*1e6),profile['detail_ns'][key])
        # Independent sorted interval merge.
        events = json.loads((TRACE).read_text(),parse_float=Decimal)['traceEvents']
        end = wall = 0
        for a,b in sorted((e['ts'],e['ts']+e['dur']) for e in events if e.get('cat')=='kernel'):
            wall += max(0,b-max(end,a))
            end = max(end,b)
        self.assertEqual(float(wall/1000),result['gpu_wall_ms'])


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = ledger(MODEL)

    def test_inventory(self):
        index = json.loads((MODEL/'consolidated.safetensors.index.json').read_text())
        self.assertEqual(self.w['on_disk_bytes'],index['metadata']['total_size'])
        self.assertEqual(self.w['tensors'].keys(),index['weight_map'].keys())
        for row in self.w['tensors'].values():
            self.assertEqual(row['on_disk_bytes'],math.prod(row['shape'])*{'U8':1,'BF16':2,'F32':4}[row['on_disk_dtype']])
        for group in ('formats','components'):
            self.assertEqual(sum(r['runtime_bytes'] for r in self.w[group].values()),self.w['runtime_bytes'])

    def test_overlay(self):
        layers = [r for r in self.w['layers'] if 'ordinal' in r]
        self.assertEqual(len(layers),28)
        self.assertEqual(self.w['comparison']['current_global'],[6,8,65,67])
        self.assertIsNone(self.w['comparison']['local_scores'])
        for row in layers:
            self.assertEqual(row['delta_mib'],512*2*4096*768/8/2**20)

    def test_memory(self):
        r = budget(self.w,{'GDP_peak_increment_bytes':100,'GDP_peak_less_live_output_delta_bytes':80})
        self.assertEqual(r['total'],r['free']+r['cached']+r['other_including_model'])
        self.assertEqual(r['total'],r['scenario_remaining']+r['weights']+r['kv_virtual']+100)
        self.assertIsNone(r['kv_committed'])

    def test_startup(self):
        r = parse(SAMPLE/'startup.txt')
        self.assertEqual(r['total_s'],132)
        self.assertEqual(sum(p['seconds'] for p in r['phases']),132)
        self.assertEqual(len(r['fp3']),19)
        self.assertEqual(r['marker_span_s'],24)
        self.assertEqual(r['load_seconds'],[66.59,10.28])


class IntegrationTests(unittest.TestCase):
    def test_sqlite_input(self):
        import sqlite3
        import tempfile
        from spark_profiler.trace_analyzer import read_events
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            path = Path(folder)/'trace.sqlite'
            db = sqlite3.connect(path)
            db.executescript("""
                CREATE TABLE StringIds(id,value);
                INSERT INTO StringIds VALUES(1,'kernel A');
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,demangledName,streamId,correlationId);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(2000,5250,1,7,10);
            """)
            db.close()
            event, = read_events(path)
            self.assertEqual(event['dur'],Decimal('3.25'))
            self.assertEqual(event['name'],'kernel A')

    def test_local_scores_and_candidate(self):
        import tempfile
        with tempfile.NamedTemporaryFile(dir=ROOT,mode='w') as f:
            f.write('{"6":{"source":"test fixture"}}')
            f.flush()
            w = ledger(MODEL,scores=f.name,candidate=(6,8,65,67,10))
            self.assertEqual(w['comparison']['delta_mib'],384)
            self.assertEqual(w['comparison']['local_scores']['6']['source'],'test fixture')


class DetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from spark_profiler.memory_budget import budget
        profile = json.loads((SAMPLE/'prefill_profile.json').read_text())
        cls.prod = ledger(MODEL)
        cls.report = dict(weights=cls.prod, profile=profile,
            trace=analyze(TRACE, profile, [],
                          json.loads((MODEL/'params.json').read_text())),
            memory=budget(cls.prod, profile, '/proc/meminfo', 16*2**30, 8192),
            startup=parse(SAMPLE/'startup.txt'))

    def test_production_and_exports(self):
        import sqlite3
        import tempfile
        from spark_profiler.cli import write_report
        from spark_profiler.detectors import detect
        rows = detect(self.report)
        by_id = {d['id']:d for d in rows}
        self.assertEqual(len(by_id), 8)
        self.assertEqual({d['id'] for d in rows if d['status']=='MITIGATED'},
                         {'weight_bw_waste','lm_head_mtp_bw'})
        self.assertEqual(by_id['weight_bw_waste']['evidence']['production_saved_bytes'],24 * 384 * 2**20 + 262144 * 3072 * 79 // 64)
        self.assertIn('Full slot grid',by_id['moe_routing_sparse_w2']['summary'])
        self.assertEqual(by_id['pdl_overlap_guard']['evidence']['overlap_ms'],222.157765)
        self.assertGreater(by_id['gdp_microkernels_copies']['evidence']['kernel_count'],0)
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            out = Path(folder)
            write_report(out,dict(self.report,detectors=rows))
            exported = json.loads((out/'report.json').read_text())['detectors']
            self.assertIn('Optimization Detectors',(out/'report.html').read_text())
            db = sqlite3.connect(out/'summary.sqlite')
            try:
                stored = db.execute('select id,flags,evidence from detectors order by rowid').fetchall()
                self.assertEqual([(i,json.loads(f),json.loads(e)) for i,f,e in stored],
                                 [(d['id'],d['flags'],d['evidence']) for d in exported])
            finally:
                db.close()

    def test_stock_overlay(self):
        from spark_profiler.detectors import detect
        stock = ledger(MODEL,profile='stock')
        self.assertEqual(stock['prune'],0)
        self.assertEqual(stock['topk'],10)
        self.assertEqual(stock['shortlist'],262144)
        self.assertFalse({'fp3-H64','INT4','Q2'} & stock['formats'].keys())
        rows = detect(dict(self.report,weights=stock),self.prod)
        self.assertEqual([d['status'] for d in rows],['DETECTED']*8)
        evidence = {d['id']:d['evidence'] for d in rows}
        self.assertEqual(evidence['lm_head_mtp_bw']['decode_saved_bytes_per_token'],1344811008)
        self.assertEqual(evidence['moe_routing_sparse_w2']['pruning_saved_bytes_per_token'],
                         sum(self.prod['unpruned_bytes'].values())-sum(self.prod['active_bytes'].values()))
        self.assertGreater(stock['active_bytes']['lm_head'],self.prod['active_bytes']['lm_head'])
        self.assertGreater(self.prod['ceiling'],stock['ceiling']*2)

    def test_thresholds_and_local_ranking(self):
        from spark_profiler.detectors import detect
        trace = dict(self.report['trace'],overlap_ratio=.02,summed_kernel_ms=100,total_overlap_ms=2)
        lab = self.prod['comparison']
        scores = {str(l['layer_idx']):{'delta_kl':int(l['layer_idx'] in lab['current_global'])}
                  for l in self.prod['layers'] if 'ordinal' in l}
        weights = dict(self.prod,comparison=dict(lab,local_scores=scores))
        report = dict(self.report,trace=trace,weights=weights,memory=dict(available=20e9),
                      startup=dict(total_s=30,repack_window_s=10))
        statuses = {d['id']:d['status'] for d in detect(report)}
        self.assertEqual(statuses['pdl_overlap_guard'],'INFO')
        self.assertEqual(statuses['unified_mem_cold_load'],'INFO')
        self.assertEqual(statuses['layer_quant_sensitivity'],'MITIGATED')
        scores['10']['delta_kl'] = 2
        report['memory']['available'] -= 1
        statuses = {d['id']:d['status'] for d in detect(report)}
        self.assertEqual(statuses['layer_quant_sensitivity'],'DETECTED')
        self.assertEqual(statuses['unified_mem_cold_load'],'DETECTED')


class MonitoringIntegrationTests(unittest.TestCase):
    def test_analyze_with_telemetry_and_ab(self):
        import contextlib
        import io
        import sqlite3
        import sys
        import tempfile
        from unittest import mock
        from spark_profiler import cli
        from spark_profiler.monitoring import empty_summary
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            d = Path(folder)
            rows = ([dict(running=r, accepted=a, drafted=100) for r, a in [(1, 80), (4, 50), (8, 78)] * 3]
                    + [dict(prompt_tokens=p, ttft_ms=t) for p, t in [(200, 40), (3000, 300), (12000, 1500)]]
                    + [dict(active_k=6.5, distinct_experts=44)])
            (d/'telemetry.jsonl').write_text('\n'.join(map(json.dumps, rows)))
            (d/'b.json').write_text(json.dumps(empty_summary('spark-b', 'Spark B', 'offline')))
            argv = ['spark-prof', 'analyze', '--model-dir', str(MODEL), '--trace', str(TRACE), '--out-dir', str(d/'out'),
                    '--prefill-profile', str(SAMPLE/'prefill_profile.json'), '--telemetry', str(d/'telemetry.jsonl'),
                    '--ab-compare', '--snapshot-b', str(d/'b.json'), '--label-a', 'Spark A']
            with mock.patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
                cli.main()
            report = json.loads((d/'out/report.json').read_text())
            node = report['monitoring']['node']
            self.assertEqual(node['label'], 'Spark A')
            self.assertEqual(node['mtp']['lowest_bucket'], 'c4')
            self.assertEqual(node['ttft']['segments']['>8K']['count'], 1)
            self.assertTrue(node['moe']['available'])
            ram = node['host_ram']
            self.assertEqual(ram['source'], 'meminfo')
            self.assertEqual(ram['breakdown']['kv_basis'], 'used_estimate')
            self.assertGreater(ram['breakdown']['weights_gib'], 0)
            self.assertEqual(report['monitoring']['ab']['b']['label'], 'Spark B')
            ids = [x['id'] for x in report['detectors']]
            self.assertEqual(ids[-2:], ['mtp_concurrency_variance', 'long_prefill_ram'])
            html = (d/'out/report.html').read_text()
            self.assertIn('Spark A / B', html)
            self.assertIn('Optimization Detectors', html)
            db = sqlite3.connect(d/'out/summary.sqlite')
            try:
                self.assertEqual(db.execute('select count(*) from mtp_buckets').fetchone()[0], 3)
                self.assertGreater(db.execute('select count(*) from ab_deltas').fetchone()[0], 20)
            finally:
                db.close()
