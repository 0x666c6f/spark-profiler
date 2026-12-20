import contextlib
import io
import json
import re
import sys
import tempfile
import threading
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from spark_profiler import cli, dashboard, detectors, monitoring as mon

ROOT = Path(__file__).resolve().parents[1]
STEP = 30
START = 1_700_000_000
STEPS = 12
TTFT_LE = (0.05, 0.1, 0.5, 1.0, 5.0, float('inf'))
PROMPT_LE = (100.0, 1000.0, 2000.0, 5000.0, 10000.0, float('inf'))


def cumulative(values):
    out, total = [], 0
    for v in values:
        total += v
        out.append(total)
    return out


def node_a():
    """Synthetic spark-a: c1 steps accept 80%, c4 steps 50%, c8+ steps 78%. One long-prompt step."""
    running = [0, 1, 1, 1, 4, 4, 4, 8, 8, 8, 0, 1]
    drafted = [0, 100, 100, 100, 200, 200, 200, 400, 400, 400, 0, 100]
    rate = {1: .8, 4: .5, 8: .78, 0: 0}
    accepted = [d * rate[r] for d, r in zip(drafted, running)]
    gen = [d * 1.5 for d in drafted]
    ttft, prompt = {}, {}
    n_req = [0] * STEPS
    for i in range(STEPS):
        if running[i]:
            n_req[i] = 2
            fast = i != 5
            ttft[i] = {le: (2 if le >= (0.1 if fast else 5.0) else 0) for le in TTFT_LE}
            prompt[i] = {le: (2 if le >= (1000.0 if fast else float('inf')) else 0) for le in PROMPT_LE}
    return dict(running=running, accepted=cumulative(accepted), drafted=cumulative(drafted), gen=cumulative(gen),
                ttft=ttft, prompt=prompt, ttft_sum=cumulative([(4.0 if i == 5 else .16) if n_req[i] else 0 for i in range(STEPS)]),
                ttft_count=cumulative(n_req))


def hist_series(per_step):
    """Per-step increments {i: {le: n}} → cumulative {i: {le: cum}} over all steps."""
    out, acc = {}, {le: 0 for le in TTFT_LE + PROMPT_LE}
    for i in range(STEPS):
        for le, v in per_step.get(i, {}).items():
            acc[le] += v
        out[i] = dict(acc)
    return out


class FakeProm:
    """Answers the read-only endpoints monitoring.Prometheus uses."""

    def __init__(self, family='vllm', moe=False):
        a = node_a()
        f = family
        mtp = (('vllm:spec_decode_num_accepted_tokens_total', 'vllm:spec_decode_num_draft_tokens_total') if f == 'vllm'
               else ('tensorfold:mtp_accepted_total', 'tensorfold:mtp_drafted_total'))
        ttft_h, prompt_h = hist_series(a['ttft']), hist_series(a['prompt'])
        self.scalars = {
            f'{f}:num_requests_running': a['running'], mtp[0]: a['accepted'], mtp[1]: a['drafted'],
            f'{f}:generation_tokens_total': a['gen'], f'{f}:kv_cache_usage_perc': [.1 * (r > 0) for r in a['running']],
            f'{f}:time_to_first_token_seconds_sum': a['ttft_sum'], f'{f}:time_to_first_token_seconds_count': a['ttft_count'],
            'node_memory_MemAvailable_bytes': [100 * 2**30] * (STEPS - 1) + [90 * 2**30],
            'node_memory_MemTotal_bytes': [128 * 2**30] * STEPS,
            'spark_gpu_utilization_ratio': [.5] * STEPS,
        }
        if moe:
            self.scalars[f'{f}:moe_active_k'] = [10 if r == 0 else 6.5 for r in a['running']]
            self.scalars[f'{f}:moe_distinct_experts_per_step'] = [40 + r for r in a['running']]
        self.hists = {f'{f}:time_to_first_token_seconds_bucket': ttft_h,
                      f'{f}:request_prompt_tokens_bucket': {i: {le: v for le, v in h.items() if le in PROMPT_LE} for i, h in prompt_h.items()}}
        self.hists[f'{f}:time_to_first_token_seconds_bucket'] = {i: {le: v for le, v in h.items() if le in TTFT_LE} for i, h in ttft_h.items()}
        self.queries = []

    def names(self, target):
        return sorted(set(self.scalars) | set(self.hists)) if target == 'spark-a' else []

    def range(self, expr):
        self.queries.append(expr)
        name, target = re.search(r'([a-zA-Z_:]+)\{target="([^"]+)"\}', expr).groups()
        if target != 'spark-a':
            return []
        ts = [START + i * STEP for i in range(STEPS)]
        if name in self.hists:
            les = sorted({le for h in self.hists[name].values() for le in h})
            return [dict(metric=dict(le='+Inf' if le == float('inf') else str(le)),
                         values=[[t, str(self.hists[name][i][le])] for i, t in enumerate(ts)]) for le in les]
        if name in self.scalars:
            return [dict(metric={}, values=[[t, str(v)] for t, v in zip(ts, self.scalars[name])])]
        return []

    def serve(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                url = urllib.parse.urlsplit(self.path)
                q = urllib.parse.parse_qs(url.query)
                if url.path.endswith('/label/__name__/values'):
                    target = re.search(r'target="([^"]+)"', q['match[]'][0])[1]
                    body = dict(status='success', data=fake.names(target))
                elif url.path.endswith('/query_range'):
                    body = dict(status='success', data=dict(resultType='matrix', result=fake.range(q['query'][0])))
                else:
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(json.dumps(dict(status='error', error='bad path')).encode())
                    return
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):  # the client must never write
                raise AssertionError('POST issued against Prometheus')

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server, f'http://127.0.0.1:{server.server_address[1]}'


@contextlib.contextmanager
def fake_prom(**kw):
    fake = FakeProm(**kw)
    server, url = fake.serve()
    try:
        yield fake, url
    finally:
        server.shutdown()
        server.server_close()


def run_cli(*argv):
    out = io.StringIO()
    with mock.patch.object(sys, 'argv', ['spark-prof', *map(str, argv)]), contextlib.redirect_stdout(out):
        cli.main()
    return out.getvalue()


class StatsTests(unittest.TestCase):
    def test_concurrency_buckets(self):
        cases = {0: None, -1: None, .4: 'c1', 1: 'c1', 1.5: 'c1', 2: 'c4', 5: 'c4', 5.5: 'c4', 6: 'c8+', 8: 'c8+', 64: 'c8+'}
        for running, bucket in cases.items():
            self.assertEqual(mon.concurrency_bucket(running), bucket, running)
        self.assertIsNone(mon.concurrency_bucket(float('nan')))

    def test_prompt_segments(self):
        self.assertEqual([mon.prompt_segment(x) for x in (0, 1023, 1024, 8192, 8193, None)],
                         ['<1K', '<1K', '1K–8K', '1K–8K', '>8K', None])
        fr = mon.segment_fractions({1000.0: 50, 2000.0: 100, 10000.0: 100, float('inf'): 200})
        self.assertAlmostEqual(fr['<1K'], (50 + 50 * 24 / 1000) / 200)
        self.assertAlmostEqual(sum(fr.values()), 1)
        self.assertAlmostEqual(fr['>8K'], .5)
        self.assertIsNone(mon.segment_fractions({float('inf'): 0}))

    def test_quantiles(self):
        self.assertEqual(mon.quantile([1, 2, 3, 4], .5), 2.5)
        self.assertIsNone(mon.quantile([], .5))
        self.assertIsNone(mon.quantile([float('nan')], .5))
        h = {0.1: 50, 0.2: 100, float('inf'): 100}
        self.assertAlmostEqual(mon.hist_quantile(h, .5), .1)
        self.assertAlmostEqual(mon.hist_quantile(h, .75), .15)
        self.assertEqual(mon.hist_quantile({0.1: 0, float('inf'): 4}, .5), .1)
        self.assertIsNone(mon.hist_quantile({float('inf'): 0}, .5))

    def test_counter_reset(self):
        self.assertEqual(mon.counter_deltas({0: 10, 30: 25, 60: 5}), [(30, 15, 30), (60, 5, 30)])
        self.assertEqual(mon.hist_deltas({0: {1: 5, 2: 8}, 30: {1: 1, 2: 2}})[30], {1: 1, 2: 2})

    def test_durations(self):
        self.assertEqual([mon.parse_duration(x) for x in ('30s', '5m', '1h', '1d', '45')], [30, 300, 3600, 86400, 45])
        with self.assertRaises(ValueError):
            mon.parse_duration('1w')


class MtpTests(unittest.TestCase):
    def samples(self, rates):
        return [dict(running=r, accepted=100 * a, drafted=100, generation=150, seconds=30)
                for r, a in rates for _ in range(4)]

    def test_c4_dip_is_mtp_variance(self):
        m = mon.mtp_summary(self.samples([(1, .8), (4, .5), (8, .78)]), 'test')
        self.assertTrue(m['available'])
        self.assertEqual(m['overall']['samples'], 12)
        self.assertAlmostEqual(m['overall']['acceptance_pct'], 100 * (.8 + .5 + .78) / 3, places=2)
        self.assertEqual({k: v['acceptance_pct'] for k, v in m['buckets'].items()}, {'c1': 80, 'c4': 50, 'c8+': 78})
        self.assertEqual(m['spread_pp'], 30)
        self.assertTrue(m['variance_flag'])
        self.assertEqual(m['lowest_bucket'], 'c4')
        self.assertIn('MTP variance', m['interpretation'])
        self.assertEqual(m['buckets']['c4']['generation_tok_s'], 5)

    def test_stable_acceptance_points_to_kernels(self):
        m = mon.mtp_summary(self.samples([(1, .7), (4, .69), (8, .71)]), 'test')
        self.assertFalse(m['variance_flag'])
        self.assertIn('kernels', m['interpretation'])

    def test_sparse_buckets_and_idle(self):
        m = mon.mtp_summary([dict(running=1, accepted=5, drafted=10), dict(running=0, accepted=5, drafted=10),
                             dict(running=3, accepted=1, drafted=0)], 'test')
        self.assertEqual(m['overall']['samples'], 2)
        self.assertEqual(m['unbucketed'], 1)
        self.assertIsNone(m['spread_pp'])
        self.assertFalse(m['variance_flag'])
        self.assertEqual(m['buckets']['c8+'], dict(samples=0, accepted=0, drafted=0, acceptance_pct=None,
                                                   stdev_pp=None, generation_tok_s=None))
        self.assertFalse(mon.mtp_summary([], 'test')['available'])


class LocalTelemetryTests(unittest.TestCase):
    def write(self, folder, name, rows):
        path = Path(folder) / name
        path.write_text('\n'.join(json.dumps(r) for r in rows))
        return path

    def test_request_records_exact_segments(self):
        rows = ([dict(prompt_tokens=500, ttft_ms=50 + i) for i in range(10)]
                + [dict(usage=dict(prompt_tokens=4000), ttft_s=.4, tpot_ms=12)]
                + [dict(prompt_len=16000, ttft=2.0), dict(prompt_len=9000, ttft=1.0)])
        s = mon.local_summary(rows, 'spark-a', 'A')
        t = s['ttft']
        self.assertEqual(t['source'], 'request_samples')
        self.assertEqual(t['overall']['count'], 13)
        self.assertEqual(t['segments']['<1K']['count'], 10)
        self.assertEqual(t['segments']['<1K']['p50_ms'], 54.5)
        self.assertEqual(t['segments']['1K–8K'], dict(count=1, p50_ms=400.0, p95_ms=400.0, mean_ms=400.0))
        self.assertEqual(t['segments']['>8K']['mean_ms'], 1500.0)
        self.assertEqual(s['tpot']['overall']['p50_ms'], 12)
        self.assertFalse(s['moe']['available'])
        self.assertIn('not exposed', s['moe']['reason'])
        json.dumps(s, allow_nan=False)

    def test_moe_records(self):
        rows = [dict(active_k=[6, 7, 8], distinct_experts=40), dict(moe_active_k=5, distinct_experts_per_step=52, nominal_k=10)]
        m = mon.local_summary(rows)['moe']
        self.assertTrue(m['available'])
        self.assertEqual(m['active_k'], dict(mean=6.5, min=5, max=8, p95=7.85))
        self.assertEqual(m['pruning_rate_pct'], 35)
        self.assertEqual(m['distinct_experts_per_step'], dict(mean=46, max=52, steps=2))
        m = mon.moe_summary([8.0], nominal_k=None)
        self.assertEqual(m['pruning_rate_pct'], 20)

    def test_capture_snapshots_tensorfold_and_meminfo(self):
        def expo(i, running, acc, dra):
            return '\n'.join([
                '# TYPE tensorfold:num_requests_running gauge',
                f'tensorfold:num_requests_running{{engine="0"}} {running}',
                f'tensorfold:mtp_accepted_total{{engine="0"}} {acc}',
                f'tensorfold:mtp_drafted_total{{engine="0"}} {dra}',
                f'tensorfold:moe_active_k{{layer="1"}} {7 + i % 2}',
                f'tensorfold:moe_active_k{{layer="2"}} 0',
                f'tensorfold:time_to_first_token_seconds_bucket{{le="0.1",model_name="x"}} {i}',
                f'tensorfold:time_to_first_token_seconds_bucket{{le="+Inf",model_name="x"}} {i}',
                f'tensorfold:request_prompt_tokens_bucket{{le="1000.0"}} {i}',
                f'tensorfold:request_prompt_tokens_bucket{{le="+Inf"}} {i}',
                'other_metric{a="b"} 12', 'vllm:junk NaN'])
        meminfo = 'MemTotal:       131072000 kB\nMemFree: 1 kB\nMemAvailable:    65536000 kB\n'
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            for i, (r, a, d) in enumerate([(0, 0, 0), (1, 80, 100), (4, 130, 200), (1, 210, 300)]):
                (Path(folder) / f'{(START + i) * 10**9}.metrics').write_text(expo(i, r, a, d))
                (Path(folder) / f'{(START + i) * 10**9}.meminfo').write_text(meminfo)
            records = mon.load_records(folder)
        self.assertEqual(len(records), 4)
        self.assertNotIn('other_metric', records[0]['metrics'])
        s = mon.local_summary(records, 'spark-a')
        self.assertEqual(s['family'], 'tensorfold')
        self.assertEqual(s['mtp']['overall']['acceptance_pct'], 70)
        self.assertEqual(s['mtp']['buckets']['c1']['acceptance_pct'], 80)
        self.assertEqual(s['mtp']['buckets']['c4']['acceptance_pct'], 50)
        self.assertTrue(s['moe']['available'])
        self.assertEqual(s['moe']['active_k']['max'], 8)
        self.assertEqual(s['ttft']['source'], 'prometheus_range_estimate')
        self.assertEqual(s['ttft']['origin'], 'capture_snapshots')
        self.assertEqual(s['ttft']['segments']['<1K']['count'], 3)
        self.assertEqual(s['host_ram']['mem_total_gib'], 125)
        self.assertEqual(s['host_ram']['mem_available_gib'], 62.5)

    def test_snapshot_record_and_files(self):
        r = mon.snapshot_record('vllm:num_requests_running 2\n', 'MemTotal: 1024 kB\nMemAvailable: 512 kB\n', 5)
        self.assertEqual(r, dict(kind='snapshot', ts=5, metrics={'vllm:num_requests_running': 2.0,
                                 'node_memory_MemAvailable_bytes': 524288.0, 'node_memory_MemTotal_bytes': 1048576.0}))
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            p = Path(folder) / 't.json'
            p.write_text(json.dumps(dict(requests=[dict(prompt_tokens=1, ttft_ms=2)], steps=[dict(active_k=3)])))
            self.assertEqual(len(mon.load_records(p)), 2)
            self.assertEqual(mon.local_summary([])['errors'], ['No usable telemetry records'])


class PrometheusTests(unittest.TestCase):
    def test_vllm_node_summary(self):
        with fake_prom() as (fake, url):
            s = mon.prom_summary(url, 'spark-a', 'A', window=STEP * (STEPS - 1), step=STEP, end=START + STEP * (STEPS - 1))
        self.assertTrue(all(q.count('target="spark-a"') == 1 for q in fake.queries))
        self.assertEqual(s['errors'], [])
        self.assertEqual(s['family'], 'vllm')
        self.assertTrue(s['active'])
        m = s['mtp']
        self.assertEqual({k: v['acceptance_pct'] for k, v in m['buckets'].items()}, {'c1': 80, 'c4': 50, 'c8+': 78})
        self.assertEqual({k: v['samples'] for k, v in m['buckets'].items()}, {'c1': 4, 'c4': 3, 'c8+': 3})
        self.assertTrue(m['variance_flag'])
        self.assertEqual(m['lowest_bucket'], 'c4')
        t = s['ttft']
        self.assertEqual(t['source'], 'prometheus_range_estimate')
        self.assertEqual(t['overall']['count'], 20)
        self.assertEqual(t['segments']['<1K']['count'], 18)
        self.assertEqual(t['segments']['>8K']['count'], 2)
        self.assertEqual(t['segments']['1K–8K']['count'], 0)
        self.assertGreater(t['segments']['>8K']['p50_ms'], 1000)
        self.assertLessEqual(t['segments']['<1K']['p95_ms'], 100)
        self.assertEqual(t['segments']['>8K']['mean_ms'], 2000)
        self.assertEqual(s['host_ram']['mem_available_gib'], 90)
        self.assertEqual(s['host_ram']['min_available_gib'], 90)
        self.assertEqual(s['host_ram']['used_gib'], 38)
        self.assertEqual(s['kv_cache']['max_pct'], 10)
        self.assertEqual(s['gpu']['utilization_pct']['mean'], 50)
        self.assertGreater(s['throughput']['busy_generation_tok_s'], s['throughput']['generation_tok_s'])
        self.assertFalse(s['moe']['available'])
        self.assertIn('not exposed on spark-a', s['moe']['reason'])
        json.dumps(s, allow_nan=False)

    def test_tensorfold_fallback_and_moe(self):
        with fake_prom(family='tensorfold', moe=True) as (_, url):
            s = mon.prom_summary(url, 'spark-a', window=STEP * (STEPS - 1), step=STEP, end=START + STEP * (STEPS - 1))
        self.assertEqual(s['family'], 'tensorfold')
        self.assertIn('tensorfold:mtp_accepted_total', s['mtp']['metric'])
        self.assertEqual(s['mtp']['buckets']['c4']['acceptance_pct'], 50)
        moe = s['moe']
        self.assertTrue(moe['available'])
        self.assertEqual(moe['active_k']['mean'], 6.5)  # idle steps (10) are excluded
        self.assertEqual(moe['pruning_rate_pct'], 35)
        self.assertEqual(moe['distinct_experts_per_step']['max'], 48)

    def test_missing_node_and_unreachable(self):
        with fake_prom() as (_, url):
            b = mon.prom_summary(url, 'spark-b', window=600, step=30, end=START + 600)
        self.assertFalse(b['active'])
        self.assertFalse(b['mtp']['available'])
        self.assertFalse(b['moe']['available'])
        self.assertIsNone(b['ttft'])
        self.assertIn("No serving or host metrics for target 'spark-b'", b['errors'][0])
        down = mon.prom_summary('http://127.0.0.1:9', 'spark-a', window=600, step=30, timeout=1)
        self.assertFalse(down['active'])
        self.assertTrue(down['errors'])
        bad = mon.prom_summary('http://127.0.0.1:9', 'spark-a"} or vector(1)', window=600, step=30)
        self.assertIn('invalid target', bad['errors'][0])


class CompareTests(unittest.TestCase):
    def nodes(self):
        a = mon.local_summary([dict(prompt_tokens=100, ttft_ms=50), dict(prompt_tokens=100, ttft_ms=50),
                               dict(running=1, accepted=80, drafted=100)], 'spark-a', 'A')
        b = mon.local_summary([dict(prompt_tokens=100, ttft_ms=100), dict(prompt_tokens=100, ttft_ms=100),
                               dict(running=1, accepted=60, drafted=100)], 'spark-b', 'B')
        return a, b

    def test_deltas_and_badges(self):
        ab = mon.compare(*self.nodes())
        rows = {(r['group'], r['metric']): r for r in ab['rows']}
        r = rows['TTFT', 'overall p50']
        self.assertEqual((r['a'], r['b'], r['delta'], r['delta_pct'], r['better'], r['badge']),
                         (50, 100, -50, -50, 'a', 'Δ -50.0%'))
        r = rows['MTP', 'acceptance c1']
        self.assertEqual((r['delta_pct'], r['better']), (33.33, 'a'))
        r = rows['TTFT', '>8K p95']
        self.assertEqual((r['a'], r['delta'], r['better'], r['badge']), (None, None, None, 'Δ n/a'))
        self.assertIsNone(rows['MoE router', 'active_k mean']['better'])
        self.assertEqual(set(ab['notes']['moe_unavailable']), {'a', 'b'})
        groups = {r['group'] for r in ab['rows']}
        self.assertEqual(groups, {'TTFT', 'TPOT', 'Throughput', 'MTP', 'MoE router', 'KV cache', 'Host RAM'})

    def test_dashboard_compare_only_is_self_contained(self):
        a, b = self.nodes()
        b = mon.empty_summary('spark-b', 'B', 'No --prom-url, snapshot or telemetry supplied')
        html = dashboard.render(dict(kind='ab_compare', monitoring=dict(node=a, ab=mon.compare(a, b))))
        self.assertNotIn('__REPORT__', html)
        self.assertNotRegex(html, r'<(script|link)[^>]+(src|href)=')
        self.assertNotIn('NaN', html)
        self.assertIn('Spark A / B', html)
        self.assertIn('Not exposed on this node', html)

    def test_cli_compare_offline_snapshots(self):
        a, b = self.nodes()
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            d = Path(folder)
            (d / 'a.json').write_text(json.dumps(a))
            (d / 'report.json').write_text(json.dumps(dict(monitoring=dict(node=b))))
            (d / 'mem.json').write_text(json.dumps(dict(weights=60 * 2**30, kv_virtual=16 * 2**30, scratch={'x': 2**30})))
            out = run_cli('compare', '--snapshot-a', d / 'a.json', '--snapshot-b', d / 'report.json',
                          '--label-a', 'Spark A (W25 v3)', '--label-b', 'Spark B (Baseline MXFP4)',
                          '--memory-a', d / 'mem.json', '--out-dir', d / 'ab')
            self.assertIn('Δ -50.0%', out)
            report = json.loads((d / 'ab/report.json').read_text())
            ab = report['monitoring']['ab']
            self.assertEqual(report['kind'], 'ab_compare')
            self.assertEqual(ab['a']['label'], 'Spark A (W25 v3)')
            self.assertEqual(ab['a']['source'], 'snapshot:a.json')
            self.assertEqual(ab['a']['host_ram']['breakdown'], dict(weights_gib=60, kv_gib=16, scratch_gib=1,
                                                                   kv_basis='reservation', label=None))
            self.assertEqual(json.loads((d / 'ab/snapshot-b.json').read_text())['node'], 'spark-b')
            again = mon.load_snapshot(d / 'ab/report.json', 1)
            self.assertEqual(again['label'], 'Spark B (Baseline MXFP4)')
            self.assertIn('Spark A / B', (d / 'ab/report.html').read_text())
            self.assertTrue((d / 'ab/summary.sqlite').exists())

    def test_cli_compare_prometheus(self):
        with fake_prom() as (_, url), tempfile.TemporaryDirectory(dir=ROOT) as folder:
            out = run_cli('compare', '--prom-url', url, '--window', f'{STEP * (STEPS - 1)}s', '--step', '30s',
                          '--end', START + STEP * (STEPS - 1), '--out-dir', Path(folder) / 'ab')
            ab = json.loads((Path(folder) / 'ab/report.json').read_text())['monitoring']['ab']
        self.assertTrue(ab['a']['active'])
        self.assertFalse(ab['b']['active'])
        self.assertIn("note [spark-b]: No serving or host metrics", out)
        rows = {(r['group'], r['metric']): r for r in ab['rows']}
        self.assertEqual(rows['MTP', 'acceptance c4']['a'], 50)
        self.assertIsNone(rows['MTP', 'acceptance c4']['b'])


class DetectorTests(unittest.TestCase):
    def test_serving_detectors(self):
        rows = []
        add = lambda *a: rows.append(dict(zip(('id', 'category', 'title', 'status'), a)))
        node = mon.local_summary([dict(running=r, accepted=a, drafted=100) for r, a in [(1, 80), (4, 50), (8, 78)] * 3]
                                 + [dict(prompt_tokens=100, ttft_ms=50), dict(prompt_tokens=20000, ttft_ms=900)])
        detectors.serving(node, add)
        self.assertEqual({r['id']: r['status'] for r in rows},
                         dict(mtp_concurrency_variance='DETECTED', long_prefill_ram='DETECTED'))
        rows.clear()
        detectors.serving(mon.empty_summary('x', None, 'none'), add)
        self.assertEqual([r['status'] for r in rows], ['INFO', 'INFO'])


class CollectorTests(unittest.TestCase):
    def test_sample_capture_writes_telemetry(self):
        from spark_profiler import collector
        body = (b'vllm:num_requests_running{engine="0"} 1\n'
                b'vllm:spec_decode_num_accepted_tokens_total 7\nvllm:spec_decode_num_draft_tokens_total 10\n')

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory(dir=ROOT) as folder:
                collector.capture(folder, server.server_address[1], .2, 'sample', [])
                records = mon.load_records(folder)
                self.assertTrue(records)
                self.assertTrue(all(r['kind'] == 'snapshot' for r in records))
                self.assertEqual(records[0]['metrics']['vllm:spec_decode_num_accepted_tokens_total'], 7)
                self.assertIn('node_memory_MemTotal_bytes', records[0]['metrics'])
                self.assertEqual(len(records), len(list(Path(folder).glob('*.metrics'))))
        finally:
            server.shutdown()
            server.server_close()


if __name__ == '__main__':
    unittest.main()
