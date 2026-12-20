"""Telemetry edge cases: the read-only Prometheus client behind unittest.mock, offline exposition snapshots,
speculative-decoding and prefill/decode phase summaries, cache and memory-pressure signals, local records."""
import io
import json
import math
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import support
from spark_profiler import monitoring as mon

URL = 'http://127.0.0.1:9090'


def reply(payload):
    return mock.patch.object(urllib.request.OpenerDirector, 'open',
                             lambda self, request, data=None, timeout=None: io.BytesIO(json.dumps(payload).encode()))


def failing(error):
    def boom(self, request, data=None, timeout=None):
        raise error
    return mock.patch.object(urllib.request.OpenerDirector, 'open', boom)


def summaries(scenario, **kw):
    """The same serving window through both transports: offline snapshots and the mocked Prometheus API."""
    offline = mon.local_summary(scenario.snapshots(), scenario.target, 'A')
    with support.mocked_prometheus(scenario, **kw) as calls:
        live = mon.prom_summary(URL, scenario.target, 'A', window=support.STEP * (scenario.steps - 1), step=support.STEP,
                                end=scenario.window['end'])
    return offline, live, calls


class PrometheusClientTests(unittest.TestCase):
    def test_local_urls_bypass_proxies_and_strip_slash(self):
        local = mon.Prometheus(URL + '/')
        self.assertEqual(local.url, URL)
        # An explicit empty ProxyHandler replaces the default one, so loopback requests ignore http_proxy.
        self.assertFalse(any(isinstance(h, urllib.request.ProxyHandler) for h in local.opener.handlers))
        with mock.patch.dict('os.environ', dict(http_proxy='http://proxy.invalid:3128')):
            remote = mon.Prometheus('http://prometheus.example:9090', timeout=3)
            again = mon.Prometheus('http://localhost:9090')
        self.assertFalse(any(isinstance(h, urllib.request.ProxyHandler) for h in again.opener.handlers))
        self.assertEqual(remote.timeout, 3)
        self.assertTrue(any(isinstance(h, urllib.request.ProxyHandler) and h.proxies for h in remote.opener.handlers))

    def test_requests_are_get_only_with_encoded_selector(self):
        scenario = support.Scenario()
        with support.mocked_prometheus(scenario) as calls:
            prom = mon.Prometheus(URL)
            names = prom.names('{target="spark-a"}', 1, 2)
            rows = prom.query_range('sum(vllm:generation_tokens_total{target="spark-a"})', 1, 2, 30)
        self.assertIn('vllm:generation_tokens_total', names)
        self.assertEqual(calls[0], ('/api/v1/label/__name__/values', {'match[]': ['{target="spark-a"}'], 'start': ['1'], 'end': ['2']}))
        self.assertEqual(calls[1][1]['query'], ['sum(vllm:generation_tokens_total{target="spark-a"})'])
        self.assertEqual(len(rows), 1)
        self.assertEqual(sorted(rows[0][1])[0], float(support.START))

    def test_non_finite_samples_are_dropped(self):
        payload = dict(status='success', data=dict(result=[dict(metric=dict(le='+Inf'), values=[[10, 'NaN'], [40.0004, '3'], [70, '+Inf']])]))
        with reply(payload):
            rows = mon.Prometheus(URL).query_range('up', 0, 100, 30)
        self.assertEqual(rows, [(dict(le='+Inf'), {40.0: 3.0})])
        with reply(dict(status='success', data={})):
            self.assertEqual(mon.Prometheus(URL).query_range('up', 0, 100, 30), [])

    def test_error_paths_raise_prom_error(self):
        prom = mon.Prometheus(URL)
        http = lambda body: urllib.error.HTTPError(URL, 422, 'Unprocessable', {}, io.BytesIO(body))
        cases = [
            (failing(http(b'{"status":"error","error":"bad_data: parse error"}')), 'bad_data: parse error'),
            (failing(http(b'<html>gateway</html>')), 'HTTP 422 for query_range'),
            (failing(urllib.error.URLError('Connection refused')), 'URLError: Connection refused'),
            (failing(TimeoutError('timed out')), 'TimeoutError: timed out'),
            (reply(dict(status='error')), 'query failed'),
            (reply(dict(status='error', error='query timed out')), 'query timed out'),
        ]
        for patch, message in cases:
            with self.subTest(message=message), patch, self.assertRaises(mon.PromError) as caught:
                prom.query_range('up', 0, 1, 1)
            self.assertIn(message, str(caught.exception))
        with mock.patch.object(urllib.request.OpenerDirector, 'open', lambda *a, **k: io.BytesIO(b'not json')):
            with self.assertRaises(mon.PromError) as caught:
                prom.names('{}', 0, 1)
        self.assertIn('JSONDecodeError', str(caught.exception))

    def test_invalid_target_never_reaches_the_network(self):
        with failing(AssertionError('no request expected')):
            with self.assertRaises(ValueError):
                mon.PromSource(mon.Prometheus(URL), 'spark-a"} or up{', 0, 1, 1)
            s = mon.prom_summary(URL, 'bad target', 'X')
        self.assertFalse(s['active'])
        self.assertEqual(s['label'], 'X')
        self.assertIn('invalid target label', s['errors'][0])
        self.assertEqual(s['speculative'], dict(available=False, reason=s['errors'][0]))
        self.assertIsNone(s['phases'])

    def test_unreachable_prometheus_degrades_to_an_inactive_summary(self):
        with failing(urllib.error.URLError('Connection refused')):
            s = mon.prom_summary(URL, 'spark-a', window=60, step=30, end=1000)
        self.assertFalse(s['active'])
        self.assertEqual(len(s['errors']), 1)
        self.assertIn('Connection refused', s['errors'][0])
        self.assertFalse(s['mtp']['available'])
        self.assertFalse(s['speculative']['available'])
        self.assertIsNone(s['phases'])
        self.assertIsNone(s['cache'])
        self.assertIsNone(s['system'])
        self.assertEqual(s['window'], dict(start=930.0, end=990.0, step_s=30, counter_resets=0))
        json.dumps(s, allow_nan=False)

    def test_unknown_target_reports_no_metrics(self):
        with support.mocked_prometheus(support.Scenario()):
            s = mon.prom_summary(URL, 'spark-z', window=330, step=30, end=support.START + 330)
        self.assertFalse(s['active'])
        self.assertEqual(s['errors'], ["No serving or host metrics for target 'spark-z' in the window"])

    def test_one_failing_query_keeps_the_rest_of_the_summary(self):
        scenario = support.Scenario()
        offline, live, _ = summaries(scenario, fail={'kv_cache_usage_perc': urllib.error.URLError('boom'),
                                                    'cache_config_info': TimeoutError('slow')})
        self.assertIsNone(live['kv_cache'])
        self.assertIsNone(live['cache']['kv_config'])
        self.assertEqual(live['cache']['prefix']['hit_rate_pct'], 75.0)
        self.assertEqual(live['mtp'], dict(offline['mtp'], source='prometheus'))
        self.assertEqual(sorted(e.split(':')[1] for e in live['errors']), ['cache_config_info', 'kv_cache_usage_perc'])

    def test_labeled_series_and_info_labels(self):
        scenario = support.Scenario(expert_tokens={('3', '7'): 5.0, ('3', '9'): 1.0, ('5', '7'): 2.0}, moe=dict(active_k=6.5))
        with support.mocked_prometheus(scenario) as calls:
            source = mon.PromSource(mon.Prometheus(URL), 'spark-a', support.START, support.START + 330, 30)
            increase = source.labeled('vllm:moe_expert_tokens_total', ('layer', 'expert'))
            mean = source.labeled('vllm:moe_expert_tokens_total', ('layer', 'expert'), counter=False)
            positions = source.labeled('vllm:spec_decode_num_accepted_tokens_per_pos_total', ('position',))
            labels = source.labels('vllm:cache_config_info')
            self.assertEqual(source.labels('vllm:missing_info'), {})
            self.assertEqual(source.labeled('vllm:missing_total', ('layer',)), {})
        self.assertEqual(increase, {'3/7': 55.0, '3/9': 11.0, '5/7': 22.0})
        self.assertEqual(mean['3/7'], 32.5)
        self.assertEqual(sorted(positions), ['0', '1'])
        self.assertEqual(labels['kv_cache_size_tokens'], '2057607')
        self.assertEqual(labels['__name__'], 'vllm:cache_config_info')
        queries = [q['query'][0] for path, q in calls if path.endswith('query_range')]
        self.assertEqual(queries[0], 'sum by (layer,expert)(increase(vllm:moe_expert_tokens_total{target="spark-a"}[330s]))')
        self.assertEqual(queries[1], 'sum by (layer,expert)(avg_over_time(vllm:moe_expert_tokens_total{target="spark-a"}[330s]))')
        instant = [q for path, q in calls if path.endswith('query_range')][0]
        self.assertEqual(instant['start'], instant['end'])


class TransportParityTests(unittest.TestCase):
    def test_snapshots_and_prometheus_give_the_same_numbers(self):
        scenario = support.Scenario(moe=dict(active_k=6.5, distinct=40), expert_tokens={('3', str(i)): 1.0 + (i == 0) * 9 for i in range(8)})
        offline, live, calls = summaries(scenario)
        self.assertTrue(all(path.startswith('/api/v1/') for path, _ in calls))
        for key in ('concurrency', 'throughput', 'kv_cache', 'gpu', 'cache', 'system', 'tpot', 'ttft'):
            a, b = dict(offline[key] or {}), dict(live[key] or {})
            a.pop('origin', None), b.pop('origin', None)
            self.assertEqual(a, b, key)
        for key in ('mtp', 'speculative'):
            self.assertEqual(dict(offline[key], source=None), dict(live[key], source=None), key)
        self.assertEqual(offline['phases']['prefill']['segments'], live['phases']['prefill']['segments'])
        self.assertEqual(offline['phases']['decode'], live['phases']['decode'])
        self.assertEqual(offline['moe']['active_k'], live['moe']['active_k'])
        self.assertEqual(offline['moe']['expert_load'], live['moe']['expert_load'])
        self.assertEqual((offline['source'], live['source']), ('local_telemetry', 'prometheus'))
        end = support.START + 330 - (support.START + 330) % 30      # the window end is aligned to the step
        self.assertEqual(live['window'], dict(start=float(end - 330), end=float(end), step_s=30, counter_resets=0))
        json.dumps([offline, live], allow_nan=False)

    def test_exposition_round_trips_through_the_snapshot_parser(self):
        scenario = support.Scenario(expert_tokens={('3', '7'): 5.0, ('5', '7'): 2.0}, moe=dict(active_k=6.5))
        for i in (0, 5, scenario.steps - 1):
            parsed = mon.parse_exposition(scenario.exposition(i))
            self.assertEqual(parsed, scenario.snapshots()[i]['metrics'])
        self.assertEqual(parsed['vllm:moe_expert_tokens_total|series'], {'3/7': 60.0, '5/7': 24.0})
        self.assertEqual(parsed['vllm:moe_expert_tokens_total'], 84.0)
        self.assertEqual(parsed['vllm:cache_config_info|labels']['block_size'], '16')
        self.assertNotIn('unrelated_metric', parsed)
        self.assertNotIn('vllm:broken_value', parsed)
        record = mon.snapshot_record(scenario.exposition(1), 'MemTotal: 2048 kB\nSwapFree: 1024 kB\n', ts=12.34567)
        self.assertEqual(record['ts'], 12.346)
        self.assertEqual(record['metrics']['node_memory_MemTotal_bytes'], 2048 * 1024.0)
        self.assertEqual(record['metrics']['node_memory_SwapFree_bytes'], 1024 * 1024.0)


class ExpositionTests(unittest.TestCase):
    def test_parse_exposition_labels_buckets_and_garbage(self):
        text = '\n'.join([
            '# TYPE vllm:num_requests_running gauge', '', 'garbage line without value',
            'vllm:num_requests_running{engine="0",model_name="a b"} 2',
            'vllm:num_requests_running{engine="1"} 3',
            'vllm:time_to_first_token_seconds_bucket{le="0.5"} 4',
            'vllm:time_to_first_token_seconds_bucket{le="0.5",engine="1"} 1',
            'vllm:time_to_first_token_seconds_bucket 9',
            'vllm:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 7',
            'vllm:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 3',
            'vllm:spec_decode_num_accepted_tokens_per_pos_total 1',
            'vllm:cache_config_info{block_size="16",note="a \\"quoted\\" value"} 1',
            'vllm:kv_cache_usage_perc +Inf', 'vllm:kv_cache_usage_perc NaN', 'vllm:generation_tokens_total 1e3 1700000000000',
            'python_gc_objects_collected_total 5'])
        m = mon.parse_exposition(text)
        self.assertEqual(m['vllm:num_requests_running'], 5.0)
        self.assertEqual(m['vllm:time_to_first_token_seconds_bucket'], {'0.5': 5.0, 'inf': 9.0})
        self.assertEqual(m['vllm:spec_decode_num_accepted_tokens_per_pos_total'], 11.0)
        self.assertEqual(m['vllm:spec_decode_num_accepted_tokens_per_pos_total|series'], {'0': 7.0, '1': 3.0})
        self.assertEqual(m['vllm:cache_config_info|labels'], dict(block_size='16', note='a \\"quoted\\" value'))
        self.assertEqual(m['vllm:generation_tokens_total'], 1000.0)
        self.assertNotIn('vllm:kv_cache_usage_perc', m)
        self.assertNotIn('python_gc_objects_collected_total', m)
        self.assertEqual(mon.parse_exposition(''), {})
        self.assertEqual(mon.parse_exposition('custom_metric 4\n', wanted=mon.re.compile('custom')), {'custom_metric': 4.0})

    def test_meminfo_metrics(self):
        text = ('MemTotal:       127534080 kB\nMemFree:         1048576 kB\nMemAvailable:   62914560 kB\nCached: 2097152 kB\n'
                'SwapTotal: 4194304 kB\nSwapFree: 3145728 kB\nHugePages_Total:       0\nBroken: x kB\nDirty: 12 kB\n\n')
        m = mon.meminfo_metrics(text)
        self.assertEqual(sorted(m), sorted(f'node_memory_{k}_bytes' for k in ('MemAvailable', 'MemTotal', 'MemFree', 'Cached', 'SwapTotal', 'SwapFree')))
        self.assertEqual(m['node_memory_MemAvailable_bytes'], 60.0 * mon.GiB)
        self.assertEqual(m['node_memory_SwapFree_bytes'], 3.0 * mon.GiB)
        self.assertEqual(mon.meminfo_metrics('no memory lines here'), {})

    def test_snapshot_source_series_labels_and_names(self):
        rec = lambda ts, **m: dict(ts=ts, metrics=m)
        source = mon.SnapshotSource([
            rec(60, **{'vllm:a_total': 9.0, 'vllm:a_total|series': {'0': 9.0, '1': 2.0}, 'vllm:x_info|labels': dict(v='new')}),
            rec(0, **{'vllm:a_total': 3.0, 'vllm:a_total|series': {'0': 2.0, '1': 5.0, '2': 'bad'}, 'vllm:x_info|labels': dict(v='old'),
                      'vllm:h_bucket': {'1.0': 2, 'inf': 3}, 'vllm:text': 'n/a'}),
            rec(30, **{'vllm:a_total': 5.0})])
        self.assertEqual([ts for ts, _ in source.records], [0.0, 30.0, 60.0])
        self.assertEqual(source.step, 30.0)
        self.assertEqual(source.names(), {'vllm:a_total', 'vllm:h_bucket', 'vllm:text'})
        self.assertEqual(source.counter('vllm:a_total'), {0.0: 3.0, 30.0: 5.0, 60.0: 9.0})
        self.assertEqual(source.gauge('vllm:text'), {})
        self.assertEqual(source.hist('vllm:h_bucket'), {0.0: {1.0: 2.0, math.inf: 3.0}})
        # '0' grew 2 -> 9, '1' was reset (5 -> 2) so the post-restart value stands.
        self.assertEqual(source.labeled('vllm:a_total', ('position',)), {'0': 7.0, '1': 2.0})
        self.assertEqual(source.labeled('vllm:a_total', ('position',), counter=False), {'0': 5.5, '1': 3.5})
        self.assertEqual(source.labeled('vllm:missing', ('position',)), {})
        self.assertEqual(source.labels('vllm:x_info'), dict(v='new'))
        self.assertEqual(source.labels('vllm:missing'), {})
        lone = mon.SnapshotSource([rec(5, **{'vllm:a_total|series': {'0': 4.0}})])
        self.assertIsNone(lone.step)
        self.assertEqual(lone.labeled('vllm:a_total', ('position',)), {'0': 4.0})
        self.assertEqual(mon.SnapshotSource([]).names(), set())


class DeltaTests(unittest.TestCase):
    def test_histogram_deltas_ignore_buckets_without_baseline(self):
        points = {0: {1.0: 2, math.inf: 4}, 30: {1.0: 3, 5.0: 100, math.inf: 6}, 60: {1.0: 4, 5.0: 101, math.inf: 8}}
        self.assertEqual(mon.hist_deltas(points), {30: {1.0: 1, math.inf: 2}, 60: {1.0: 1, 5.0: 1, math.inf: 2}})

    def test_histogram_reset_restarts_from_the_new_values(self):
        points = {0: {1.0: 10, math.inf: 12}, 30: {1.0: 1, math.inf: 2}, 60: {math.inf: 5}}
        self.assertEqual(mon.hist_deltas(points), {30: {1.0: 1, math.inf: 2}, 60: {math.inf: 5}})
        self.assertEqual(mon.hist_deltas({}), {})
        self.assertEqual(mon.hist_deltas({0: {1.0: 1}}), {})

    def test_counter_resets_and_deltas(self):
        points = {0: 5.0, 30: 9.0, 60: 2.0, 90: 2.0, 120: 1.0}
        self.assertEqual(mon.counter_resets(points), 2)
        self.assertEqual(mon.counter_deltas(points), [(30, 4.0, 30), (60, 2.0, 30), (90, 0.0, 30), (120, 1.0, 30)])
        self.assertEqual(mon.counter_resets({}), 0)
        self.assertEqual(mon.counter_resets({1: 1.0}), 0)

    def test_restart_inside_the_window_is_reported(self):
        scenario = support.Scenario(reset_at=6)
        offline, live, _ = summaries(scenario)
        for s in (offline, live):
            self.assertEqual(s['window']['counter_resets'], 1)
            self.assertTrue(any('1 counter reset(s)' in e for e in s['errors']))
            self.assertTrue(s['active'])
        clean = mon.local_summary(support.Scenario().snapshots(), 'spark-a')
        self.assertEqual(clean['window']['counter_resets'], 0)
        self.assertEqual(clean['errors'], [])


class SpeculativeTests(unittest.TestCase):
    def test_no_draft_activity(self):
        s = mon.speculative_summary([dict(accepted=1, drafted=0), dict(accepted=None, drafted=5), {}], source='x')
        self.assertEqual(s, dict(available=False, source='x', reason='No speculative/MTP draft activity in the window'))

    def test_kernel_slowdown_is_attributed_to_step_time(self):
        offline, _, _ = summaries(support.Scenario())
        s = offline['speculative']
        self.assertEqual(s['rounds_basis'], 'draft_rounds_counter')
        self.assertEqual(s['draft_tokens_per_round'], 2.0)
        self.assertEqual(s['tokens_per_round'], 2.06)
        self.assertEqual([(p['position'], p['acceptance_pct'], p['conditional_pct']) for p in s['positions']],
                         [(0, 65.0, 65.0), (1, 41.0, 63.08)])
        self.assertEqual({k: (b['samples'], b['round_ms'], b['step_basis']) for k, b in s['buckets'].items()},
                         {'c1': (4, 20.0, 'inter_token_latency'), 'c4': (3, 26.0, 'inter_token_latency'), 'c8+': (3, 40.0, 'inter_token_latency')})
        self.assertEqual(s['buckets']['c1']['stream_tok_s'], 103.0)
        c4, c8 = s['decomposition']
        self.assertEqual((c4['bucket'], c4['reference'], c4['cause'], c4['mtp_share_pct'], c4['step_share_pct']), ('c4', 'c1', 'step_time', 0.0, 100.0))
        self.assertEqual((c4['step_time_ratio'], c4['acceptance_ratio'], c4['stream_drop_pct']), (1.3, 1.0, 23.08))
        self.assertEqual((c8['cause'], c8['stream_tok_s_ratio'], c8['ideal_scaling'], c8['aggregate_scaling'], c8['batch_efficiency_pct']),
                         ('step_time', 0.5, 8.0, 4.0, 50.0))

    def test_acceptance_drop_is_attributed_to_mtp(self):
        scenario = support.Scenario(step_ms=lambda r: 20.0, acceptance=lambda r: (0.7, 0.5) if r < 2 else (0.4, 0.2) if r < 6 else (0.2, 0.05))
        s = mon.local_summary(scenario.snapshots(), 'spark-a')['speculative']
        c4, c8 = s['decomposition']
        self.assertEqual((c4['cause'], c4['mtp_share_pct'], c4['step_time_ratio']), ('mtp_acceptance', 100.0, 1.0))
        self.assertAlmostEqual(c4['acceptance_ratio'], 1.6 / 2.2, places=4)
        self.assertEqual(c8['cause'], 'mtp_acceptance')
        self.assertAlmostEqual(c8['stream_drop_pct'], 100 * (1 - 1.25 / 2.2), places=2)

    def test_mixed_cause_and_no_dip(self):
        mixed = support.Scenario(step_ms=lambda r: 20.0 if r < 2 else 23.0, acceptance=lambda r: (0.7, 0.5) if r < 2 else (0.55, 0.35))
        rows = mon.local_summary(mixed.snapshots(), 'spark-a')['speculative']['decomposition']
        self.assertEqual(rows[0]['cause'], 'mixed')
        self.assertTrue(40 < rows[0]['mtp_share_pct'] < 60)
        self.assertAlmostEqual(rows[0]['mtp_share_pct'] + rows[0]['step_share_pct'], 100.0, places=1)
        flat = support.Scenario(step_ms=lambda r: 20.0)
        rows = mon.local_summary(flat.snapshots(), 'spark-a')['speculative']['decomposition']
        self.assertEqual([(r['cause'], r['mtp_share_pct'], r['step_share_pct'], r['batch_efficiency_pct']) for r in rows],
                         [('none', None, None, 100.0)] * 2)

    def test_rounds_basis_fallbacks(self):
        by_k = mon.local_summary(support.Scenario(rounds_counter=False).snapshots(), 'spark-a')['speculative']
        self.assertEqual(by_k['rounds_basis'], 'drafted_over_k')
        self.assertEqual(by_k['tokens_per_round'], 2.06)
        self.assertEqual(by_k['draft_tokens_per_round'], 2.0)
        bare = mon.local_summary(support.Scenario(rounds_counter=False, per_position=False).snapshots(), 'spark-a')['speculative']
        self.assertEqual(bare['rounds_basis'], 'generation_minus_accepted')
        self.assertEqual(bare['tokens_per_round'], 2.06)
        self.assertIsNone(bare['positions'])
        hinted = mon.speculative_summary([dict(running=1, accepted=30, drafted=60, seconds=10)], k_hint=3)
        self.assertEqual((hinted['rounds_basis'], hinted['rounds'], hinted['tokens_per_round']), ('drafted_over_k', 20.0, 2.5))
        unknown = mon.speculative_summary([dict(running=1, accepted=30, drafted=60, seconds=10)])
        self.assertEqual((unknown['rounds'], unknown['tokens_per_round'], unknown['draft_tokens_per_round']), (None, None, None))
        self.assertEqual(unknown['acceptance_pct'], 50.0)
        self.assertEqual(unknown['decomposition'], [])

    def test_step_time_falls_back_to_request_seconds(self):
        s = mon.local_summary(support.Scenario(timing=False).snapshots(), 'spark-a')['speculative']
        self.assertEqual({b['step_basis'] for b in s['buckets'].values()}, {'request_seconds'})
        self.assertEqual([s['buckets'][k]['round_ms'] for k in mon.CONCURRENCY], [20.0, 26.0, 40.0])

    def test_gaps_idle_steps_and_verified_positions(self):
        samples = [dict(running=1, accepted=60, drafted=100, rounds=50, seconds=30, generation=110),
                   dict(running=1, accepted=60, drafted=100, rounds=50, seconds=300, aligned=False),
                   dict(running=0, accepted=5, drafted=10, rounds=5, seconds=30),
                   dict(running=4, accepted=10, drafted=20, rounds=10, seconds=0)]
        positions = [dict(position=1, accepted=20.0, verified=40.0), dict(position=0, accepted=80.0, verified=0), dict(position=2, accepted=None)]
        s = mon.speculative_summary(samples, positions, 'x')
        self.assertEqual(s['buckets']['c1']['samples'], 1)
        self.assertEqual(s['buckets']['c4'], dict(samples=0, rounds=0, tokens_per_round=None, round_ms=None, step_basis=None, stream_tok_s=None,
                                                  aggregate_tok_s=None, running_mean=None))
        self.assertEqual(s['buckets']['c1']['aggregate_tok_s'], round(110 / 30, 3))
        self.assertEqual(s['rounds'], 115.0)
        # Position 0 has no verified counter: every round verified it. Position 1 reports its own base.
        self.assertEqual([(p['position'], p['verified'], p['acceptance_pct'], p['conditional_pct']) for p in s['positions']],
                         [(0, 115.0, 69.57, 69.57), (1, 40.0, 50.0, 25.0)])


class ExpertLoadTests(unittest.TestCase):
    def test_empty_or_zero_load(self):
        for loads in (None, {}, {'a': 0}, {'a': -1, 'b': float('nan')}, {'a': 'x'}):
            self.assertIsNone(mon.expert_load_stats(loads))

    def test_uniform_load(self):
        s = mon.expert_load_stats({i: 10 for i in range(8)})
        self.assertEqual((s['experts'], s['observed'], s['gini'], s['cv'], s['normalized_entropy'], s['cold_experts']), (8, 8, 0.0, 0.0, 1.0, 0))
        self.assertEqual((s['max_share_pct'], s['max_over_uniform'], s['effective_experts'], s['total']), (12.5, 1.0, 8.0, 80.0))
        self.assertEqual(mon.expert_load_stats({'only': 3})['normalized_entropy'], 1.0)

    def test_skewed_load_and_cold_experts(self):
        s = mon.expert_load_stats({'0': 70, '1': 10, '2': 10, '3': 10}, num_experts=10, top=2)
        self.assertEqual((s['experts'], s['observed'], s['cold_experts']), (10, 4, 6))
        self.assertEqual((s['max_share_pct'], s['max_over_uniform'], s['top5pct_share_pct']), (70.0, 7.0, 70.0))
        self.assertEqual(s['hot'], [dict(expert='0', share_pct=70.0, x_uniform=7.0), dict(expert='1', share_pct=10.0, x_uniform=1.0)])
        self.assertAlmostEqual(s['gini'], 0.78, places=4)
        self.assertTrue(0 < s['normalized_entropy'] < 0.5)
        self.assertTrue(s['effective_experts'] < 3)
        self.assertEqual(len(mon.expert_load_stats({i: i + 1 for i in range(40)})['hot']), 8)

    def test_router_metrics_from_both_transports(self):
        hot = {('3', str(i)): (40.0 if i == 0 else 1.0) for i in range(16)}
        scenario = support.Scenario(moe=dict(active_k=6.5, distinct=40, nominal_k=10), expert_tokens=hot)
        for s in summaries(scenario)[:2]:
            m = s['moe']
            self.assertTrue(m['available'])
            self.assertEqual((m['active_k']['mean'], m['pruning_rate_pct'], m['nominal_k']), (6.5, 35.0, 10))
            self.assertEqual(m['steps'], 10)                       # idle steps report nominal_k and are left out
            self.assertEqual(m['distinct_experts_per_step']['max'], 48.0)
            load = m['expert_load']
            self.assertEqual(load['metric'], 'vllm:moe_expert_tokens_total')
            self.assertEqual((load['experts'], load['hot'][0]['expert'], load['max_share_pct']), (16, '3/0', round(100 * 40 / 55, 3)))

    def test_router_series_without_samples(self):
        snaps = support.Scenario().snapshots()
        for snap in snaps:
            snap['metrics']['vllm:moe_router_calls_total'] = 5.0
        m = mon.local_summary(snaps, 'spark-a')['moe']
        self.assertFalse(m['available'])
        m = mon.summarize(mon.SnapshotSource(snaps), 'spark-a')['moe']
        self.assertIn('vllm:moe_router_calls_total present on spark-a but no active_k samples', m['reason'])

    def test_active_k_from_sum_and_count(self):
        snaps = support.Scenario().snapshots()
        for i, snap in enumerate(snaps):
            snap['metrics'].update({'vllm:moe_active_k_sum': 7.0 * 100 * i, 'vllm:moe_active_k_count': 100.0 * i,
                                    'vllm:moe_distinct_experts_bucket': {'inf': i}})
        m = mon.local_summary(snaps, 'spark-a')['moe']
        self.assertEqual((m['active_k']['mean'], m['pruning_rate_pct']), (7.0, 30.0))
        self.assertEqual(m['metrics'], ['vllm:moe_active_k_count', 'vllm:moe_active_k_sum'])
        self.assertIsNone(m['distinct_experts_per_step'])


class PhaseTests(unittest.TestCase):
    def test_segment_tokens_interpolates_and_handles_open_bucket(self):
        seg = mon.segment_tokens({1000.0: 2, 2000.0: 2, 10000.0: 3, math.inf: 4})
        self.assertEqual(seg['<1K'], dict(count=2.0, tokens=1000.0))
        self.assertAlmostEqual(seg['1K–8K']['count'], 6192 / 8000)
        self.assertAlmostEqual(seg['1K–8K']['tokens'], 6192 / 8000 * 5096)
        self.assertAlmostEqual(seg['>8K']['count'], 1808 / 8000 + 1)
        self.assertAlmostEqual(seg['>8K']['tokens'], 1808 / 8000 * 9096 + 15000)
        self.assertEqual(mon.segment_tokens({}), {k: dict(count=0.0, tokens=0.0) for k in mon.SEGMENTS})
        self.assertEqual(mon.segment_tokens({100.0: 0, math.inf: 2})['>8K'], dict(count=2.0, tokens=2 * 1.5 * 8192))
        # A non-monotone cumulative histogram is clamped to its running maximum instead of going negative.
        self.assertEqual(mon.segment_tokens({50.0: 6, 100.0: 5})['<1K'], dict(count=6.0, tokens=150.0))

    def test_match_segments_gives_long_prompts_the_slow_buckets(self):
        latency = {0.1: 3, 1.0: 5, math.inf: 6}
        parts = mon.match_segments(latency, {'<1K': 3, '1K–8K': 2, '>8K': 1})
        self.assertEqual(parts, {'<1K': [(0.0, 0.1, 3)], '1K–8K': [(0.1, 1.0, 2)], '>8K': [(1.0, math.inf, 1)]})
        parts = mon.match_segments(latency, {'<1K': 0, '1K–8K': 4, '>8K': 2})
        self.assertEqual(parts, {'<1K': [], '1K–8K': [(0.0, 0.1, 3), (0.1, 1.0, 1)], '>8K': [(0.1, 1.0, 1), (1.0, math.inf, 1)]})
        # Fewer segment requests than latency observations: the last segment absorbs the remainder.
        self.assertEqual(mon.match_segments(latency, {'<1K': 1, '1K–8K': 0, '>8K': 0})['<1K'], [(0.0, 0.1, 3), (0.1, 1.0, 2), (1.0, math.inf, 1)])
        self.assertEqual(mon.match_segments(latency, dict.fromkeys(mon.SEGMENTS, 0)), {k: [] for k in mon.SEGMENTS})

    def test_prefill_segments_are_separated_and_calibrated(self):
        prompts = {1: [(400, 0.05)] * 4, 2: [(4000, 0.9)] * 2, 3: [(30000, 9.0)], 4: [(400, 0.05), (30000, 9.0)]}
        scenario = support.Scenario(running=(0, 1, 1, 1, 1, 0), prompts=prompts)
        for s in summaries(scenario)[:2]:
            p = s['phases']['prefill']
            self.assertEqual(p['basis'], 'kv_computed_tokens')
            self.assertEqual(p['overall']['count'], 9.0)
            self.assertEqual(p['overall']['mean_tokens'], round((5 * 400 + 2 * 4000 + 2 * 30000) / 9, 1))
            self.assertEqual(p['overall']['mean_ms'], round(1000 * (5 * .05 + 2 * .9 + 2 * 9) / 9, 3))
            seg = p['segments']
            self.assertEqual([seg[k]['count'] for k in mon.SEGMENTS], [5.0, 2.0, 2.0])
            # The mixed step is split with bucket midpoints, so the short segment is an estimate within a bucket width.
            for key, expected, tolerance in zip(mon.SEGMENTS, (50.0, 900.0, 9000.0), (5.0, 1.0, 20.0)):
                self.assertAlmostEqual(seg[key]['mean_ms'], expected, delta=tolerance)
            self.assertAlmostEqual(sum(seg[k]['count'] * seg[k]['mean_ms'] for k in mon.SEGMENTS), 20050.0, delta=1)
            self.assertEqual(p['mixed_steps'], 1)
            self.assertEqual(p['unattributed_requests'], 0.0)
            # Token mass is rescaled to the exact counter, so the segment totals add up to it.
            total = sum(seg[k]['count'] * seg[k]['mean_tokens'] for k in mon.SEGMENTS)
            self.assertAlmostEqual(total, 5 * 400 + 2 * 4000 + 2 * 30000, delta=5)
            self.assertTrue(seg['<1K']['mean_tokens'] < 1024 <= seg['1K–8K']['mean_tokens'] <= 8192 < seg['>8K']['mean_tokens'])
            self.assertTrue(seg['<1K']['tok_s'] > seg['1K–8K']['tok_s'] > seg['>8K']['tok_s'])
            self.assertIsNotNone(p['token_calibration'])
            self.assertEqual(s['phases']['split']['prefill_pct'], round(100 * 20.05 / (20.05 + 45), 2))

    def test_single_segment_recovers_exact_tokens(self):
        p = mon.local_summary(support.Scenario().snapshots(), 'spark-a')['phases']['prefill']
        self.assertEqual(p['segments']['<1K'], dict(count=20.0, p50_ms=50.0, p95_ms=95.0, mean_ms=60.0, mean_tokens=200.0,
                                                    tok_s=3333.3, ms_per_ktok=300.0))
        self.assertEqual(p['segments']['>8K'], dict(count=0.0, p50_ms=None, p95_ms=None, mean_ms=None, mean_tokens=None, tok_s=None, ms_per_ktok=None))
        self.assertEqual(p['token_calibration'], round(200 / 550, 4))

    def test_prefill_without_length_histogram_or_token_counter(self):
        prefill = {0: {0.1: 0, math.inf: 0}, 30: {0.1: 2, math.inf: 3}, 60: {0.1: 2, math.inf: 3}}
        seconds = {0: 0.0, 30: 1.2, 60: 1.2}
        p = mon.prefill_from_histograms(prefill, {}, seconds, 'x', 'prompt_tokens')
        self.assertEqual((p['overall']['count'], p['unattributed_requests'], p['overall']['mean_ms']), (3, 3.0, 400.0))
        self.assertIsNone(p['overall']['tok_s'])
        self.assertIsNone(p['token_calibration'])
        self.assertEqual(p['segments']['<1K']['count'], 0.0)
        lengths = {0: {1000.0: 0, math.inf: 0}, 30: {1000.0: 3, math.inf: 3}, 60: {1000.0: 3, math.inf: 3}}
        p = mon.prefill_from_histograms(prefill, lengths, seconds, 'x', 'prompt_tokens')
        self.assertEqual((p['segments']['<1K']['count'], p['segments']['<1K']['mean_tokens'], p['overall']['tok_s']), (3.0, 500.0, 1250.0))
        self.assertIsNone(mon.prefill_from_histograms({}, {}, {}, 'x', 'y'))
        self.assertIsNone(mon.prefill_from_histograms({0: {1.0: 4}, 30: {1.0: 4}}, lengths, seconds, 'x', 'y'))

    def test_decode_queue_and_chunk_statistics(self):
        prompts = {1: [(6000, 2.0)], 2: [(6000, 2.0)]}
        scenario = support.Scenario(running=(0, 1, 1, 0), prompts=prompts, chunk=2048)
        ph = mon.local_summary(scenario.snapshots(), 'spark-a')['phases']
        self.assertEqual(ph['decode'], dict(seconds=10.0, requests=2.0, generation_tokens=6180.0, stream_tok_s=618.0, round_ms=20.0, rounds=3000.0))
        self.assertEqual(ph['queue'], dict(seconds=0.008, mean_ms=4.0))
        chunks = ph['iteration_tokens']
        self.assertEqual((chunks['iterations'], chunks['prefill_chunks'], chunks['max_le']), (3006.0, 6.0, 2048.0))
        self.assertTrue(1024 < chunks['prefill_chunk_p50'] <= 2048)
        self.assertEqual(ph['mean_prompt_tokens'], 24000.0)
        self.assertEqual(ph['split'], dict(prefill_pct=28.57, decode_pct=71.43))

    def test_phases_absent_without_phase_metrics(self):
        snaps = support.Scenario().snapshots()
        for snap in snaps:
            snap['metrics'] = {k: v for k, v in snap['metrics'].items() if 'prefill' not in k and 'decode_time' not in k}
        s = mon.local_summary(snaps, 'spark-a')
        self.assertIsNone(s['phases'])
        self.assertTrue(s['speculative']['available'])

    def test_decode_only_phases(self):
        snaps = support.Scenario().snapshots()
        for snap in snaps:
            snap['metrics'] = {k: v for k, v in snap['metrics'].items()
                               if 'prefill' not in k and 'queue' not in k and 'iteration' not in k and 'inter_token' not in k}
        ph = mon.local_summary(snaps, 'spark-a')['phases']
        self.assertIsNone(ph['prefill'])
        self.assertIsNone(ph['queue'])
        self.assertIsNone(ph['iteration_tokens'])
        self.assertEqual((ph['decode']['seconds'], ph['decode']['round_ms'], ph['decode']['rounds']), (100.0, None, None))
        self.assertEqual(ph['split'], dict(prefill_pct=0.0, decode_pct=100.0))

    def test_phases_from_request_records(self):
        rows = [dict(tokens=500, prefill_s=0.1, decode_s=2.0, output_tokens=100), dict(tokens=4000, prefill_s=0.8),
                dict(tokens=20000, prefill_s=5.0, decode_s=3.0, output_tokens=200), dict(tokens=-5, prefill_s=1.0)]
        ph = mon.phases_from_requests(rows)
        self.assertEqual(ph['prefill']['overall']['count'], 4.0)
        self.assertEqual({k: v['count'] for k, v in ph['prefill']['segments'].items()}, {'<1K': 1.0, '1K–8K': 1.0, '>8K': 1.0})
        self.assertEqual(ph['prefill']['segments']['>8K'], dict(count=1.0, p50_ms=5000.0, p95_ms=5000.0, mean_ms=5000.0, mean_tokens=20000.0,
                                                               tok_s=4000.0, ms_per_ktok=250.0))
        self.assertEqual(ph['decode'], dict(seconds=5.0, requests=2, generation_tokens=300.0, stream_tok_s=60.0, round_ms=None, rounds=None))
        self.assertEqual(ph['split'], dict(prefill_pct=round(100 * 6.9 / 11.9, 2), decode_pct=round(100 * 5 / 11.9, 2)))
        only = mon.phases_from_requests([dict(tokens=10, prefill_s=0.0)])
        self.assertIsNone(only['decode'])
        self.assertIsNone(only['split'])


class CacheAndSystemTests(unittest.TestCase):
    def test_typed_label_values(self):
        cases = {None: None, '': None, 'None': None, 'True': True, 'False': False, '16': 16, '3.92': 3.92, '1.2884901888e10': 12884901888,
                 'auto': 'auto', 'inf': None, 'nan': None}
        for raw, expected in cases.items():
            self.assertEqual(mon._typed(raw), expected, raw)
            self.assertIs(type(mon._typed(raw)), type(expected), raw)

    def test_kv_pool_configuration_and_prefix_cache(self):
        scenario = support.Scenario(kv_pool_gib=12, kv_tokens=2057607, prefix_hit=0.75, preemptions=3)
        for s in summaries(scenario)[:2]:
            c = s['cache']
            self.assertEqual(c['prefix'], dict(queries=2000.0, hits=1500.0, hit_rate_pct=75.0, cached_prompt_tokens=12000.0, enabled=True))
            self.assertEqual((c['kv_pool_gib'], c['kv_bytes_per_token'], c['preemptions']), (12.0, 6262.1, 3.0))
            self.assertEqual(c['kv_config']['kv_cache_max_concurrency'], 3.92)
            self.assertIsNone(c['kv_config']['gpu_memory_utilization'])
            self.assertNotIn('__name__', c['kv_config'])

    def test_cache_absent_or_partial(self):
        snaps = support.Scenario().snapshots()
        for snap in snaps:
            snap['metrics'] = {k: v for k, v in snap['metrics'].items() if 'cache' not in k and 'preempt' not in k and 'cached' not in k}
        self.assertIsNone(mon.local_summary(snaps, 'spark-a')['cache'])
        for i, snap in enumerate(snaps):
            snap['metrics']['vllm:prefix_cache_queries_total'] = 10.0 * i
        c = mon.local_summary(snaps, 'spark-a')['cache']
        self.assertEqual(c['prefix'], dict(queries=110.0, hits=None, hit_rate_pct=None, cached_prompt_tokens=None, enabled=None))
        self.assertEqual((c['kv_config'], c['kv_pool_gib'], c['kv_bytes_per_token'], c['preemptions']), (None, None, None, None))

    def test_memory_pressure_signals(self):
        available = [60, 58, 40, 22, 9, 6, 6, 30, 55, 58, 60, 60]
        scenario = support.Scenario(mem_available_gib=available, oom_kills=2)
        for s in summaries(scenario)[:2]:
            self.assertEqual(s['system'], dict(mem_free_gib=50.0, cached_gib=20.0, swap_total_gib=0.0, swap_used_gib=0.0, oom_kills=2.0,
                                               container_oom_killed=0.0, container_restarts=0.0))
            self.assertEqual((s['host_ram']['mem_available_gib'], s['host_ram']['min_available_gib']), (60.0, 6.0))
            self.assertEqual(s['host_ram']['used_gib'], 61.625)

    def test_system_signals_absent(self):
        snaps = support.Scenario(capture_free=False).snapshots()
        for snap in snaps:
            snap['metrics'] = {k: v for k, v in snap['metrics'].items() if not k.startswith(('node_', 'spark_'))}
        s = mon.local_summary(snaps, 'spark-a')
        self.assertIsNone(s['system'])
        self.assertIsNone(s['gpu'])
        self.assertEqual(s['host_ram'], dict(source=None, mem_total_gib=None, mem_available_gib=None, min_available_gib=None, used_gib=None, breakdown=None))

    def test_swap_use_is_reported(self):
        snaps = support.Scenario().snapshots()
        for snap in snaps:
            snap['metrics'].update(node_memory_SwapTotal_bytes=8.0 * mon.GiB, node_memory_SwapFree_bytes=5.5 * mon.GiB)
            del snap['metrics']['node_memory_MemFree_bytes']
        sysm = mon.local_summary(snaps, 'spark-a')['system']
        self.assertEqual((sysm['swap_total_gib'], sysm['swap_used_gib'], sysm['mem_free_gib']), (8.0, 2.5, None))

    def test_host_ram_breakdown(self):
        b = dict(weights_gib=40.0, kv_gib=12.0, scratch_gib=4.0)
        row = mon.host_ram(121.625 * mon.GiB, 60 * mon.GiB, 59 * mon.GiB, b, 'x')
        self.assertEqual(row['breakdown'], dict(b, other_gib=5.625))
        self.assertEqual(mon.host_ram(breakdown=dict(weights_gib=1.0))['breakdown'], dict(weights_gib=1.0))
        self.assertEqual(mon.host_ram(10 * mon.GiB, 4 * mon.GiB, breakdown=dict(b, kv_gib=None))['breakdown'], dict(b, kv_gib=None))


class TensorfoldFamilyTests(unittest.TestCase):
    def test_tensorfold_family_uses_the_same_summaries(self):
        scenario = support.Scenario(family='tensorfold')
        for s in summaries(scenario)[:2]:
            self.assertEqual(s['family'], 'tensorfold')
            self.assertIn('tensorfold:spec_decode_num_accepted_tokens_total', s['mtp']['metric'])
            self.assertEqual(s['speculative']['tokens_per_round'], 2.06)
            self.assertEqual(s['phases']['prefill']['overall']['tok_s'], 3333.3)
            self.assertEqual(s['cache']['kv_pool_gib'], 12.0)

    def test_family_without_mtp_falls_back_to_running_gauge(self):
        snaps = support.Scenario(family='tensorfold').snapshots()
        for snap in snaps:
            snap['metrics'] = {k: v for k, v in snap['metrics'].items() if 'spec_decode' not in k}
        s = mon.local_summary(snaps, 'spark-a')
        self.assertEqual(s['family'], 'tensorfold')
        self.assertFalse(s['mtp']['available'])
        self.assertEqual(s['speculative'], dict(available=False, source='capture_snapshots', reason='No MTP acceptance metrics found'))
        self.assertTrue(s['active'])


class LocalRecordTests(unittest.TestCase):
    def test_request_records_with_phases_and_cached_tokens(self):
        rows = [dict(prompt_tokens=6000, cached_tokens=5000, ttft_ms=150, prefill_ms=100, decode_s=4.0, completion_tokens=400, tpot_ms=10),
                dict(usage=dict(prompt_tokens=12000, cached_prompt_tokens=0, output_tokens=50), ttft_s=2.5, prefill_time=2.0, decode_time=1.0),
                dict(input_tokens=300, prefill_s=0.03, cached_tokens=900),
                dict(prompt_tokens=100, ttft_ms=20)]
        s = mon.local_summary(rows, 'spark-a')
        ph = s['phases']
        self.assertEqual(ph['source'], 'request_samples')
        self.assertEqual({k: v['count'] for k, v in ph['prefill']['segments'].items()}, {'<1K': 2.0, '1K–8K': 0.0, '>8K': 1.0})
        self.assertEqual(ph['prefill']['segments']['<1K']['mean_tokens'], 500.0)       # 1000 computed + 0 (cached exceeds prompt)
        self.assertEqual(ph['prefill']['segments']['>8K']['tok_s'], 6000.0)
        self.assertEqual(ph['decode'], dict(seconds=5.0, requests=2, generation_tokens=450.0, stream_tok_s=90.0, round_ms=None, rounds=None))
        self.assertEqual(s['ttft']['overall']['count'], 3)
        self.assertEqual(s['tpot']['overall']['p50_ms'], 10.0)
        self.assertTrue(s['active'])
        self.assertEqual(s['errors'], [])

    def test_mtp_records_with_rounds_step_time_and_positions(self):
        rows = ([dict(running=1, accepted=110, drafted=200, rounds=100, round_ms=20, seconds=2.0, accepted_per_pos=[70, 40]) for _ in range(3)]
                + [dict(concurrency=4, mtp_accepted=60, mtp_drafted=200, drafts=100, step_time=0.021, seconds=2.1, accepted_per_position=[45, 15, None])
                   for _ in range(3)]
                + [dict(running=8, accepted=1, drafted=2, accepted_per_pos='bad')])
        s = mon.local_summary(rows, 'spark-a')
        sp = s['speculative']
        self.assertEqual(sp['source'], 'telemetry_samples')
        self.assertEqual(sp['rounds_basis'], 'draft_rounds_counter')
        self.assertEqual([(p['position'], p['accepted']) for p in sp['positions']], [(0, 345.0), (1, 165.0)])
        self.assertEqual((sp['buckets']['c1']['round_ms'], sp['buckets']['c1']['step_basis']), (20.0, 'inter_token_latency'))
        self.assertEqual(sp['buckets']['c4']['round_ms'], 21.0)
        row, = sp['decomposition']
        self.assertEqual((row['bucket'], row['cause']), ('c4', 'mtp_acceptance'))
        self.assertEqual(s['mtp']['buckets']['c4']['acceptance_pct'], 30.0)
        self.assertEqual(s['mtp']['spread_pp'], 25.0)

    def test_expert_count_records(self):
        rows = [dict(layer=3, expert_counts=[5, 0, 1]), dict(layer=3, expert_counts={'0': 5, '2': 'x'}),
                dict(expert_tokens={'7': 2}), dict(expert_counts='nope')]
        s = mon.local_summary(rows, 'spark-a')
        load = s['moe']['expert_load']
        self.assertFalse(s['moe']['available'])
        self.assertEqual((load['observed'], load['total'], load['hot'][0]), (4, 13.0, dict(expert='3/0', share_pct=76.923, x_uniform=3.08)))
        self.assertEqual(s['errors'], [])
        both = mon.local_summary(rows + [dict(active_k=6, distinct_experts=30)], 'spark-a')['moe']
        self.assertTrue(both['available'])
        self.assertEqual(both['expert_load']['observed'], 4)

    def test_records_override_snapshot_estimates_but_keep_snapshot_load(self):
        scenario = support.Scenario(expert_tokens={('3', '0'): 9.0, ('3', '1'): 1.0}, moe=dict(active_k=6.5))
        rows = scenario.snapshots() + [dict(prompt_tokens=500, ttft_ms=40, prefill_ms=30), dict(active_k=5.0), 'not a record', None]
        s = mon.local_summary(rows, 'spark-a')
        self.assertEqual(s['ttft']['source'], 'request_samples')
        self.assertEqual(s['phases']['source'], 'request_samples')
        self.assertEqual(s['moe']['active_k']['mean'], 5.0)
        self.assertEqual(s['moe']['expert_load']['metric'], 'vllm:moe_expert_tokens_total')
        self.assertEqual(s['cache']['kv_pool_gib'], 12.0)

    def test_load_records_shapes(self):
        with support.scratch() as folder:
            folder = Path(folder)
            (folder / 'a.jsonl').write_text('{"prompt_tokens": 1, "ttft_ms": 2}\n\n{"active_k": 3}\n')
            (folder / 'b.json').write_text(json.dumps([dict(active_k=4)]))
            (folder / 'c.json').write_text(json.dumps(dict(records=[dict(active_k=5), 'skip'], samples=[dict(active_k=6)])))
            (folder / 'd.json').write_text(json.dumps(dict(active_k=7)))
            (folder / 'named.metrics').write_text('vllm:num_requests_running 2\n')
            self.assertEqual(len(mon.load_records(folder / 'a.jsonl')), 2)
            self.assertEqual(mon.load_records(folder / 'c.json'), [dict(active_k=5), dict(active_k=6)])
            self.assertEqual(mon.load_records(folder / 'd.json'), [dict(active_k=7)])
            records = mon.load_records(folder)
            self.assertEqual(len(records), 7)
            self.assertEqual(records[-1]['kind'], 'snapshot')                # non-numeric stem: timestamp from mtime
            self.assertEqual(records[-1]['ts'], round((folder / 'named.metrics').stat().st_mtime, 3))
            (folder / 'telemetry.jsonl').write_text(json.dumps(dict(kind='snapshot', ts=1, metrics={})) + '\n')
            self.assertEqual(sum(r.get('kind') == 'snapshot' for r in mon.load_records(folder)), 1)   # .metrics files are not re-read
            (folder / 'bad.json').write_text('{broken')
            with self.assertRaises(ValueError):
                mon.load_records(folder / 'bad.json')
            with self.assertRaises(OSError):
                mon.load_records(folder / 'missing.json')

    def test_load_snapshot_and_breakdown(self):
        node = mon.local_summary(support.Scenario().snapshots(), 'spark-a', 'A')
        peer = dict(node, node='spark-b', label='B')
        with support.scratch() as folder:
            folder = Path(folder)
            (folder / 'node.json').write_text(json.dumps(node))
            (folder / 'report.json').write_text(json.dumps(dict(monitoring=dict(node=node), memory=dict(weights_gib=40.0, kv_gib=12.0, label='w25'))))
            (folder / 'plain.json').write_text(json.dumps(dict(weights=2**30, kv_virtual=2**31, scratch={'a_peak_increment_bytes': 2**29})))
            (folder / 'ab.json').write_text(json.dumps(dict(monitoring=dict(ab=dict(a=node, b=peer)))))
            (folder / 'other.json').write_text(json.dumps(dict(weights={})))
            self.assertEqual(mon.load_snapshot(folder / 'node.json')['source'], 'snapshot:node.json')
            self.assertEqual(mon.load_snapshot(folder / 'report.json')['label'], 'A')
            self.assertEqual(mon.load_snapshot(folder / 'ab.json')['node'], 'spark-a')
            self.assertEqual(mon.load_snapshot(folder / 'ab.json', 1)['node'], 'spark-b')
            again = dict(mon.load_snapshot(folder / 'node.json'))
            (folder / 'again.json').write_text(json.dumps(again))
            self.assertEqual(mon.load_snapshot(folder / 'again.json')['source'], 'snapshot:node.json')
            with self.assertRaises(ValueError) as caught:
                mon.load_snapshot(folder / 'other.json')
            self.assertIn('not a spark-profiler telemetry snapshot', str(caught.exception))
            self.assertIsNone(mon.load_breakdown(None))
            self.assertIsNone(mon.load_breakdown(''))
            self.assertEqual(mon.load_breakdown(folder / 'report.json'), dict(weights_gib=40.0, kv_gib=12.0, scratch_gib=None, label='w25'))
            self.assertEqual(mon.load_breakdown(folder / 'plain.json'),
                             dict(weights_gib=1.0, kv_gib=2.0, scratch_gib=0.5, kv_basis='reservation', label=None))
            self.assertIsNone(mon.load_breakdown(folder / 'other.json'))


class CompareTests(unittest.TestCase):
    def rows(self, a, b):
        return {(r['group'], r['metric']): r for r in mon.compare(a, b)['rows']}

    def test_new_rows_and_directions(self):
        fast = mon.local_summary(support.Scenario(moe=dict(active_k=6.5)).snapshots(), 'spark-a', 'A')
        slow = mon.local_summary(support.Scenario(target='spark-b', step_ms=lambda r: 30.0 if r < 2 else 40.0, prefix_hit=0.5,
                                                  acceptance=lambda r: (0.5, 0.3), mem_available_gib=20.0,
                                                  prompts={i: [(200, 0.12)] * 2 for i in range(1, 12)}).snapshots(), 'spark-b', 'B')
        rows = self.rows(fast, slow)
        expected = {('Throughput', 'prefill (computed tokens)'): 'a', ('TPOT', 'decode round'): 'a', ('MTP', 'tokens per round'): 'a',
                    ('KV cache', 'prefix hit rate'): 'a', ('Host RAM', 'MemAvailable'): 'a', ('Host RAM', 'used'): 'a'}
        for key, winner in expected.items():
            self.assertEqual(rows[key]['better'], winner, key)
        swapped = self.rows(slow, fast)
        for key in expected:
            self.assertEqual(swapped[key]['better'], 'b', key)
        self.assertEqual(rows[('MoE router', 'distinct experts / step')]['badge'], 'Δ n/a')
        self.assertIsNone(rows[('MoE router', 'active_k mean')]['better'])
        self.assertEqual(rows[('Host RAM', 'MemTotal')]['badge'], 'Δ +0.0%')
        self.assertEqual(rows[('TPOT', 'decode round')]['unit'], 'ms')
        self.assertTrue(rows[('TPOT', 'decode round')]['delta_pct'] < 0)

    def test_ties_zero_baselines_and_notes(self):
        a = mon.local_summary(support.Scenario().snapshots(), 'spark-a', 'A')
        same = self.rows(a, a)
        self.assertEqual(same[('MTP', 'tokens per round')]['better'], 'tie')
        self.assertEqual(same[('KV cache', 'prefix hit rate')]['badge'], 'Δ +0.0%')
        zero = json.loads(json.dumps(a))
        zero['cache']['prefix']['hit_rate_pct'] = 0.0
        row = self.rows(a, zero)[('KV cache', 'prefix hit rate')]
        self.assertEqual((row['delta'], row['delta_pct'], row['badge'], row['better']), (75.0, None, 'Δ +75 %', 'a'))
        idle = mon.empty_summary('spark-b', 'B', 'unreachable')
        result = mon.compare(a, idle)
        self.assertEqual(result['notes']['inactive'], ['B'])
        self.assertEqual(sorted(result['notes']['moe_unavailable']), ['a', 'b'])
        self.assertTrue(all(r['better'] is None and r['badge'] == 'Δ n/a' for r in result['rows']))
        json.dumps(result, allow_nan=False)


class HistogramEdgeTests(unittest.TestCase):
    def test_quantile_edges(self):
        buckets = {0.1: 2, 1.0: 4, math.inf: 4}
        self.assertEqual(mon.hist_quantile(buckets, .5), 0.1)
        self.assertAlmostEqual(mon.hist_quantile(buckets, .75), 0.55)
        self.assertEqual(mon.hist_quantile(buckets, 1.5), 1.0)              # beyond the last observation: last finite bound
        self.assertEqual(mon.hist_quantile({0.1: 0, math.inf: 3}, .5), 0.1)    # everything in the open bucket
        self.assertIsNone(mon.hist_quantile({}, .5))
        self.assertIsNone(mon.hist_quantile({0.1: 0, math.inf: 0}, .5))
        self.assertEqual(mon.hist_stats({}), dict(count=0.0, p50_ms=None, p95_ms=None, mean_ms=None))

    def test_exposition_skips_unparsable_values(self):
        text = 'vllm:num_requests_running{engine="0"} abc\nvllm:num_requests_running{engine="1"} 2\nvllm:num_requests_waiting -Inf\n'
        self.assertEqual(mon.parse_exposition(text), {'vllm:num_requests_running': 2.0})

    def test_labeled_series_without_numeric_samples(self):
        source = mon.SnapshotSource([dict(ts=0, metrics={'vllm:a_total|series': {'0': 'bad', '1': 1.0}}),
                                     dict(ts=30, metrics={'vllm:a_total|series': {'0': None, '1': 4.0}})])
        self.assertEqual(source.labeled('vllm:a_total', ('position',)), {'1': 3.0})

    def test_ttft_without_prompt_lengths_is_unattributed(self):
        ttft = {0: {0.5: 0, math.inf: 0}, 30: {0.5: 3, math.inf: 4}, 60: {0.5: 3, math.inf: 4}}
        sums, counts = {0: 0.0, 30: 2.0, 60: 2.0}, {0: 0, 30: 4, 60: 4}
        t = mon.ttft_from_histograms(ttft, {}, sums, counts, 'x')
        self.assertEqual((t['overall']['count'], t['overall']['mean_ms'], t['unattributed_requests'], t['steps_with_requests'], t['mixed_steps']),
                         (4.0, 500.0, 4.0, 1, 0))
        self.assertEqual(t['segments'], {k: dict(count=0, p50_ms=None, p95_ms=None, mean_ms=None) for k in mon.SEGMENTS})
        self.assertIsNone(mon.ttft_from_histograms({0: {0.5: 1}, 30: {0.5: 1}}, {}, {}, {}, 'x'))       # no new requests in the window
        self.assertIsNone(mon.ttft_from_histograms({}, {}, {}, {}, 'x'))

    def test_acceptance_sample_without_a_drafted_sample_is_skipped(self):
        snaps = support.Scenario().snapshots()
        full = mon.local_summary(snaps, 'spark-a')['mtp']['overall']['samples']
        del snaps[4]['metrics']['vllm:spec_decode_num_draft_tokens_total']
        partial = mon.local_summary(snaps, 'spark-a')['mtp']
        # The scrape at step 4 lost the drafted counter: steps 4 and 5 have no (accepted, drafted) pair on the same timestamp.
        self.assertEqual((full, partial['overall']['samples']), (10, 8))
        self.assertEqual(partial['overall']['acceptance_pct'], 53.0)


class DurationTests(unittest.TestCase):
    def test_parse_duration(self):
        cases = {'30s': 30, '5m': 300, '1h': 3600, '2d': 172800, '90': 90, '1.5h': 5400, ' 4h ': 14400, 15: 15}
        for text, seconds in cases.items():
            self.assertEqual(mon.parse_duration(text), seconds, text)
        for bad in ('', 'soon', '5 minutes', '-5m', '1w', 'h'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mon.parse_duration(bad)

    def test_window_end_is_aligned_to_the_step(self):
        with support.mocked_prometheus(support.Scenario()) as calls:
            s = mon.prom_summary(URL, 'spark-a', window=120, step=30, end=1_700_000_344.5)
        self.assertEqual((s['window']['start'], s['window']['end']), (1_700_000_220.0, 1_700_000_340.0))
        self.assertTrue(all(float(q['end'][0]) == 1_700_000_340.0 for _, q in calls))


if __name__ == '__main__':
    unittest.main()
