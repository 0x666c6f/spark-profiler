"""Ranked optimization detectors: every family, its degraded paths and the ROI ranking."""
import json
import math
import unittest
from pathlib import Path
from unittest import mock

import support
from spark_profiler import memory_budget, monitoring as mon, optimizer as opt, startup_parser, trace_analyzer
from spark_profiler.weight_ledger import ledger

SEG = mon.SEGMENTS
REQUIRED = ('id', 'detector', 'category', 'title', 'status', 'severity', 'confidence', 'effort', 'roi_score', 'priority_rank',
            'summary', 'estimated_impact', 'impact', 'evidence', 'recommendations', 'recommendation', 'flags', 'sources')


def setUpModule():
    global FOLDER, MODEL, W, W25, MX
    folder = support.scratch()
    unittest.addModuleCleanup(folder.cleanup)
    FOLDER = Path(folder.name)
    MODEL = support.rich_model(FOLDER)
    W, W25, MX = ledger(MODEL), ledger(MODEL, protect=(), moe_format='W25'), ledger(MODEL, moe_format='MXFP4')


def spec(round_ms=20.0, tokens_per_round=2.06, k=2, positions=(65.0, 41.0), running=1.0, samples=5, buckets=None, decomposition=()):
    table = buckets or {'c1': dict(samples=samples, round_ms=round_ms, step_basis='inter_token_latency', running_mean=running,
                                   tokens_per_round=tokens_per_round)}
    return dict(available=True, source='test', rounds=1000.0, rounds_basis='draft_rounds_counter', acceptance_pct=53.0,
                draft_tokens_per_round=k, tokens_per_round=tokens_per_round,
                positions=[dict(position=i, acceptance_pct=p) for i, p in enumerate(positions)] if positions else None,
                buckets=table, decomposition=list(decomposition), note='test')


def phases(segments=None, chunk=None, max_le=None, round_ms=None, mean_prompt=None):
    rows = {key: dict(count=0, mean_tokens=None, mean_ms=None, tok_s=None, ms_per_ktok=None) for key in SEG}
    for key, (count, tokens, ms) in (segments or {}).items():
        rows[key] = dict(count=count, mean_tokens=tokens, mean_ms=ms, tok_s=1000 * tokens / ms, ms_per_ktok=1000 * ms / tokens)
    return dict(source='test', prefill=dict(basis='kv_computed_tokens', source='test', segments=rows) if segments else None,
                decode=dict(round_ms=round_ms) if round_ms else None,
                iteration_tokens=dict(prefill_chunk_p50=chunk, max_le=max_le) if chunk else None, mean_prompt_tokens=mean_prompt)


def node(**kw):
    return dict(dict(node='spark-a', label='Spark A', window=dict(counter_resets=0)), **kw)


def report(node_summary=None, weights=None, **kw):
    out = dict(kw)
    if node_summary is not None:
        out['monitoring'] = dict(node=node_summary, ab=None)
    if weights is not None:
        out['weights'] = weights
    return out


def one(fn, rep, key=None):
    rows = fn(opt.Context(rep))
    return rows[0] if key is None else next(r for r in rows if r['id'] == key)


def timed(rows, k=2):
    """Samples for speculative_summary from ``[(running, step ms, tokens per round)]``."""
    out = []
    for running, ms, per_round in rows:
        rounds = running * 30 / (ms / 1000)
        out.append(dict(running=running, accepted=(per_round - 1) * rounds, drafted=k * rounds, rounds=rounds,
                        generation=per_round * rounds, seconds=30, itl_seconds=rounds * ms / 1000, itl_count=rounds))
    return out


class HelperTests(unittest.TestCase):
    def test_bandwidth_model(self):
        m = opt.Bandwidth(W)
        self.assertAlmostEqual(m.touched(1), 6.5 / 512)
        self.assertEqual(m.touched(0), 0)
        self.assertAlmostEqual(m.touched(10 ** 6), 1.0)
        self.assertAlmostEqual(m.bytes(1), sum(W['active_bytes'].values()), delta=1)
        self.assertAlmostEqual(m.bytes(10 ** 6), m.fixed + m.routed_all, delta=1)
        self.assertLess(m.bytes(1), m.bytes(64))
        self.assertAlmostEqual(m.floor_ms(1), 1000 * m.bytes(1) / 273e9)
        self.assertEqual(m.layers, 28)
        self.assertEqual(m.per_expert, 4096 * 768 * 2)
        draft = sum(v for k, v in W['active_bytes'].items() if k.startswith('mtp'))
        self.assertGreater(draft, 0)
        self.assertAlmostEqual(opt.Bandwidth(W, 3).fixed - m.fixed, 2 * draft)
        # A ledger without the moe block falls back to the routed share and reports no touch model.
        legacy = opt.Bandwidth(dict(active_bytes={'MoE experts': 100.0, 'GDP': 50.0}, topk=10, prune=.5))
        self.assertIsNone(legacy.touched(8))
        self.assertEqual(legacy.bytes(8), 150.0)
        self.assertEqual(legacy.active_k, 5)

    def test_crossing_clean_and_size(self):
        self.assertAlmostEqual(opt.crossing(lambda x: x - 100), 100, places=3)
        self.assertEqual(opt.crossing(lambda x: 1), 1.0)
        self.assertIsNone(opt.crossing(lambda x: -1))
        self.assertEqual(opt.clean(dict(a=math.nan, b=(1, math.inf), c={1: 1 / 3}, d={'x'})),
                         dict(a=None, b=[1, None], c={'1': 0.333333}, d=['x']))
        self.assertEqual(opt.clean(1e20), 1e20)
        self.assertEqual([opt.size(1.5e9), opt.size(2.5e6), opt.size(None)], ['1.50 GB', '2.5 MB', '—'])
        self.assertEqual(opt.pct(1, 4), 25)
        self.assertIsNone(opt.pct(1, 0))
        self.assertEqual(opt.dig(dict(a=dict(b=2)), 'a', 'b'), 2)
        self.assertIsNone(opt.dig(dict(a=3), 'a', 'b'))

    def test_context_tolerates_foreign_reports(self):
        ctx = opt.Context(dict(weights='x', trace=[1], startup=None, memory=3, monitoring='nope', options=[1]))
        self.assertIsNone(ctx.weights)
        self.assertIsNone(ctx.trace)
        self.assertIsNone(ctx.node)
        self.assertEqual((ctx.startup, ctx.memory, ctx.options), ({}, {}, {}))
        self.assertEqual(ctx.decode_step(), (None, None, None))
        self.assertEqual(ctx.moe_format(), (None, None))

    def test_format_detection_precedence(self):
        fmt = lambda **kw: opt.Context(kw).moe_format()
        self.assertEqual(fmt(weights=W, options=dict(moe_format='NVFP4')), ('NVFP4', 'option'))
        self.assertEqual(fmt(weights=W, monitoring=dict(node=node(label='Spark A (W25 v3)'))), ('W25', 'node label'))
        self.assertEqual(fmt(monitoring=dict(node=node(label='Spark B (Baseline MXFP4)'))), ('MXFP4', 'node label'))
        self.assertEqual(fmt(monitoring=dict(node=node(label='nvfp4 canary'))), ('NVFP4', 'node label'))
        self.assertEqual(fmt(weights=W), ('fp3', 'weight ledger'))
        self.assertEqual(fmt(weights=W25), ('W25', 'weight ledger'))
        self.assertEqual(fmt(weights=MX, options=dict(moe_format='bogus')), ('MXFP4', 'weight ledger'))

    def test_decode_step_sources(self):
        step = lambda n: opt.Context(report(n)).decode_step()
        self.assertEqual(step(node(speculative=spec(21.0, running=1.0))), (21.0, 'speculative c1 (inter_token_latency)', 1.0))
        sparse = spec(buckets={'c1': dict(samples=1, round_ms=20.0), 'c4': dict(samples=4, round_ms=30.0, step_basis='request_seconds', running_mean=3.5)})
        self.assertEqual(step(node(speculative=sparse)), (30.0, 'speculative c4 (request_seconds)', 3.5))
        self.assertEqual(step(node(phases=phases(round_ms=19.0))), (19.0, 'inter-token latency', 1.0))
        tpot = node(tpot=dict(overall=dict(p50_ms=10.0)), speculative=spec(buckets=dict(c1=dict(samples=0, round_ms=None)), tokens_per_round=2.0))
        self.assertEqual(step(tpot), (20.0, 'TPOT p50 x tokens per round', 1.0))
        self.assertEqual(step(node(tpot=dict(overall=dict(p50_ms=10.0)))), (10.0, 'TPOT p50 x tokens per round', 1.0))


class RegimeTests(unittest.TestCase):
    def floor(self, tokens=1.0, weights=None, passes=2):
        return opt.Bandwidth(weights or W, passes).floor_ms(tokens)

    def test_unavailable_without_timing(self):
        f = one(opt.regime, {})
        self.assertEqual((f['id'], f['status'], f['roi_score']), ('decode_prefill_regime', 'UNAVAILABLE', 0.0))
        self.assertFalse(f['evidence']['available'])
        self.assertIn('telemetry', f['recommendations'][0])

    def test_decode_regimes(self):
        floor = self.floor()
        for scale, regime, status in ((1.2, 'memory-bandwidth-bound', 'INFO'), (2.0, 'mixed', 'INFO'), (4.0, 'compute/overhead-bound', 'DETECTED')):
            f = one(opt.regime, report(node(speculative=spec(floor * scale)), W))
            d = f['evidence']['decode']
            self.assertEqual((d['regime'], f['status']), (regime, status), scale)
            self.assertAlmostEqual(d['bandwidth_utilization_pct'], 100 / scale, places=3)
            self.assertAlmostEqual(d['bandwidth_floor_ms'], floor, places=5)
            self.assertAlmostEqual(d['residual_ms'], floor * (scale - 1), places=5)
            self.assertTrue(f['estimated_impact'].startswith('[ESTIMATE] '))
        self.assertIn('overhead-bound', f['summary'])
        self.assertIn('launch overhead', f['recommendations'][0])
        self.assertIsNone(f['impact']['gain_pct'])            # no quantified gain: ranked by the severity default
        self.assertEqual(f['impact']['gain_basis'], 'severity default')
        self.assertEqual(opt.rank([f])[0]['roi_score'], 2.8)  # 8 x 0.7 / 2
        # With a second, quantified signal the overhead-bound decode still keeps at least the medium default.
        probe = one(opt.regime, report(node(phases=phases({SEG[1]: (10, 4000, 1200.0)})), W))
        chunk = math.floor(probe['evidence']['boundary']['min_chunk_tokens']) - 1
        small = node(speculative=spec(floor * 4), phases=phases({SEG[1]: (10, 4000, 1200.0)}, chunk=chunk))
        both = one(opt.regime, report(small, W))
        self.assertIn(f'median prefill chunk is {chunk} tokens', both['summary'])
        self.assertEqual(both['impact']['gain_pct'], 8.0)
        alone = one(opt.regime, report(node(phases=phases({SEG[1]: (10, 4000, 1200.0)}, chunk=chunk)), W))
        self.assertTrue(0 < alone['impact']['gain_pct'] < 8.0)   # the chunk signal alone keeps its own smaller gain

    def test_decode_without_weights_keeps_timing(self):
        f = one(opt.regime, report(node(speculative=spec(21.0))))
        self.assertEqual((f['status'], f['confidence']), ('INFO', 'low'))
        self.assertEqual(f['evidence']['decode'], dict(round_ms=21.0, source='speculative c1 (inter_token_latency)', tokens_per_step=1.0))
        self.assertIn('--model-dir', f['recommendations'][-1])
        self.assertIn('bandwidth floor needs the weight ledger', f['estimated_impact'])

    def test_prefill_segments_and_boundary(self):
        short_ms = 1.05 * self.floor(36)
        n = node(speculative=spec(2 * self.floor()),
                 phases=phases({SEG[0]: (400, 36, short_ms), SEG[1]: (3, 2000, 700.0), SEG[2]: (1, 30000, 11000.0)}, chunk=4096, max_le=8192))
        f = one(opt.regime, report(n, W))
        rows = {r['segment']: r for r in f['evidence']['prefill']['segments']}
        self.assertEqual(rows[SEG[0]]['regime'], 'memory-bandwidth-bound')
        self.assertEqual(rows[SEG[0]]['weight_passes'], 1)
        self.assertEqual(rows[SEG[2]]['regime'], 'compute/overhead-bound')
        self.assertEqual(rows[SEG[2]]['weight_passes'], math.ceil(30000 / 4096))
        self.assertAlmostEqual(rows[SEG[0]]['experts_touched_pct'], 100 * (1 - (1 - 6.5 / 512) ** 36), places=4)
        self.assertEqual(f['status'], 'INFO')
        self.assertTrue(any('Short prompts (36 tokens)' in r for r in f['recommendations']))
        b = f['evidence']['boundary']
        model = opt.Bandwidth(W, 2)
        # At the regime boundary compute time equals the bandwidth floor of one pass.
        self.assertAlmostEqual(b['compute_s_per_token'] * b['regime_boundary_tokens'],
                               model.bytes(b['regime_boundary_tokens']) / 273e9, places=3)
        m = b['min_chunk_tokens']
        self.assertAlmostEqual(model.bytes(m) / 273e9 / (b['compute_s_per_token'] * m + model.bytes(m) / 273e9), .2, places=3)
        self.assertGreater(m, b['regime_boundary_tokens'])
        self.assertEqual((b['observed_chunk_p50'], b['observed_chunk_max_le']), (4096, 8192))
        self.assertTrue(any('Keep chunks at or above' in r for r in f['recommendations']))
        self.assertIn('prefill <1K memory-bandwidth-bound', f['estimated_impact'])

    def test_long_prefill_superlinear_and_small_chunks(self):
        n = node(phases=phases({SEG[1]: (10, 4000, 1200.0), SEG[2]: (4, 20000, 9000.0)}, chunk=600, max_le=1024))
        f = one(opt.regime, report(n, W))
        self.assertEqual(f['status'], 'DETECTED')
        self.assertAlmostEqual(f['evidence']['prefill']['long_over_mid_ms_per_ktok'], 1.5)
        self.assertIn('>8K prefill costs 1.50x', f['summary'])
        self.assertIn('median prefill chunk is 600 tokens', f['summary'])
        self.assertGreaterEqual(f['impact']['gain_pct'], 100 * (1 - 1 / 1.5) - .01)
        self.assertEqual(f['impact']['gain_basis'], 'quantified by the detector')
        self.assertGreater(f['evidence']['boundary']['min_chunk_tokens'], 600)
        # Linear scaling and no chunk histogram: nothing to flag.
        calm = one(opt.regime, report(node(phases=phases({SEG[1]: (10, 4000, 1200.0), SEG[2]: (4, 20000, 6000.0)})), W))
        self.assertEqual(calm['status'], 'INFO')
        self.assertNotIn('long_over_mid_ms_per_ktok', calm['evidence']['prefill'])

    def test_trace_phase_and_bottleneck_tags(self):
        trace = dict(rows=[], token_count=8192, gpu_wall_ms=2145.0,
                     buckets=[dict(name='MoE / expert GEMM', bottleneck='compute-bound', incremental_wall_ms=300.0),
                              dict(name='GDP / conv + pack', bottleneck='compute-bound', incremental_wall_ms=100.0),
                              dict(name='Other', bottleneck='unknown', incremental_wall_ms=5.0), dict(name='untagged')])
        f = one(opt.regime, report(weights=W, trace=trace))
        t = f['evidence']['trace']
        self.assertEqual((t['phase'], t['regime']), ('prefill', 'compute/overhead-bound'))
        self.assertEqual(t['bottleneck_ms'], {'compute-bound': 400.0, 'unknown': 5.0})
        self.assertIn('boundary', f['evidence'])
        self.assertIn('prefill trace compute/overhead-bound', f['estimated_impact'])
        self.assertEqual(f['sources'], ['trace'])
        decode = one(opt.regime, report(weights=W, trace=dict(rows=[], token_count=1, gpu_wall_ms=4.0, buckets=[])))
        self.assertEqual(decode['evidence']['trace']['phase'], 'decode')
        self.assertNotIn('boundary', decode['evidence'])
        bare = one(opt.regime, report(trace=dict(rows=[], token_count=4, gpu_wall_ms=0)))
        self.assertNotIn('regime', bare['evidence']['trace'])


class CrossoverTests(unittest.TestCase):
    PREFILL = {SEG[0]: (400, 36, 48.0), SEG[1]: (3, 2000, 700.0), SEG[2]: (1, 30000, 11000.0)}

    def run_pair(self, rep):
        ctx = opt.Context(rep)
        ctx.regime_evidence = opt.regime(ctx)[0]['evidence']
        return opt.crossover(ctx)[0], ctx

    def test_unavailable(self):
        f = one(opt.crossover, {})
        self.assertEqual((f['status'], f['id']), ('UNAVAILABLE', 'moe_format_crossover'))
        self.assertIn('MoE format unknown', f['summary'])
        self.assertEqual(set(f['evidence']['formats']), {'W25', 'fp3', 'MXFP4', 'NVFP4'})
        named = one(opt.crossover, dict(options=dict(moe_format='W25')))
        self.assertIn('no weight ledger', named['summary'])

    def test_modeled_crossover_solves_the_balance(self):
        f, ctx = self.run_pair(report(node(phases=phases(self.PREFILL, chunk=2048)), W25))
        m = f['evidence']['modeled']
        self.assertEqual((m['low_bit'], m['fp4'], m['delta_bpw'], m['dequant_overhead'], m['dequant_overhead_basis']),
                         ('W25', 'MXFP4', 2.0, .25, 'assumed'))
        model = ctx.model
        saving = model.per_expert * 2.0 / 8 / 273e9
        self.assertAlmostEqual(m['saving_us_per_expert_touch'], saving * 1e6, places=4)
        self.assertAlmostEqual(m['decode_bytes_saved_per_step'], 28 * 6.5 * model.per_expert * 2 / 8)
        star, tau = m['crossover_tokens'], m['compute_us_per_pair'] / 1e6
        self.assertAlmostEqual(star * model.active_k * tau * .25 / (512 * model.touched(star) * saving), 1.0, places=4)
        self.assertAlmostEqual(m['crossover_tokens_per_expert'], star * 6.5 / 512, places=4)
        self.assertTrue(m['low_bit_wins_decode'])
        sweep = [r['crossover_tokens'] for r in m['sensitivity']]
        self.assertEqual(sweep, sorted(sweep, reverse=True))          # more dequant overhead, earlier crossover
        self.assertEqual((f['status'], f['confidence'], f['effort']), ('INFO', 'low', 'high'))
        self.assertTrue(any('Hybrid dispatch: W25 below about' in r for r in f['recommendations']))
        self.assertTrue(any('Calibrate the dequant overhead' in r for r in f['recommendations']))
        self.assertIn('crossover near', f['estimated_impact'])

    def test_long_passes_above_the_crossover_are_flagged(self):
        rep = report(node(phases=phases(self.PREFILL, chunk=8192)), W25, options=dict(dequant_overhead=1.0))
        f, _ = self.run_pair(rep)
        m = f['evidence']['modeled']
        self.assertEqual(m['dequant_overhead_basis'], 'option')
        self.assertLess(m['crossover_tokens'], 8192)
        self.assertEqual(m['pass_tokens'], 8192)
        self.assertGreater(m['net_overhead_pct_of_pass'], 3)
        self.assertEqual((f['status'], f['confidence']), ('DETECTED', 'medium'))
        self.assertAlmostEqual(f['impact']['gain_pct'], round(m['net_overhead_pct_of_pass'], 2))
        self.assertIn('sit above the modeled', f['summary'])
        self.assertIn('MOE_FORMAT_DISPATCH', f['flags'])

    def test_trace_calibrates_compute_and_overhead(self):
        trace = dict(rows=[], token_count=8192, gpu_wall_ms=2000.0,
                     buckets=[dict(name='MoE / expert GEMM', summed_ms=400.0), dict(name='MoE / dequant', summed_ms=200.0)])
        f, ctx = self.run_pair(report(weights=W25, trace=trace))
        m = f['evidence']['modeled']
        self.assertEqual(m['dequant_overhead'], .5)
        self.assertEqual(m['dequant_overhead_basis'], 'trace dequant kernel time over expert GEMM time')
        self.assertAlmostEqual(m['compute_us_per_pair'], 400.0 / 1000 / (8192 * 10 * 28) * 1e6, places=6)
        self.assertIn('trace', f['sources'])
        self.assertFalse(any('Calibrate' in r for r in f['recommendations']))

    def test_overhead_exceeding_savings_even_in_decode(self):
        f, _ = self.run_pair(report(node(phases=phases(self.PREFILL)), W25, options=dict(dequant_overhead=500.0)))
        m = f['evidence']['modeled']
        self.assertEqual(m['crossover_tokens'], 1.0)
        self.assertFalse(m['low_bit_wins_decode'])
        self.assertTrue(any('cheaper at every pass size' in r for r in f['recommendations']))

    def test_no_crossover_and_missing_compute_time(self):
        f, _ = self.run_pair(report(node(phases=phases(self.PREFILL)), W25, options=dict(dequant_overhead=1e-9)))
        self.assertIsNone(f['evidence']['modeled']['crossover_tokens'])
        self.assertTrue(any('keeps its bandwidth advantage' in r for r in f['recommendations']))
        self.assertIn('no crossover inside the modeled range', f['estimated_impact'])
        blind, _ = self.run_pair(report(weights=W25))
        self.assertIsNone(blind['evidence']['modeled']['compute_us_per_pair'])
        self.assertTrue(any('Supply a prefill trace' in r for r in blind['recommendations']))

    def test_fp4_running_reports_the_low_bit_saving(self):
        f, _ = self.run_pair(report(node(phases=phases(self.PREFILL)), MX))
        m = f['evidence']['modeled']
        self.assertEqual((f['evidence']['running_format'], m['low_bit'], m['fp4']), ('MXFP4', 'W25', 'MXFP4'))
        self.assertTrue(any('MXFP4 is running: W25 would save' in r for r in f['recommendations']))
        self.assertEqual(f['status'], 'INFO')

    def ab(self, a_ms, b_ms, decode=(20.0, 23.0)):
        tokens = dict(zip(SEG, (500, 3500, 20000)))
        side = lambda label, rows, step: node(label=label, phases=phases(
            {k: (5, tokens[k], rows[i] * tokens[k] / 1000) for i, k in enumerate(SEG) if rows[i]}, round_ms=step))
        a, b = side('Spark A (W25 v3)', a_ms, decode[0]), side('Spark B (Baseline MXFP4)', b_ms, decode[1])
        return dict(monitoring=dict(node=a, ab=dict(a=a, b=b)))

    def test_measured_ab_crossover(self):
        f = one(opt.crossover, self.ab((100.0, 330.0, 420.0), (110.0, 300.0, 330.0)))
        m = f['evidence']['measured_ab']
        self.assertEqual([p['regime'] for p in m['points']], ['decode', *SEG])
        self.assertAlmostEqual(m['points'][0]['a_advantage_pct'], 100 * 3 / 23, places=5)
        self.assertEqual((m['a']['format'], m['b']['format']), ('W25', 'MXFP4'))
        self.assertEqual((m['wins_below'], m['wins_above'], m['last_regime_below'], m['first_regime_above']), ('a', 'b', SEG[0], SEG[1]))
        self.assertTrue(500 < m['crossover_tokens'] < 3500)
        self.assertEqual((f['status'], f['impact']['kind'], f['confidence']), ('DETECTED', 'measured', 'medium'))
        self.assertTrue(f['estimated_impact'].startswith('[MEASURED] Spark A (W25 v3) is faster through <1K'))
        self.assertAlmostEqual(f['impact']['gain_pct'], round(100 * 90 / 330, 2))
        self.assertIn('Dispatch by tokens per pass: W25 below about', f['recommendations'][0])
        self.assertIn('MXFP4 or cached dense tiles above', f['recommendations'][0])

    def test_measured_ab_reversed_none_and_ttft_fallback(self):
        f = one(opt.crossover, self.ab((120.0, 300.0, 300.0), (100.0, 330.0, 420.0), decode=(25.0, 20.0)))
        m = f['evidence']['measured_ab']
        self.assertEqual((m['wins_below'], m['wins_above']), ('b', 'a'))
        self.assertIn('MXFP4 below about', f['recommendations'][0])
        same = one(opt.crossover, self.ab((100.0, 300.0, 400.0), (110.0, 330.0, 440.0)))
        self.assertNotIn('crossover_tokens', same['evidence']['measured_ab'])
        self.assertEqual(same['status'], 'INFO')
        ttft = lambda label, rows: node(label=label, tpot=dict(overall=dict(p50_ms=rows[0])),
                                        ttft=dict(segments={k: dict(p50_ms=v) for k, v in zip(SEG, rows[1:])}))
        a, b = ttft('A w25', (10.0, 50.0, 400.0, 2000.0)), ttft('B mxfp4', (11.0, 55.0, 380.0, 1500.0))
        f = one(opt.crossover, dict(monitoring=dict(node=a, ab=dict(a=a, b=b))))
        points = f['evidence']['measured_ab']['points']
        self.assertEqual({p['basis'] for p in points}, {'decode round / TPOT', 'TTFT p50'})
        self.assertEqual([p['tokens'] for p in points], [1, 512, 4096, 16384])
        self.assertEqual(f['status'], 'DETECTED')
        empty = one(opt.crossover, dict(monitoring=dict(node=node(), ab=dict(a=node(), b=node()))))
        self.assertEqual(empty['status'], 'UNAVAILABLE')

    def test_calibration_points_fit(self):
        points = [dict(format='W25', tokens=1, ms=20), dict(format='W25', tokens=8192, ms=3200), dict(format='MXFP4', tokens=1, ms=23),
                  dict(format='MXFP4', tokens=8192, ms=2600), dict(format='NVFP4', tokens=64, ms=30), 'junk', dict(format='W25', tokens='x', ms=1)]
        f = one(opt.crossover, dict(options=dict(regime_points=points, moe_format='W25')))
        fits = f['evidence']['fits']
        self.assertEqual(set(fits['formats']), {'W25', 'MXFP4'})          # one NVFP4 point cannot be fitted
        slope_a, slope_b = 3180 / 8191, 2577 / 8191
        self.assertAlmostEqual(fits['formats']['W25']['ms_per_token'], slope_a, places=5)
        cross = fits['crossovers'][0]
        self.assertEqual((cross['below'], cross['above'], cross['observed']), ('W25', 'MXFP4', True))
        self.assertAlmostEqual(cross['crossover_tokens'], 1 + 3 / (slope_a - slope_b), places=3)
        self.assertEqual((f['status'], f['impact']['kind']), ('DETECTED', 'measured'))
        self.assertIn('fitted crossover: W25 is faster below', f['summary'])
        self.assertIsNone(opt.linear_fit([(1, 2), (1, 3)]))
        self.assertEqual(opt.fitted_crossovers(None), ({}, []))
        parallel = [dict(format=f, tokens=t, ms=t + i) for i, f in enumerate('ab') for t in (1, 2)]
        self.assertEqual(opt.fitted_crossovers(parallel)[1], [])
        far = [dict(format='a', tokens=1, ms=10), dict(format='a', tokens=2, ms=10.2), dict(format='b', tokens=1, ms=12), dict(format='b', tokens=2, ms=12.1)]
        self.assertFalse(opt.fitted_crossovers(far)[1][0]['observed'])    # extrapolated beyond the measured tokens
        negative = [dict(format='a', tokens=1, ms=10), dict(format='a', tokens=2, ms=12), dict(format='b', tokens=1, ms=11), dict(format='b', tokens=2, ms=14)]
        self.assertEqual(opt.fitted_crossovers(negative)[1], [])


class AttributionTests(unittest.TestCase):
    def test_unavailable(self):
        f = one(opt.attribution, {})
        self.assertEqual((f['status'], f['id']), ('UNAVAILABLE', 'weight_bandwidth_attribution'))
        self.assertIn('--model-dir', f['recommendations'][0])

    def test_groups_cover_every_byte(self):
        f = one(opt.attribution, report(weights=W))
        e = f['evidence']
        groups = {g['key']: g for g in e['groups']}
        self.assertAlmostEqual(sum(g['bytes'] for g in e['groups']), e['bytes_per_step'], delta=1)
        self.assertAlmostEqual(sum(g['share_pct'] for g in e['groups']), 100, places=6)
        self.assertAlmostEqual(e['weight_bytes_per_step'], sum(W['active_bytes'].values()), delta=1)
        self.assertAlmostEqual(groups['routed_experts']['bytes'], W['active_bytes']['MoE experts'])
        self.assertAlmostEqual(groups['lm_head']['bytes'], W['active_bytes']['lm_head'] + W['active_bytes']['Q2'])
        self.assertEqual(set(groups), {'routed_experts', 'shared_experts', 'moe_router_proj', 'gdp_trunk', 'smqa_attention', 'dense',
                                       'lm_head', 'mtp_draft', 'kv_cache', 'other'})
        self.assertEqual(groups['moe_router_proj']['components'], ['MoE', 'MoE router'])
        self.assertEqual(groups['smqa_attention']['formats'].keys(), {'BF16', 'FP8'})
        trunk = sum(groups[k]['bytes'] for k in opt.TRUNK)
        self.assertAlmostEqual(e['non_moe_trunk']['bytes'], trunk)
        self.assertAlmostEqual(e['step_ceiling_per_s'], 273e9 / e['bytes_per_step'], places=5)
        self.assertIsNone(e['tok_s_ceiling'])
        g = groups['gdp_trunk']
        self.assertAlmostEqual(g['ceiling_without_per_s'], 273e9 / (e['bytes_per_step'] - g['bytes']), places=5)
        self.assertAlmostEqual(g['gain_if_removed_pct'], 100 * g['bytes'] / (e['bytes_per_step'] - g['bytes']), places=5)
        self.assertEqual(e['groups'], sorted(e['groups'], key=lambda r: -r['bytes']))
        self.assertEqual((e['context_tokens'], e['context_basis']), (8192, 'default'))

    def test_kv_bytes_and_context_basis(self):
        kv = W['kv']
        per_step = kv['layers'] * (8192 * kv['index_bytes_per_token'] + 8192 * kv['kv_bytes_per_token'])
        self.assertEqual(opt.kv_step_bytes(W, 8192), per_step)
        capped = dict(kv=dict(kv, topk=2048))
        self.assertEqual(opt.kv_step_bytes(capped, 8192), kv['layers'] * (8192 * kv['index_bytes_per_token'] + 2048 * kv['kv_bytes_per_token']))
        self.assertEqual(opt.kv_step_bytes(dict(kv_bytes_per_token=100), 10), 1000)
        self.assertEqual(opt.kv_step_bytes({}, 10), 0)
        basis = lambda rep: one(opt.attribution, rep)['evidence']
        self.assertEqual(basis(report(weights=W, options=dict(context_tokens=1000)))['context_basis'], 'option')
        e = basis(report(node(phases=phases(mean_prompt=16000.0)), W))
        self.assertEqual((e['context_tokens'], e['context_basis']), (16000.0, 'telemetry mean prompt tokens'))
        e = basis(report(weights=W, trace=dict(rows=[], token_count=4096)))
        self.assertEqual((e['context_tokens'], e['context_basis']), (4096, 'trace token count'))
        self.assertEqual([r['context_tokens'] for r in e['kv_sweep']], [1024, 8192, 65536, 262144])
        long = one(opt.attribution, report(weights=W, options=dict(context_tokens=262144)))
        self.assertGreaterEqual(long['evidence']['kv_cache']['share_pct'], 10)
        self.assertTrue(any('KV reads are' in r for r in long['recommendations']))

    def test_next_savings_and_headline(self):
        step = 2 * opt.Bandwidth(W, 2).floor_ms(1)
        f = one(opt.attribution, report(node(speculative=spec(step)), W))
        e = f['evidence']
        saved = [c['bytes_saved'] for c in e['next_savings']]
        self.assertEqual(saved, sorted(saved, reverse=True))
        cells = {(c['group'], c['format']): c for c in e['next_savings']}
        attn = cells['smqa_attention', 'BF16']
        self.assertEqual((attn['to_format'], attn['effort']), ('INT4', 'medium'))
        self.assertAlmostEqual(attn['bytes_saved'], attn['bytes'] * (1 - 4.125 / 16), delta=1)
        self.assertAlmostEqual(attn['ceiling_gain_pct'], 100 * attn['bytes_saved'] / (e['bytes_per_step'] - attn['bytes_saved']), places=5)
        util = e['measured']['bandwidth_utilization_pct'] / 100
        self.assertAlmostEqual(attn['realized_gain_pct'], 100 * attn['bytes_saved'] * util / (e['bytes_per_step'] - attn['bytes_saved'] * util), places=5)
        self.assertLess(attn['realized_gain_pct'], attn['ceiling_gain_pct'])
        self.assertEqual(cells['gdp_trunk', 'INT4']['effort'], 'high')
        self.assertEqual(cells['routed_experts', 'fp3-H64']['to_format'], 'W25')
        self.assertNotIn(('lm_head', 'INT4'), cells)                   # the head is handled by the shortlist / Q2 detector
        best = max(e['next_savings'], key=lambda c: c['gain_per_effort'])
        self.assertIn(best['label'], f['summary'])
        self.assertIn(best['label'], f['estimated_impact'])
        self.assertAlmostEqual(f['impact']['gain_pct'], round(best['realized_gain_pct'], 2))
        self.assertEqual((f['status'], f['effort'], f['confidence']), ('DETECTED', best['effort'], 'medium'))
        self.assertEqual(e['draft_passes'], 2)
        self.assertAlmostEqual(e['tok_s_ceiling'], e['step_ceiling_per_s'] * 2.06, places=4)
        mtp = next(g for g in e['groups'] if g['key'] == 'mtp_draft')
        self.assertAlmostEqual(mtp['bytes'], 2 * W['active_bytes']['mtp'], delta=1)     # one draft pass per drafted token
        self.assertEqual(f['sources'], ['weights', 'telemetry'])
        blind = one(opt.attribution, report(weights=W))
        self.assertEqual((blind['confidence'], blind['sources']), ('low', ['weights']))
        self.assertIsNone(blind['evidence']['measured'])
        self.assertAlmostEqual(blind['impact']['gain_pct'], round(max(blind['evidence']['next_savings'], key=lambda c: c['gain_per_effort'])['ceiling_gain_pct'], 2))

    def test_w25_moves_the_lever_outside_the_experts(self):
        a, b = one(opt.attribution, report(weights=W)), one(opt.attribution, report(weights=W25))
        self.assertLess(b['evidence']['routed_experts']['bytes'], a['evidence']['routed_experts']['bytes'])
        self.assertFalse(any(c['group'] == 'routed_experts' for c in b['evidence']['next_savings']))
        self.assertEqual(b['title'], 'Next bandwidth savings live outside the routed experts')
        self.assertEqual(b['flags'], ['ONLINE_INT4', 'KEEP_ATTN', 'KEEP_LATENT'])                # best lever is a BF16 group
        self.assertGreater(b['evidence']['step_ceiling_per_s'], a['evidence']['step_ceiling_per_s'])

    def test_stock_overlay_target_and_degenerate_ledgers(self):
        stock = ledger(MODEL, profile='stock')
        f = opt.attribution(opt.Context(report(weights=stock), W))[0]
        self.assertEqual(f['evidence']['target_profile']['profile'], 'prod')
        self.assertAlmostEqual(f['evidence']['target_profile']['weight_bytes_per_step'], sum(W['active_bytes'].values()), delta=1)
        self.assertEqual(f['title'], 'Next bandwidth savings live in the routed experts')      # stock experts are still MXFP4
        self.assertIn('MXFP4 → W25', f['estimated_impact'])
        dense = dict(active_bytes={'MoE experts': 100e6}, active_formats={'MoE experts': {'W25-WHT64': 100e6}})
        done = one(opt.attribution, report(weights=dense))
        self.assertEqual((done['status'], done['recommendations']), ('MITIGATED', ['No denser tier modeled for the remaining bytes.']))
        legacy = one(opt.attribution, report(weights=dict(active_bytes={'MoE experts': 100e6, 'GDP': 5e6})))
        self.assertEqual(legacy['status'], 'MITIGATED')              # no per-format detail: nothing to propose
        small = dict(active_bytes={'MoE experts': 1e9, 'GDP': 1e6}, active_formats={'MoE experts': {'W25-WHT64': 1e9}, 'GDP': {'BF16': 1e6}})
        self.assertEqual(one(opt.attribution, report(weights=small))['status'], 'INFO')


class DraftDepthTests(unittest.TestCase):
    def test_unavailable_reasons(self):
        f = one(opt.draft_depth, {})
        self.assertEqual((f['status'], f['summary']), ('UNAVAILABLE', 'No speculative decoding telemetry'))
        why = one(opt.draft_depth, report(node(speculative=dict(available=False, reason='No MTP acceptance metrics found'))))
        self.assertEqual(why['summary'], 'No MTP acceptance metrics found')
        counted = one(opt.draft_depth, report(node(speculative=spec(tokens_per_round=None))))
        self.assertIn('without decode rounds', counted['summary'])

    def test_deeper_draft_is_projected(self):
        f = one(opt.draft_depth, report(node(speculative=spec()), options=dict(draft_cost=.05)))
        e = f['evidence']
        table = {r['k']: r for r in e['speedup_by_k']}
        self.assertEqual(sorted(table), [0, 1, 2, 3, 4])
        self.assertAlmostEqual(table[2]['speedup'], 2.06 / 1.10, places=5)
        self.assertAlmostEqual(table[3]['marginal_acceptance_pct'], 41 * 41 / 65, places=5)       # geometric continuation
        self.assertEqual([table[k]['projected'] for k in (1, 2, 3, 4)], [False, False, True, True])
        self.assertEqual((e['current_k'], e['best_k'], e['draft_cost_basis'], e['per_position_measured']), (2, 4, 'option', True))
        gain = 100 * (table[4]['speedup'] / table[2]['speedup'] - 1)
        self.assertAlmostEqual(e['gain_vs_current_pct'], gain, places=3)
        self.assertAlmostEqual(f['impact']['gain_pct'], gain, places=1)
        self.assertEqual((f['status'], f['confidence'], f['effort'], f['impact']['kind']), ('DETECTED', 'low', 'low', 'estimate'))
        self.assertEqual(f['title'], 'MTP=4 models faster than MTP=2')
        self.assertIn('MTP=3 +', f['recommendations'][0])
        self.assertIn('geometric projection', f['recommendations'][1])
        eff = e['speculative_efficiency']
        self.assertAlmostEqual(eff['speedup_vs_no_mtp'], 2.06 / 1.10, places=5)
        self.assertAlmostEqual(eff['wasted_step_pct'], 100 * (2 - 1.06) * .05 / 1.10, places=5)
        self.assertEqual(f['flags'], ['MTP_TOKENS'])

    def test_shallower_draft_when_last_position_does_not_pay(self):
        f = one(opt.draft_depth, report(node(speculative=spec(tokens_per_round=1.70, positions=(65.0, 5.0))), options=dict(draft_cost=.10)))
        self.assertEqual((f['status'], f['evidence']['best_k'], f['confidence']), ('DETECTED', 1, 'medium'))
        self.assertAlmostEqual(f['impact']['gain_pct'], round(100 * ((1.65 / 1.1) / (1.70 / 1.2) - 1), 2))
        self.assertIn('Drop to MTP=1: draft token 2 is accepted only 5%', f['recommendations'][0])

    def test_current_depth_at_optimum(self):
        f = one(opt.draft_depth, report(node(speculative=spec(tokens_per_round=2.4, positions=(80.0, 60.0))), options=dict(draft_cost=.32)))
        self.assertEqual((f['status'], f['evidence']['best_k'], f['impact']['kind']), ('MITIGATED', 2, 'measured'))
        self.assertEqual(f['title'], 'MTP=2 is at the modeled optimum')
        self.assertTrue(f['estimated_impact'].startswith('[MEASURED] 2.400 tokens per decode round'))
        self.assertEqual(f['roi_score'], 0.0)

    def test_mean_acceptance_and_cost_bases(self):
        f = one(opt.draft_depth, report(node(speculative=spec(tokens_per_round=1.9, positions=None))))
        e = f['evidence']
        self.assertFalse(e['per_position_measured'])
        self.assertTrue(all(r['projected'] for r in e['speedup_by_k'][1:]))
        self.assertAlmostEqual(e['speedup_by_k'][1]['marginal_acceptance_pct'], 45.0, places=5)
        self.assertEqual((e['draft_cost_fraction'], e['draft_cost_basis']), (opt.DEFAULT_DRAFT_COST, 'default assumption'))
        with_ledger = one(opt.draft_depth, report(node(speculative=spec()), W))['evidence']
        draft = W['active_bytes']['mtp']
        self.assertAlmostEqual(with_ledger['draft_cost_fraction'], draft / (sum(W['active_bytes'].values()) - draft), places=6)
        self.assertIn('weight ledger', with_ledger['draft_cost_basis'])
        negative = one(opt.draft_depth, report(node(speculative=spec()), options=dict(draft_cost=-1)))
        self.assertEqual(negative['evidence']['draft_cost_basis'], 'default assumption')


class ConcurrencyTests(unittest.TestCase):
    def summary(self, rows):
        return node(speculative=mon.speculative_summary(timed(rows), source='test'))

    def test_unavailable_and_single_bucket(self):
        f = one(opt.concurrency_attribution, {})
        self.assertEqual((f['status'], f['id']), ('UNAVAILABLE', 'mtp_concurrency_attribution'))
        single = one(opt.concurrency_attribution, report(self.summary([(1, 20, 2.0)] * 4)))
        self.assertEqual(single['status'], 'INFO')
        self.assertIn('fewer than two timed concurrency buckets', single['estimated_impact'])

    def test_step_time_regression_against_the_bandwidth_model(self):
        n = self.summary([(1, 20, 2.0)] * 3 + [(8, 60, 2.0)] * 3)
        f = one(opt.concurrency_attribution, report(n, W))
        row = f['evidence']['decomposition'][0]
        model = opt.Bandwidth(W, 2)
        expected = (20 + model.floor_ms(8) - model.floor_ms(1)) / 20        # the extra expert reads at batch 8, nothing else
        self.assertEqual((row['bucket'], row['cause']), ('c8+', 'step_time'))
        self.assertAlmostEqual(row['step_time_ratio'], 3.0, places=3)
        self.assertAlmostEqual(row['expected_step_ratio'], expected, places=5)
        self.assertAlmostEqual(row['excess_step_ratio'], 3.0 / expected, places=3)
        self.assertEqual(row['expected_basis'], 'reference step + extra weight reads at 273 GB/s')
        self.assertEqual((f['status'], f['severity'], f['title']), ('DETECTED', 'high', 'c8+ slowdown is step time, not MTP acceptance'))
        self.assertEqual(f['impact']['kind'], 'measured')
        self.assertAlmostEqual(f['impact']['gain_pct'], 100 * (row['excess_step_ratio'] - 1), places=1)
        self.assertIn('where the weight-bandwidth model expects', f['recommendations'][0])
        self.assertIn('Acceptance is not the cause', f['recommendations'][-1])
        self.assertIn('0% of the drop is acceptance', f['estimated_impact'])

    def test_step_time_without_ledger_uses_batch_efficiency(self):
        f = one(opt.concurrency_attribution, report(self.summary([(1, 20, 2.0)] * 3 + [(8, 60, 2.0)] * 3)))
        self.assertEqual((f['status'], f['severity']), ('DETECTED', 'medium'))
        self.assertIn('33% of linear scaling', f['recommendations'][0])
        self.assertIsNone(f['impact']['gain_pct'])
        # Step time that grows as the weight model predicts is not a regression.
        model = opt.Bandwidth(W, 2)
        expected = 20 + model.floor_ms(4) - model.floor_ms(1)
        ok = one(opt.concurrency_attribution, report(self.summary([(1, 20, 2.0)] * 3 + [(4, expected, 2.0)] * 3), W))
        self.assertEqual((ok['status'], ok['title']), ('INFO', 'Throughput tracks concurrency as modeled'))
        self.assertAlmostEqual(ok['evidence']['decomposition'][0]['excess_step_ratio'], 1.0, places=3)
        # A reference step below its own bandwidth floor means the model is off: fall back to the byte ratio.
        fast = one(opt.concurrency_attribution, report(self.summary([(1, 1, 2.0)] * 3 + [(4, 3, 2.0)] * 3), W))
        row = fast['evidence']['decomposition'][0]
        self.assertEqual(row['expected_basis'], 'weight bytes ratio')
        self.assertAlmostEqual(row['expected_step_ratio'], model.bytes(4) / model.bytes(1), places=5)

    def test_acceptance_drop_is_not_a_kernel_regression(self):
        f = one(opt.concurrency_attribution, report(self.summary([(1, 20, 2.0)] * 3 + [(4, 20, 1.4)] * 3 + [(8, 20, 2.0)] * 3), W))
        rows = {r['bucket']: r for r in f['evidence']['decomposition']}
        self.assertEqual((rows['c4']['cause'], rows['c8+']['cause']), ('mtp_acceptance', 'none'))
        self.assertAlmostEqual(rows['c4']['stream_drop_pct'], 30.0, places=2)
        self.assertEqual((f['status'], f['title']), ('DETECTED', 'c4 dip is MTP acceptance, not a kernel regression'))
        self.assertAlmostEqual(f['impact']['gain_pct'], 30.0, places=1)
        self.assertIn('draft-head inputs under batching', f['recommendations'][0])
        self.assertIn('100% of the drop is acceptance', f['estimated_impact'])

    def test_acceptance_only_telemetry_falls_back_to_spread(self):
        n = mon.local_summary([dict(running=r, accepted=a, drafted=100) for r, a in [(1, 80), (4, 50), (8, 78)] * 3])
        f = one(opt.concurrency_attribution, report(n))
        self.assertEqual((f['status'], f['title'], f['impact']['kind']), ('DETECTED', 'MTP acceptance drops 30 pp at c4', 'measured'))
        self.assertEqual(f['evidence']['acceptance_pct_by_bucket'], dict(c1=80.0, c4=50.0, **{'c8+': 78.0}))
        self.assertFalse(f['evidence']['step_time_measured'])
        self.assertAlmostEqual(f['impact']['gain_pct'], 100 * (1.8 / 1.5 - 1), places=2)
        self.assertIn('neither confirmed nor excluded', f['summary'])
        stable = mon.local_summary([dict(running=r, accepted=80, drafted=100) for r in (1, 4, 8)] * 3)
        self.assertEqual(one(opt.concurrency_attribution, report(stable))['status'], 'INFO')


class GraphTests(unittest.TestCase):
    def trace(self, name, tokens=1, **kw):
        return trace_analyzer.analyze(support.decode_trace(FOLDER / f'{name}.json', **kw), {}, [], support.PARAMS, tokens)

    def test_unavailable(self):
        f = one(opt.graphs, dict(startup=dict(cuda_graphs=startup_parser.graph_info(['nothing relevant']))))
        self.assertEqual((f['status'], f['id']), ('UNAVAILABLE', 'cuda_graph_launch_overhead'))
        self.assertIn('nsys --cuda-graph-trace=node', f['recommendations'][0])

    def test_graph_breaks_launch_and_sync(self):
        t = self.trace('breaks', replays=3)
        launch = t['launch']
        self.assertEqual((launch['graph_launches'], launch['graph_kernels'], launch['eager_kernels']), (3, 72, 13))
        self.assertEqual(launch['eager_inside_graph_span'], 8)        # stragglers between the first and last replay
        self.assertEqual(launch['top_uncaptured'], [dict(name='straggler_gather', count=8)])
        self.assertEqual(launch['top_eager'][0], dict(name='straggler_gather', count=12))
        f = one(opt.graphs, report(trace=t))
        e = f['evidence']
        self.assertEqual((f['status'], f['severity'], f['confidence'], f['impact']['kind']), ('DETECTED', 'high', 'high', 'measured'))
        for needle in ('graph breaks: 13 kernels', 'launch overhead', 'host/device sync stalls'):
            self.assertIn(needle, f['summary'])
        self.assertIn('straggler_gather', f['recommendations'][0])
        self.assertEqual(e['phase'], 'decode')
        self.assertAlmostEqual(e['removable_ms'], e['gaps']['launch_ms'] + e['gaps']['sync_ms'] + e['gaps']['allocator_ms'])
        self.assertAlmostEqual(f['impact']['gain_pct'], round(100 * e['removable_ms'] / e['span_ms'], 2))
        self.assertAlmostEqual(e['span_ms'], t['gpu_wall_ms'] + t['idle_ms'])
        self.assertEqual(f['impact']['unit'], 'ms')
        self.assertIn('CUDAGRAPH_CAPTURE_SIZES', f['flags'])

    def test_eager_decode_step(self):
        f = one(opt.graphs, report(trace=self.trace('eager', graph=False, eager=0, sync=False)))
        self.assertIn('no CUDA graph replay: all 24 kernels launched individually in a decode step', f['summary'])
        self.assertIn('Enable CUDA graph capture', f['recommendations'][0])
        self.assertIn('24 kernels (100%) run under 10 µs', f['recommendations'][1])
        self.assertEqual(f['status'], 'DETECTED')

    def test_fully_captured_step_is_mitigated(self):
        f = one(opt.graphs, report(trace=self.trace('clean', eager=0, sync=False)))
        self.assertEqual((f['status'], f['roi_score']), ('MITIGATED', 0.0))
        self.assertIn('100% of kernels replayed from CUDA graphs', f['estimated_impact'])

    def test_prefill_trace_without_graphs_is_informational(self):
        t = self.trace('prefill', tokens=8192, graph=False, eager=0, sync=False, kernels=4)
        t['cpu']['cause_ms'] = {}
        f = one(opt.graphs, report(trace=t))
        self.assertEqual((f['status'], f['evidence']['phase']), ('INFO', 'prefill'))

    def test_startup_log_signals(self):
        log = ["INFO 05-17 20:39:03 non-default args: {'enforce_eager': True, 'cudagraph_capture_sizes': [1, 2, 4, 8]}",
               'WARNING 05-17 20:39:20 CUDA graph capture failed for batch 16, falling back to eager']
        info = startup_parser.graph_info(log)
        f = one(opt.graphs, dict(startup=dict(cuda_graphs=info), monitoring=dict(node=node(concurrency=dict(running=dict(max=12.4))))))
        self.assertEqual((f['status'], f['severity'], f['confidence'], f['sources']), ('DETECTED', 'high', 'medium', ['startup']))
        for needle in ('enforce_eager=True', '1 graph capture warning(s)', 'concurrency reached 12 with graphs captured up to batch 8'):
            self.assertIn(needle, f['summary'])
        self.assertEqual(f['evidence']['uncaptured'], dict(peak_concurrency=12.4, max_capture_size=8))
        self.assertTrue(any('cover batch 13' in r for r in f['recommendations']))
        self.assertIsNone(f['impact']['gain_pct'])
        captured = startup_parser.graph_info(['INFO 05-17 20:40:00 Capturing CUDA graphs (decode, FULL): 100%',
                                              'INFO 05-17 20:40:09 Graph capturing finished in 9 secs, took 0.52 GiB'])
        ok = one(opt.graphs, dict(startup=dict(cuda_graphs=captured)))
        self.assertEqual((ok['status'], ok['estimated_impact']), ('MITIGATED', '[MEASURED] graphs captured for decode, FULL'))


class MemoryTests(unittest.TestCase):
    def ram(self, available, low=None, total=121.625, **kw):
        return node(host_ram=dict(mem_total_gib=total, mem_available_gib=available, min_available_gib=low if low is not None else available,
                                  source='prometheus', breakdown=None), **kw)

    CACHE = dict(kv_pool_gib=12.0, kv_bytes_per_token=6262.1, preemptions=0.0,
                 prefix=dict(hit_rate_pct=75.0, enabled=True),
                 kv_config=dict(kv_cache_size_tokens=2057607, kv_cache_max_concurrency=3.92, enable_prefix_caching=True))

    def test_unavailable(self):
        f = one(opt.memory, {})
        self.assertEqual((f['status'], f['id']), ('UNAVAILABLE', 'memory_headroom_kv'))

    def test_idle_ram_becomes_kv_and_concurrency_headroom(self):
        n = self.ram(60.1, 59.5, cache=self.CACHE, kv_cache=dict(max_pct=2.6, mean_pct=1.0),
                     concurrency=dict(running=dict(max=1.0), waiting=dict(max=0.0)))
        f = one(opt.memory, report(n))
        e = f['evidence']
        plan = memory_budget.kv_headroom(121.625, 59.5, 12.0, 6262.1)
        self.assertEqual(e['headroom'], plan)
        self.assertEqual((plan['state'], plan['reserve_gib'], plan['convertible_gib'], plan['proposed_pool_gib'], plan['growth_x']),
                         ('opportunity', 18.244, 41.256, 53.256, 4.44))
        self.assertEqual(plan['extra_tokens'], int((59.5 - .15 * 121.625) * 2**30 / 6262.1))
        self.assertEqual((f['status'], f['severity'], f['confidence'], f['effort']), ('DETECTED', 'medium', 'medium', 'low'))
        self.assertEqual(f['title'], '60 GiB host RAM idle: KV-cache and concurrency headroom')
        self.assertTrue(f['estimated_impact'].startswith('[ESTIMATE] 41.3 GiB idle beyond the reserve: KV pool 12 → 53 GiB (×4.4, +7.1M cacheable tokens)'))
        self.assertFalse(e['kv']['binding'])
        self.assertIsNone(f['impact']['gain_pct'])
        recs = ' '.join(f['recommendations'])
        for needle in ('KV pool peaks at 2.6% so it is not binding', 'raise --max-num-seqs (peak running 1)', 'pre-size the pool',
                       'Prefix cache hit rate is 75%', 'The pool holds 3.9 full-length sequences'):
            self.assertIn(needle, recs)
        self.assertEqual(f['flags'], ['KV_CACHE_MEMORY_BYTES', 'MAX_NUM_SEQS', 'ENABLE_PREFIX_CACHING'])
        self.assertEqual(f['supersedes'], 'long_prefill_ram')

    def test_binding_kv_pool_and_prefix_cache_off(self):
        cache = dict(self.CACHE, preemptions=3.0, kv_config=dict(enable_prefix_caching=False))
        n = self.ram(64.0, cache=cache, kv_cache=dict(max_pct=92.0), concurrency=dict(running=dict(max=16.0), waiting=dict(max=2.0)))
        f = one(opt.memory, report(n))
        self.assertEqual((f['severity'], f['confidence']), ('high', 'high'))
        self.assertTrue(f['evidence']['kv']['binding'])
        self.assertEqual(f['impact']['gain_pct'], 100.0)             # pool growth above 2x is capped
        self.assertIn('KV is the binding constraint (peak usage 92%, 3 preemptions, 2 waiting)', f['recommendations'][0])
        self.assertIn('Prefix caching is off', f['recommendations'][1])

    def test_tight_ram_and_oom(self):
        f = one(opt.memory, report(self.ram(14.4, system=dict(oom_kills=1.0, container_oom_killed=0.0))))
        self.assertEqual((f['status'], f['severity'], f['confidence'], f['title']), ('DETECTED', 'high', 'high', 'Tight host RAM: OOM risk'))
        self.assertIn('1 OOM kill(s) recorded', f['summary'])
        self.assertTrue(f['estimated_impact'].startswith('[MEASURED] MemAvailable minimum 14.4 GiB, 5.6 GiB under the 20 GiB floor; 1 OOM kill(s)'))
        self.assertIn('--kv-cache-memory-bytes', f['recommendations'][0])
        killed = one(opt.memory, report(self.ram(70.0, system=dict(oom_kills=0.0, container_oom_killed=1.0))))
        self.assertEqual(killed['title'], 'Tight host RAM: OOM risk')   # an OOM kill outranks the current headroom

    def test_restart_transient_is_explained(self):
        n = self.ram(60.1, 14.36, window=dict(counter_resets=10), cache=self.CACHE)
        f = one(opt.memory, report(n))
        self.assertEqual(f['title'], 'Tight host RAM: OOM risk')
        self.assertIn('window with 10 server restart(s)', f['recommendations'][0])
        self.assertIn('Current MemAvailable is 60.1 GiB', f['recommendations'][0])
        self.assertIn('(now 12 GiB)', f['recommendations'][1])
        self.assertEqual(f['evidence']['counter_resets'], 10)
        self.assertEqual(f['evidence']['headroom_now']['state'], 'opportunity')

    def test_balanced(self):
        f = one(opt.memory, report(self.ram(30.0)))
        self.assertEqual((f['status'], f['title'], f['impact']['kind']), ('INFO', 'Host RAM headroom is balanced', 'measured'))

    def test_meminfo_budget_without_telemetry(self):
        gib = 2**30
        f = one(opt.memory, dict(memory=dict(total=121.6 * gib, available=64 * gib, kv_virtual=16 * gib, kv_bytes_per_token=5000,
                                             scratch=dict(a_peak_increment_bytes=2 * gib))))
        e = f['evidence']
        self.assertEqual((f['status'], f['sources'], e['source']), ('DETECTED', ['memory'], 'meminfo'))
        self.assertEqual((e['kv']['pool_gib'], e['scratch_peak_gib']), (16.0, 2.0))
        self.assertIn('KV usage is not reported', f['recommendations'][0])
        unknown = one(opt.memory, dict(memory=dict(total=121.6 * gib, available=64 * gib)))
        self.assertIn('up to 46 GiB more KV pool', unknown['estimated_impact'])
        with_weights = one(opt.memory, dict(weights=W, memory=dict(total=121.6 * gib, available=64 * gib, scratch={})))
        self.assertEqual(with_weights['evidence']['kv']['bytes_per_token'], W['kv_bytes_per_token'])
        self.assertAlmostEqual(with_weights['evidence']['weights_gib'], W['runtime_bytes'] / gib, places=5)
        self.assertIsNone(with_weights['evidence']['scratch_peak_gib'])


class RouterTests(unittest.TestCase):
    def moe(self, mean, nominal=10, load=None, **kw):
        out = dict(available=True, source='test', nominal_k=nominal, steps=10, active_k=dict(mean=mean, min=mean - 1, max=mean + 1, p95=mean + .5),
                   pruning_rate_pct=100 * (1 - mean / nominal), distinct_experts_per_step=dict(mean=44.0, max=52.0), **kw)
        if load:
            out['expert_load'] = load
        return node(moe=out)

    def test_missing_router_metrics_degrade_explicitly(self):
        rows = opt.router(opt.Context({}))
        self.assertEqual([(r['id'], r['status']) for r in rows], [('moe_router_pruning', 'UNAVAILABLE'), ('moe_expert_balance', 'UNAVAILABLE')])
        self.assertEqual(rows[0]['summary'], 'MoE router metrics not exposed on this node')
        self.assertIsNone(rows[0]['evidence']['modeled'])
        n = node(moe=dict(available=False, reason='MoE router metrics not exposed on spark-a (no (vllm|tensorfold):moe_* series)'))
        rows = opt.router(opt.Context(report(n, W, trace=dict(rows=[], slot_grids={'process_input_kernel [81920, 1, 1]': 28}))))
        self.assertIn('not exposed on spark-a', rows[0]['summary'])
        self.assertEqual(rows[0]['evidence']['modeled'], dict(prune_fraction=.35, active_k=6.5, nominal_k=10))
        self.assertEqual(rows[0]['evidence']['trace_slot_grids'], {'process_input_kernel [81920, 1, 1]': 28})
        self.assertIn('modeled pruning fraction', rows[0]['recommendations'][-1])
        self.assertIn('moe_active_k', rows[0]['recommendations'][0])
        self.assertTrue(rows[0]['estimated_impact'].startswith('[ESTIMATE] not quantified'))

    def test_router_not_pruning(self):
        f = one(opt.router, report(self.moe(9.9), W), 'moe_router_pruning')
        model = opt.Bandwidth(W)
        slot = model.routed_all / 512
        saved = slot * (9.9 - 6.5)
        self.assertEqual((f['status'], f['severity'], f['title'], f['effort']), ('DETECTED', 'high', 'Adaptive top-k is not pruning', 'low'))
        self.assertAlmostEqual(f['evidence']['bytes_per_active_slot'], slot, delta=1)
        self.assertAlmostEqual(f['impact']['gain_pct'], 100 * saved / (model.bytes(1) - saved), places=1)
        self.assertIn('MOE_ADAPTIVE_TOPK', f['recommendations'][0])
        self.assertEqual(f['sources'], ['telemetry', 'weights'])
        blind = one(opt.router, report(self.moe(9.8)), 'moe_router_pruning')
        self.assertEqual(blind['status'], 'DETECTED')
        self.assertIn('3.3 expert slots per token above the 6.5 target', blind['estimated_impact'])
        self.assertIsNone(blind['impact']['gain_pct'])

    def test_router_prunes_less_than_modeled(self):
        f = one(opt.router, report(self.moe(8.0), W), 'moe_router_pruning')
        self.assertEqual((f['status'], f['severity'], f['title']), ('DETECTED', 'medium', 'Router prunes less than the roofline assumes'))
        self.assertIn('--prune 0.20', f['recommendations'][0])
        self.assertIn('unclaimed versus the modeled pruning', f['estimated_impact'])

    def test_router_active(self):
        f = one(opt.router, report(self.moe(6.5), W), 'moe_router_pruning')
        self.assertEqual((f['status'], f['title'], f['impact']['kind']), ('MITIGATED', 'Adaptive top-k is active', 'measured'))
        self.assertIn('35.0% of expert slots pruned; each further slot is worth', f['estimated_impact'])
        plain = one(opt.router, report(self.moe(6.5)), 'moe_router_pruning')
        self.assertEqual(plain['estimated_impact'], '[MEASURED] 35.0% of expert slots pruned')

    def test_expert_load_skew_and_balance(self):
        skewed = mon.expert_load_stats({f'0/{e}': (500 if e < 4 else 0 if e > 59 else 10) for e in range(64)})
        f = one(opt.router, report(self.moe(6.5, load=skewed), W), 'moe_expert_balance')
        self.assertEqual((f['status'], f['title'], f['effort']), ('DETECTED', 'Expert routing is skewed', 'high'))
        cache = f['evidence']['hot_tile_cache']
        self.assertEqual((cache['experts'], cache['coverage_pct']), (4, skewed['top5pct_share_pct']))
        self.assertEqual(cache['dense_bf16_bytes'], 4 * 4096 * 768 * 2 * 2)
        self.assertIn('for about 50.3 MB in BF16', f['recommendations'][0])
        self.assertIn('hottest expert at ×', f['summary'])
        self.assertIn('Keep the 4 hottest experts as decoded tiles', f['recommendations'][0])
        self.assertIn('4 experts received no tokens', f['recommendations'][-1])
        self.assertEqual(f['flags'], ['MOE_HOT_TILE_CACHE'])
        flat = mon.expert_load_stats({str(e): 100 + e % 3 for e in range(64)})
        even = one(opt.router, report(self.moe(6.5, load=flat)), 'moe_expert_balance')
        self.assertEqual((even['status'], even['title']), ('INFO', 'Expert load is balanced'))
        # Per-expert counters without active_k: pruning is unavailable, balance is still judged.
        rows = opt.router(opt.Context(report(node(moe=dict(available=False, reason='no active_k', expert_load=skewed)))))
        self.assertEqual([r['status'] for r in rows], ['UNAVAILABLE', 'DETECTED'])
        self.assertIsNone(rows[1]['evidence']['hot_tile_cache']['dense_bf16_gib'])


class RankingTests(unittest.TestCase):
    def make(self, status='DETECTED', severity='medium', confidence='medium', effort='medium', kind='estimate', gain=None, key='x'):
        return opt.finding(key, 'd', 'c', 't', status, severity, confidence, 's', {}, dict(kind=kind, text='impact', gain_pct=gain), ['do'], effort=effort)

    def test_roi_score_formula(self):
        self.assertEqual(opt.score(self.make(confidence='high', effort='low', kind='measured', gain=10)), 11.5)
        self.assertEqual(opt.score(self.make(gain=20)), 7.0)
        self.assertEqual(opt.score(self.make(severity='high', confidence='low', effort='high')), 2.0)      # severity default 20
        self.assertEqual(opt.score(self.make(severity='low', confidence='high', effort='low')), 3.0)
        self.assertEqual(opt.score(self.make(gain=500, confidence='high', effort='low')), 100.0)           # capped
        self.assertEqual(opt.score(self.make(gain=-5)), 0.0)
        for status in ('MITIGATED', 'INFO', 'UNAVAILABLE'):
            self.assertEqual(opt.score(self.make(status=status, gain=50)), 0.0)

    def test_rank_orders_by_status_then_roi(self):
        rows = [self.make('UNAVAILABLE', key='u'), self.make('INFO', key='i'), self.make(gain=5, key='small'), self.make(gain=50, key='big'),
                self.make('MITIGATED', key='m'), self.make(gain=5, severity='high', key='tie-high'), self.make(gain=5, key='a-tie')]
        ranked = opt.rank(rows)
        self.assertEqual([f['id'] for f in ranked], ['big', 'tie-high', 'a-tie', 'small', 'i', 'm', 'u'])
        self.assertEqual([f['priority_rank'] for f in ranked], list(range(1, 8)))
        self.assertEqual(ranked[0]['roi_score'], 17.5)

    def test_finding_schema_and_tags(self):
        f = self.make(kind='measured', gain=12.345)
        self.assertEqual(set(REQUIRED) - set(f), set())
        self.assertEqual((f['estimated_impact'], f['impact']['kind'], f['impact']['gain_pct'], f['recommendation']), ('[MEASURED] impact', 'measured', 12.35, 'do'))
        g = opt.finding('y', 'd', 'c', 't', 'INFO', 'low', 'low', 's', None, dict(kind='guess'), [])
        self.assertEqual((g['estimated_impact'], g['impact']['kind'], g['recommendation'], g['supersedes']), ('[ESTIMATE] not quantified', 'estimate', '', None))

    def test_empty_report_is_all_unavailable_and_json_safe(self):
        out = opt.optimize({})
        self.assertEqual(out['schema'], 'spark-profiler/optimizations/v1')
        self.assertEqual(out['hardware'], dict(name='NVIDIA DGX Spark GB10', arch='sm_121a', bandwidth_gbs=273.0, usable_ram_gib=121.6))
        self.assertEqual({f['status'] for f in out['findings']}, {'UNAVAILABLE'})
        self.assertEqual(sorted(f['id'] for f in out['findings']),
                         sorted(['decode_prefill_regime', 'moe_format_crossover', 'weight_bandwidth_attribution', 'mtp_draft_depth',
                                 'mtp_concurrency_attribution', 'cuda_graph_launch_overhead', 'memory_headroom_kv',
                                 'moe_router_pruning', 'moe_expert_balance']))
        s = out['summary']
        self.assertEqual((s['total'], s['unavailable'], s['detected'], s['top']), (9, 9, 0, []))
        self.assertEqual(out['inputs'], dict(weights=False, trace=False, startup=False, memory=False, monitoring=False))
        self.assertNotIn('peer', out)
        json.dumps(out, allow_nan=False)
        for bad in (dict(weights=3, monitoring=[1]), dict(detectors=[1, dict(no_id=1)]), dict(monitoring=dict(node=dict(mtp=3, moe=[1])))):
            json.dumps(opt.optimize(bad), allow_nan=False)

    def test_full_scenario_ranks_every_family(self):
        expert_tokens = {('0', str(e)): (900 if e < 3 else 10) for e in range(64)}
        scenario = support.Scenario(moe=dict(active_k=6.5), expert_tokens=expert_tokens,
                                    prompts={1: [(200, .06)] * 2, 2: [(200, .06)] * 2, 5: [(4000, 1.2)] * 2, 8: [(20000, 9.0)]})
        n = mon.summarize(mon.SnapshotSource(scenario.snapshots()), 'spark-a', 'Spark A (W25 v3)')
        t = trace_analyzer.analyze(support.decode_trace(FOLDER / 'full.json', replays=2), {}, [], support.PARAMS, 1)
        out = opt.optimize(dict(weights=W25, trace=t, monitoring=dict(node=n, ab=None), options=dict(moe_format='W25')))
        by = {f['id']: f for f in out['findings']}
        self.assertEqual({k: v['status'] for k, v in by.items()},
                         dict(decode_prefill_regime='DETECTED', moe_format_crossover='INFO', weight_bandwidth_attribution='INFO',
                              mtp_draft_depth='DETECTED', mtp_concurrency_attribution='DETECTED', cuda_graph_launch_overhead='DETECTED',
                              memory_headroom_kv='DETECTED', moe_router_pruning='MITIGATED', moe_expert_balance='DETECTED'))
        self.assertEqual(out['node'], 'Spark A (W25 v3)')
        self.assertEqual(out['inputs'], dict(weights=True, trace=True, startup=False, memory=False, monitoring=True))
        ranks = [f['priority_rank'] for f in out['findings']]
        self.assertEqual(ranks, list(range(1, len(ranks) + 1)))
        detected = [f for f in out['findings'] if f['status'] == 'DETECTED']
        self.assertEqual([f['roi_score'] for f in detected], sorted((f['roi_score'] for f in detected), reverse=True))
        self.assertTrue(all(f['roi_score'] > 0 for f in detected))
        self.assertEqual(out['summary']['top'], [f['id'] for f in detected[:3]])
        self.assertEqual(out['summary']['measured'] + out['summary']['estimated'], out['summary']['detected'])
        for f in out['findings']:
            self.assertEqual(set(REQUIRED) - set(f), set(), f['id'])
            self.assertIn(f['confidence'], ('high', 'medium', 'low'))
            self.assertIn(f['severity'], ('high', 'medium', 'low'))
            self.assertRegex(f['estimated_impact'], r'^\[(ESTIMATE|MEASURED)\] \S')
            self.assertEqual(f['estimated_impact'].startswith('[MEASURED]'), f['impact']['kind'] == 'measured')
            self.assertTrue(f['recommendations'] and all(isinstance(r, str) and r for r in f['recommendations']), f['id'])
            self.assertIsInstance(f['evidence'], dict)
        self.assertEqual(by['mtp_concurrency_attribution']['evidence']['decomposition'][-1]['cause'], 'step_time')
        self.assertEqual(by['decode_prefill_regime']['evidence']['decode']['source'], 'speculative c1 (inter_token_latency)')
        json.dumps(out, allow_nan=False)
        lines = opt.table(out)
        self.assertIn('Ranked optimizations · Spark A (W25 v3) · 6 detected', lines[0])
        self.assertEqual(len([line for line in lines if line.lstrip().startswith('→')]), 6)
        self.assertEqual(len(opt.table(out, limit=2, recommendations=3)), 2 + 2 * 2 + sum(min(3, len(f['recommendations'])) for f in out['findings'][:2]))

    def test_failing_detector_is_isolated(self):
        def boom(ctx):
            raise KeyError('broken input')
        patched = ((boom, 'decode_prefill_regime', 'regime_crossover'),) + opt.DETECTORS[1:]
        with mock.patch.object(opt, 'DETECTORS', patched):
            out = opt.optimize(dict(weights=W))
        by = {f['id']: f for f in out['findings']}
        self.assertEqual(by['decode_prefill_regime']['status'], 'UNAVAILABLE')
        self.assertIn("KeyError: 'broken input'", by['decode_prefill_regime']['summary'])
        self.assertEqual(by['decode_prefill_regime']['category'], 'Internal')
        self.assertEqual(by['weight_bandwidth_attribution']['status'], 'DETECTED')
        self.assertEqual(len(out['findings']), 9)

    LEGACY = [dict(id='weight_bw_waste', status='DETECTED', severity='high', category='Weights', title='Weight bandwidth', summary='s',
                   estimated_impact='2.000× production ceiling vs stock', recommendation='r', flags=['ONLINE_INT4'],
                   evidence=dict(ceiling_tok_s=40.0, production_ceiling_tok_s=80.0)),
              dict(id='lm_head_mtp_bw', status='DETECTED', severity='high', evidence=dict(decode_saved_bytes_per_token=1e8)),
              dict(id='moe_routing_sparse_w2', status='DETECTED', severity='high', evidence=dict(pruning_saved_bytes_per_token=2e8)),
              dict(id='gdp_microkernels_copies', status='DETECTED', severity='medium',
                   evidence=dict(bucket_ms={'GDP / conv + pack': 60.0, 'GDP / norm + gate': 40.0, 'GDP / other': 500.0})),
              dict(id='sm121_tiling_act_math', status='DETECTED', severity='medium', evidence=dict(clamped_relu2_ms=50.0)),
              dict(id='pdl_overlap_guard', status='DETECTED', severity='high', evidence=dict(overlap_ms=5.0)),
              dict(id='unified_mem_cold_load', status='DETECTED', severity='medium', evidence=[1, 2]),
              dict(id='custom_plugin_row', status='INFO', severity='low')]

    def test_legacy_rows_are_lifted_with_gains(self):
        weights = dict(active_bytes={'x': 1e9})
        out = opt.optimize(dict(detectors=self.LEGACY, weights=weights, trace=dict(rows=[], summed_kernel_ms=1000.0)))
        by = {f['id']: f for f in out['findings']}
        gain = lambda key: (by[key]['impact']['gain_pct'], by[key]['impact']['kind'], by[key]['confidence'], by[key]['effort'])
        self.assertEqual(gain('weight_bw_waste'), (100.0, 'estimate', 'high', 'medium'))
        self.assertEqual(gain('lm_head_mtp_bw')[0], 10.0)
        self.assertEqual(gain('moe_routing_sparse_w2')[0], 20.0)
        self.assertEqual(gain('gdp_microkernels_copies'), (10.0, 'measured', 'medium', 'high'))
        self.assertEqual(gain('sm121_tiling_act_math')[0], 5.0)
        self.assertEqual(gain('pdl_overlap_guard')[0], 3.0)
        self.assertEqual(by['pdl_overlap_guard']['impact']['gain_basis'], 'measurement guard, not a speedup')
        self.assertEqual(gain('unified_mem_cold_load'), (None, 'measured', 'high', 'medium'))
        self.assertEqual(by['unified_mem_cold_load']['evidence'], [1, 2])
        self.assertEqual(gain('custom_plugin_row'), (None, 'estimate', 'medium', 'medium'))
        w = by['weight_bw_waste']
        self.assertEqual((w['detector'], w['estimated_impact'], w['recommendations'], w['flags'], w['sources']),
                         ('legacy', '[ESTIMATE] 2.000× production ceiling vs stock', ['r'], ['ONLINE_INT4'], ['legacy detectors']))
        self.assertEqual(w['roi_score'], 50.0)
        self.assertEqual(by['custom_plugin_row']['estimated_impact'], '[ESTIMATE] see evidence')
        bare = opt.from_legacy(dict(id='lm_head_mtp_bw', status='DETECTED', severity='high', evidence=dict(decode_saved_bytes_per_token=1e8)))
        self.assertIsNone(bare['impact']['gain_pct'])                    # no ledger: falls back to the severity default
        self.assertEqual(bare['impact']['gain_basis'], 'severity default')

    def test_legacy_rows_superseded_only_when_they_say_less(self):
        acceptance = mon.local_summary([dict(running=r, accepted=a, drafted=100) for r, a in [(1, 80), (4, 50), (8, 78)] * 3])
        legacy = lambda mtp, ram: [dict(id='mtp_concurrency_variance', status=mtp, severity='medium'),
                                   dict(id='long_prefill_ram', status=ram, severity='medium')]
        ids = lambda out: {f['id'] for f in out['findings']}
        # New MTP finding DETECTED: the legacy row goes even when it was DETECTED.
        out = opt.optimize(dict(monitoring=dict(node=acceptance), detectors=legacy('DETECTED', 'INFO')))
        self.assertNotIn('mtp_concurrency_variance', ids(out))
        self.assertIn('long_prefill_ram', ids(out))                    # memory detector unavailable: legacy row stays
        self.assertEqual(out['summary']['superseded_legacy'], ['mtp_concurrency_variance'])
        # New MTP finding only INFO: a DETECTED legacy row is kept, an INFO one is dropped.
        single = node(speculative=mon.speculative_summary(timed([(1, 20, 2.0)] * 4)))
        self.assertIn('mtp_concurrency_variance', ids(opt.optimize(dict(monitoring=dict(node=single), detectors=legacy('DETECTED', 'INFO')))))
        self.assertNotIn('mtp_concurrency_variance', ids(opt.optimize(dict(monitoring=dict(node=single), detectors=legacy('INFO', 'INFO')))))
        # Memory headroom never hides a DETECTED long-prefill row (it may be the TTFT signal).
        roomy = node(host_ram=dict(mem_total_gib=121.6, mem_available_gib=60.0, min_available_gib=60.0))
        self.assertIn('long_prefill_ram', ids(opt.optimize(dict(monitoring=dict(node=roomy), detectors=legacy('INFO', 'DETECTED')))))
        self.assertNotIn('long_prefill_ram', ids(opt.optimize(dict(monitoring=dict(node=roomy), detectors=legacy('INFO', 'INFO')))))

    def test_annotate_and_measured_only(self):
        rows = [dict(r) for r in self.LEGACY]
        out = opt.optimize(dict(detectors=rows, weights=W, monitoring=dict(node=node(
            host_ram=dict(mem_total_gib=121.6, mem_available_gib=14.0, min_available_gib=14.0)))))
        opt.annotate(rows, out)
        by = {f['id']: f for f in out['findings']}
        for d in rows:
            f = by[d['id']]
            self.assertEqual((d['priority_rank'], d['roi_score'], d['confidence'], d['impact_basis'], d['detector']),
                             (f['priority_rank'], f['roi_score'], f['confidence'], f['impact']['kind'], 'legacy'))
        self.assertEqual(opt.annotate([dict(id='unknown')], out), [dict(id='unknown')])
        estimates = [f['id'] for f in out['findings'] if f['impact']['kind'] != 'measured']
        view = opt.measured_only(out)
        self.assertTrue(view['measured_only'])
        self.assertEqual(sorted(view['dropped_estimates']), sorted(estimates))
        self.assertTrue(all(f['impact']['kind'] == 'measured' for f in view['findings']))
        self.assertEqual([f['priority_rank'] for f in view['findings']], list(range(1, len(view['findings']) + 1)))
        self.assertEqual(view['findings'][0]['id'], 'memory_headroom_kv')
        s = view['summary']
        self.assertEqual((s['estimated'], s['total'], s['measured']), (0, len(view['findings']), s['detected']))

    def test_peer_node_is_ranked_separately(self):
        a = node(label='Spark A (W25 v3)', host_ram=dict(mem_total_gib=121.6, mem_available_gib=60.0, min_available_gib=60.0))
        b = node(node='spark-b', label='Spark B (Baseline MXFP4)', host_ram=dict(mem_total_gib=121.6, mem_available_gib=15.0, min_available_gib=15.0))
        out = opt.optimize(dict(monitoring=dict(node=a, ab=dict(a=a, b=b))))
        self.assertEqual((out['node'], out['peer']['node']), ('Spark A (W25 v3)', 'Spark B (Baseline MXFP4)'))
        top = lambda side: (side['findings'][0]['id'], side['findings'][0]['title'])
        self.assertEqual(top(out)[1], '60 GiB host RAM idle: KV-cache and concurrency headroom')
        self.assertEqual(top(out['peer'])[1], 'Tight host RAM: OOM risk')
        self.assertIn('Spark B (Baseline MXFP4)', opt.table(out['peer'])[0])
        json.dumps(out, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
