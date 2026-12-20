"""Trace, kernel classification and startup-log edge cases: empty, malformed and partial inputs."""
import json
import sqlite3
import unittest
from decimal import Decimal
from pathlib import Path

import support
from support import event
from spark_profiler import startup_parser, trace_analyzer as ta

PARAMS = support.PARAMS


def setUpModule():
    global FOLDER
    folder = support.scratch()
    unittest.addModuleCleanup(folder.cleanup)
    FOLDER = Path(folder.name)


def write(name, data):
    path = FOLDER / name
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return path


def run(name, events, profile=None, kernels=(), tokens=None):
    return ta.analyze(write(name, events), profile or {}, list(kernels), PARAMS, tokens)


class ReadEventsTests(unittest.TestCase):
    def test_bare_list_and_wrapped_traces(self):
        events = [event('k(int)', 'kernel', 10, 5)]
        self.assertEqual(run('bare.json', events)['kernel_events'], 1)
        self.assertEqual(run('wrapped.json', dict(traceEvents=events, displayTimeUnit='ns'))['kernel_events'], 1)

    def test_missing_or_wrong_trace_events(self):
        for name, data in (('none.json', dict(other=1)), ('string.json', dict(traceEvents='nope')), ('scalar.json', 5)):
            with self.assertRaisesRegex(ValueError, f'{name}: no traceEvents array'):
                run(name, data)
        with self.assertRaises(json.JSONDecodeError):
            ta.analyze(write('broken.json', '{"traceEvents": [1,'), {}, [], PARAMS)
        with self.assertRaises(FileNotFoundError):
            ta.analyze(FOLDER / 'missing.json', {}, [], PARAMS)

    def test_empty_and_kernel_free_traces(self):
        for name, data in (('empty.json', []), ('empty-dict.json', dict(traceEvents=[])),
                           ('cpu-only.json', [event('aten::add', 'cpu_op', 0, 10), event('cudaLaunchKernel', 'cuda_runtime', 0, 5, 1)])):
            with self.assertRaisesRegex(ValueError, 'No kernel events in trace'):
                run(name, data)

    def test_malformed_events_are_skipped(self):
        good = event('good_kernel(int)', 'kernel', 100, 10, 7)
        junk = ['text', None, 5, [1, 2], {}, dict(ph='B', name='begin', cat='kernel', ts=1, dur=3),
                dict(ph='X', cat='kernel', ts=1, dur=3), dict(ph='X', name='no ts', cat='kernel', dur=3),
                dict(ph='X', name='zero', cat='kernel', ts=1, dur=0), dict(ph='X', name='negative', cat='kernel', ts=1, dur=-4),
                dict(ph='X', name='null dur', cat='kernel', ts=1, dur=None), dict(ph='X', name='', cat='kernel', ts=1, dur=2),
                dict(ph='X', name='no args kernel', cat='kernel', ts=200, dur=4), dict(ph='X', name='unknown category', cat='misc', ts=1, dur=2),
                dict(ph='X', name='null args', cat='kernel', ts=300, dur=4, args=None)]
        r = run('junk.json', junk + [good])
        self.assertEqual(r['kernel_events'], 3)
        self.assertEqual({row['name'] for row in r['rows']}, {'good_kernel(int)', 'no args kernel', 'null args'})
        self.assertEqual(r['launch']['unlinked_kernels'], 3)          # no launch API rows to link against
        self.assertIsNone(r['launch']['graph_coverage_pct'])

    def test_sqlite_export_with_runtime_and_grid(self):
        path = FOLDER / 'trace.sqlite'
        db = sqlite3.connect(path)
        db.executescript("""
            CREATE TABLE StringIds(id,value);
            INSERT INTO StringIds VALUES(1,'process_input_kernel(int)'),(2,'cudaGraphLaunch_v10000'),(3,'tail_kernel(float)'),(4,'cudaLaunchKernel_v7000');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,demangledName,streamId,correlationId,gridX,gridY,gridZ);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(2000,5000,1,7,10,80,1,1),(6000,9000,1,7,10,80,1,1),(40000,41000,3,7,11,1,1,1);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,end,nameId,globalTid,correlationId);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(1000,1500,2,99,10),(30000,39000,4,99,11);
            CREATE TABLE UNRELATED(x);
        """)
        db.close()
        rows = list(ta.read_events(path))
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0]['args'], dict(correlation=10, grid=[80, 1, 1]))
        self.assertEqual(rows[0]['dur'], Decimal(3))
        r = ta.analyze(path, {}, [], PARAMS, 1)
        self.assertEqual((r['launch']['graph_launches'], r['launch']['graph_kernels'], r['launch']['eager_kernels']), (1, 2, 1))
        self.assertEqual(r['slot_grids'], {'process_input_kernel [80, 1, 1]': 2})
        self.assertEqual(r['cpu']['cause_ms'], {'launch_overhead': .031})
        bare = FOLDER / 'bare.db'
        db = sqlite3.connect(bare)
        db.execute('CREATE TABLE StringIds(id,value)')
        db.close()
        self.assertEqual(list(ta.read_events(bare)), [])
        with self.assertRaisesRegex(ValueError, 'No kernel events'):
            ta.analyze(bare, {}, [], PARAMS)


class AnalyzeEdgeTests(unittest.TestCase):
    def test_single_kernel(self):
        r = run('single.json', [event('only(int)', 'kernel', 0, 10, 1)])
        self.assertEqual((r['gpu_wall_ms'], r['idle_ms'], r['busy_pct'], r['total_overlap_ms']), (.01, 0, 100, 0))
        self.assertEqual(r['cpu']['gap_count'], 0)
        self.assertEqual(r['cpu']['percentiles_us'], dict(p50=None, p95=None, max=None))
        self.assertEqual((r['token_count'], r['kernels_delta_ns'], r['reconciliation_ns']), (None, None, None))
        self.assertEqual(r['rows'][0]['bottleneck'], 'latency/gap-bound')
        self.assertIsNone(r['rows'][0]['estimated_bytes'])

    def test_token_count_sources_and_reconciliation(self):
        events = [event('void x<Shape<(unsigned int)0, (unsigned int)10, (unsigned int)20>>', 'kernel', 0, 1000, 1)]
        r = run('tokens.json', events, dict(scope='decode step, 64 execute', total_ns=900_000))
        self.assertEqual((r['token_count'], r['reconciliation_ns']), (64, 100_000))
        self.assertEqual(r['rows'][0]['estimated_bytes'], 2 * 64 * 30)
        self.assertEqual(run('tokens.json', events, dict(scope='64 execute'), tokens=8)['token_count'], 8)
        self.assertIsNone(run('tokens.json', events, dict(scope='no count'))['rows'][0]['estimated_bytes'])

    def test_kernel_hints_sections_and_scopes(self):
        kernels = [event('mystery_a(int)', 'kernel', 0, 10, 1), event('mystery_b(int)', 'kernel', 20, 10, 2)]
        hinted = run('hints.json', kernels, kernels=[('GDP', 'mystery_a(int)', 10_000), ('MoE', 'mystery_b(int)', 9_000),
                                                     ('Dense', 'mystery_b(int)', 500)])
        self.assertEqual(dict(hinted['section_ns']), {'GDP': 10_000, 'Other': 10_000})     # an ambiguous hint is not used
        self.assertEqual(hinted['kernels_delta_ns'], 20_000 - 19_500)
        self.assertEqual({b['name'] for b in hinted['buckets']}, {'GDP / other', 'Other'})
        sections = kernels + [dict(ph='X', name='section:Attention', cat='gpu_user_annotation', ts=0, dur=15, pid=1, tid=1),
                              dict(ph='X', name='Dense', cat='gpu_user_annotation', ts=18, dur=15, pid=1, tid=1)]
        self.assertEqual({b['name'] for b in run('sections.json', sections)['buckets']}, {'Attention', 'Dense'})
        scoped = [event('cudaLaunchKernel', 'cuda_runtime', 100, 5, 1), event('cudaLaunchKernel', 'cuda_runtime', 200, 5, 2),
                  event('cudaLaunchKernel', 'cuda_runtime', 300, 5, 3), event('cudaLaunchKernel', 'cuda_runtime', 400, 5, 4),
                  dict(ph='X', name='section:MoE', cat='user_annotation', ts=90, dur=50, pid=1, tid=1),
                  event('moe_topk(int)', 'kernel', 110, 10, 1), event('moe_topk(int)', 'kernel', 210, 10, 2),
                  event('sparse_mqa_kernel(int)', 'kernel', 310, 10, 3), event('attn_helper(int)', 'kernel', 410, 10, 4)]
        r = run('scopes.json', scoped)
        self.assertEqual({b['name']: round(b['summed_ms'] * 1000) for b in r['buckets']},
                         {'MoE / routing + reduction': 10, 'Other': 20, 'Attention outside module': 10})
        self.assertEqual(r['launch']['eager_kernels'], 4)

    def test_graph_replay_wins_over_nested_driver_launch(self):
        events = [event('cudaGraphLaunch', 'cuda_runtime', 0, 30, 5), event('cuLaunchKernel', 'cuda_driver', 5, 4, 5),
                  event('captured(int)', 'kernel', 40, 10, 5), event('cuLaunchKernel', 'cuda_driver', 60, 4, 6),
                  event('cudaGraphLaunch', 'cuda_runtime', 62, 3, 6), event('late(int)', 'kernel', 70, 10, 6)]
        launch = run('nested.json', events)['launch']
        self.assertEqual((launch['graph_kernels'], launch['eager_kernels'], launch['graph_coverage_pct']), (2, 0, 100))
        self.assertEqual(launch['kernels_per_graph_launch'], 1)

    def test_sweep_edge_cases(self):
        with self.assertRaisesRegex(ValueError, 'No kernels'):
            ta.sweep([])
        with self.assertRaisesRegex(ValueError, 'Negative interval'):
            ta.sweep([(5, 1, 'a')])
        zero = ta.sweep([(3, 3, 'a')])
        self.assertEqual((zero['summed_kernel_ms'], zero['overlap_ratio'], zero['gaps']), (0, 0, []))
        touching = ta.sweep([(0, 5, 'a'), (5, 9, 'b')])
        self.assertEqual((touching['gaps'], touching['total_overlap_ms']), ([], 0))

    def test_cpu_gap_attribution(self):
        events = [(0, 9000, 'cudaMalloc', 1, 'cuda_runtime'), (20000, 29000, 'cudaLaunchKernel', 1, 'cuda_runtime'),
                  (40000, 52000, 'aten::add', 2, 'cpu_op'), (90000, 99000, 'cudaMemcpyDtoH', 1, 'cuda_runtime')]
        r = ta.cpu_report(events, [(0, 10000), (20000, 30000), (40000, 50000), (60000, 70000), (80000, 82000), (90000, 100000)])
        self.assertEqual(r['cause_ms'], dict(allocator=.01, launch_overhead=.01, host_dispatch=.01, unattributed=.01, sync_stall=.01))
        self.assertEqual(r['gap_count'], 5)                          # the 2 µs gap is below the 5 µs threshold
        self.assertEqual(r['percentiles_us'], dict(p50=10.0, p95=10.0, max=10.0))
        self.assertEqual({w['cause']: w['op'] for w in r['worst']},
                         dict(allocator='cudaMalloc', launch_overhead='cudaLaunchKernel', host_dispatch='aten::add',
                              unattributed='', sync_stall='cudaMemcpyDtoH'))
        empty = ta.cpu_report([], [])
        self.assertEqual((empty['gap_count'], empty['cause_ms'], empty['ops']), (0, {}, []))

    def test_launch_report_counts(self):
        gpu = [(100, 105, 'a(int)', 1, 1), (200, 30200, 'b(int)', 1, 2), (300, 400, 'c(int)', 1, None), (500, 600, 'd(int)', 1, 9)]
        api = [(0, 50, 'cudaGraphLaunch'), (150, 190, 'cudaLaunchKernel'), (10, 20, 'cudaMalloc'), (30, 45, 'cudaStreamSynchronize'),
               (60, 70, 'cudaEventSynchronize'), (80, 90, 'cudaGetDevice')]
        r = ta.launch_report(gpu, api, {1: 'cudaGraphLaunch', 2: 'cudaLaunchKernel'})
        self.assertEqual((r['graph_launches'], r['kernel_launches'], r['sync_calls'], r['alloc_calls']), (1, 1, 2, 1))
        self.assertEqual((r['graph_kernels'], r['eager_kernels'], r['unlinked_kernels'], r['graph_coverage_pct']), (1, 1, 2, 50))
        self.assertEqual((r['mean_launch_us'], r['launch_api_ms'], r['sync_ms'], r['alloc_ms']), (.04, 4e-5, 2.5e-5, 1e-5))
        self.assertEqual(r['small_kernels'], dict(threshold_us=10, count=3, pct=75, summed_ms=.000205))
        self.assertEqual(r['top_eager'], [dict(name='b', count=1)])
        self.assertEqual(r['eager_inside_graph_span'], 0)
        none = ta.launch_report([], [], {})
        self.assertEqual((none['kernel_events'], none['graph_coverage_pct'], none['kernel_us'], none['mean_launch_us']), (0, None, None, None))
        self.assertIsNone(none['small_kernels']['pct'])


class ClassificationTests(unittest.TestCase):
    GEMM = 'void humming<MmaOpClass, Shape<(unsigned int)0, (unsigned int)4096, (unsigned int)768>>'

    def test_bucket_table(self):
        cases = [
            ('void wht64_decode_expert(float*)', 'MoE', 'MoE / dequant'), ('fwht_kernel', 'Other', 'MoE / dequant'),
            ('ldlq_unpack', 'GDP', 'GDP / dequant'), ('hadamard_moe_tile', 'Attention', 'MoE / dequant'),
            ('w25_codebook_gather', 'Other', 'MoE / dequant'), ('dequant_lm', 'Dense', 'Dense / dequant'),
            ('nowhtx', 'Other', 'Other'), ('sw25x', 'Other', 'Other'),
            (self.GEMM, 'Other', 'MoE / expert GEMM'), ('wide_read_kernel', 'Other', 'Wide read + RMSNorm'),
            ('lm_head_gemm', 'Other', 'LM head / Q2 / MTP'), ('x Shape<0u, 262144u, 3072u>', 'Other', 'LM head / Q2 / MTP'),
            ('mtp_shortlist', 'MoE', 'LM head / Q2 / MTP'), ('process_input_kernel', 'Other', 'MoE / input prep'),
            ('_clamped_relu2', 'Other', 'MoE / activation'), ('moe_gemm_cutlass', 'Other', 'MoE / other GEMM'),
            ('expert_gemm', 'MoE', 'MoE / expert GEMM'), ('moe_rms_norm', 'Other', 'MoE / other'),
            ('topk_select', 'MoE', 'MoE / routing + reduction'), ('conv_pack_kernel', 'Other', 'GDP / conv + pack'),
            ('gate_kernel', 'GDP', 'GDP / norm + gate'), ('nvjet_gemm', 'GDP', 'GDP / projection'),
            ('chunk_gated_delta', 'Other', 'GDP / FLA'), ('misc', 'GDP', 'GDP / other'),
            ('sparse_mqa_kernel', 'Other', 'Attention'), ('indexer_scan', 'Other', 'Attention'), ('anything', 'Attention', 'Attention'),
            ('anything', 'Dense', 'Dense'), ('anything', 'Other', 'Other')]
        for name, group, expected in cases:
            self.assertEqual(ta.bucket(name, group), expected, (name, group))

    def test_dequant_kernels_get_their_own_bucket(self):
        events = [event(self.GEMM, 'kernel', 0, 400, 1), event('void wht64_decode_expert(float*)', 'kernel', 500, 100, 2),
                  event('ldlq_unpack_tile(int)', 'kernel', 700, 100, 3)]
        r = run('dequant.json', events, tokens=8192)
        buckets = {b['name']: b['summed_ms'] for b in r['buckets']}
        self.assertEqual(buckets, {'MoE / expert GEMM': .4, 'MoE / dequant': .2})
        self.assertEqual(r['bucket_counts'], {'MoE / expert GEMM': 1, 'MoE / dequant': 2})

    def test_estimate_bytes(self):
        m, routed = 100, 1000
        q, v = 16 * 128, 32 * 128
        cases = [
            ('MoE / expert GEMM', 'x Shape<0u, 4096u, 768u>', 2 * routed * (4096 + 768)),
            ('LM head / Q2 / MTP', 'x Shape<0u, 262144u, 3072u>', 262144 * 3072 // 2),
            ('Other', 'x Shape<0u, 10u, 20u>', 2 * m * 30),
            ('MoE / activation', 'relu_bf16', 4 * routed * 4096), ('MoE / activation', 'relu_f32', 4 * m * 4096),
            ('MoE / input prep', 'process_input_kernel', 2 * (m + routed) * 768), ('Other', 'mul_sum_kernel', 2 * (m + routed) * 768),
            ('Attention', 'sparse_mqa_fwd', 4 * m * 32 * 128), ('Wide read + RMSNorm', 'wide_read_x', 2 * m * 3072 * 5),
            ('Other', 'rms_norm_x', 4 * m * 3072), ('Other', 'layer_norm_x', 4 * m * 3072),
            ('GDP / conv + pack', 'conv_pack_k', 4 * m * (q + q + v)), ('GDP / FLA', 'recompute_w_u', 4 * m * (q + v)),
            ('GDP / FLA', 'chunk_fwd_kernel_o', 2 * m * (q + 2 * v)), ('GDP / FLA', 'chunk_gated_delta', 2 * m * (2 * q + v)),
            ('GDP / other', 'scaled_dot_kkt', 2 * m * q), ('GDP / other', 'misc', 0), ('Other', 'misc', 0)]
        for label, name, expected in cases:
            self.assertEqual(ta.estimate_bytes(label, name, m, PARAMS), expected, (label, name))

    def test_bottleneck_tags(self):
        rows = [dict(name='mem', summed_ms=1.0, incremental_wall_ms=1.0, overlap_ms=0.0),
                dict(name='hidden', summed_ms=1.0, incremental_wall_ms=.2, overlap_ms=.8),
                dict(name='tiny', summed_ms=.05, incremental_wall_ms=.05, overlap_ms=0.0),
                dict(name='compute', summed_ms=1.0, incremental_wall_ms=1.0, overlap_ms=0.0),
                dict(name='unknown', summed_ms=1.0, incremental_wall_ms=1.0, overlap_ms=0.0),
                dict(name='zero wall', summed_ms=1.0, incremental_wall_ms=0.0, overlap_ms=.4)]
        ta.bandwidth(rows, dict(mem=200e6, hidden=1e6, compute=10e6, **{'zero wall': 5e6}))
        self.assertEqual([r['bottleneck'] for r in rows],
                         ['memory-bound', 'overlap-hidden', 'latency/gap-bound', 'compute-bound', 'unknown', 'compute-bound'])
        self.assertAlmostEqual(rows[0]['wall_peak_pct'], 100 * 200 / 273)
        self.assertEqual((rows[4]['effective_gbs_wall'], rows[5]['effective_gbs_wall'], rows[5]['effective_gbs_summed']), (None, None, 5.0))


class StartupGraphTests(unittest.TestCase):
    LOG = ["INFO 05-17 20:39:03 [api_server.py:1] non-default args: {'enforce_eager': False, 'max_cudagraph_capture_size': 16}",
           'INFO 05-17 20:39:30 [core.py:9] Loading model from scratch...',
           'INFO 05-17 20:40:00 [gpu_model_runner.py:1] Capturing CUDA graphs (mixed prefill-decode, PIECEWISE): 100%|##########| 5/5',
           'INFO 05-17 20:40:05 [gpu_model_runner.py:1] Capturing CUDA graphs (decode, FULL): 100%|##########| 5/5',
           'INFO 05-17 20:40:09 [gpu_model_runner.py:2] Graph capturing finished in 9 secs, took 0.52 GiB',
           'INFO 05-17 20:40:12 [gpu_model_runner.py:2] Graph capturing finished in 3 secs',
           'INFO 05-17 20:40:12 [config.py:3] cudagraph_capture_sizes=[16, 1, 2, 4, 8]',
           'WARNING 05-17 20:40:13 [runner.py:4] CUDA graphs disabled for batch 32, skipping capture',
           'INFO 05-17 20:40:20 [launcher.py:5] Application startup complete.',
           'WARNING 05-17 20:41:00 [runner.py:4] Falling back to eager for an uncaptured shape']

    def test_graph_capture_facts(self):
        info = startup_parser.graph_info(self.LOG)
        self.assertEqual(info, dict(captured=True, modes=['mixed prefill-decode, PIECEWISE', 'decode, FULL'], capture_sizes=[1, 2, 4, 8, 16],
                                    max_capture_size=16, capture_s=12.0, memory_gib=.52, enforce_eager=False,
                                    warnings=[self.LOG[7], self.LOG[9]], mentioned=True))

    def test_silent_and_partial_logs(self):
        silent = startup_parser.graph_info(['INFO 05-17 20:39:03 nothing about graphs', ''])
        self.assertEqual(silent, dict(captured=False, modes=[], capture_sizes=[], max_capture_size=None, capture_s=None, memory_gib=None,
                                      enforce_eager=None, warnings=[], mentioned=False))
        self.assertEqual(startup_parser.graph_info([]), silent)
        sizes = startup_parser.graph_info(['"cudagraph_capture_sizes": (2, 4)', "enforce_eager=true"])
        self.assertEqual((sizes['capture_sizes'], sizes['max_capture_size'], sizes['enforce_eager'], sizes['captured'], sizes['mentioned']),
                         ([2, 4], 4, True, False, True))
        noisy = startup_parser.graph_info([f'WARNING cudagraph capture failed for shape {i} ' + 'x' * 400 for i in range(25)])
        self.assertEqual(len(noisy['warnings']), 10)
        self.assertTrue(all(len(w) == 200 for w in noisy['warnings']))
        self.assertTrue(noisy['mentioned'])

    def test_parse_carries_graph_info_past_startup_complete(self):
        parsed = startup_parser.parse(write('server.log', '\n'.join(self.LOG)))
        self.assertEqual([p['name'] for p in parsed['phases']], ['Frontend and config', 'Load weights', 'Warmup'])
        self.assertEqual(parsed['total_s'], 70)                       # phases stop at the last stamp before startup complete
        self.assertEqual(len(parsed['cuda_graphs']['warnings']), 2)   # the graph scan covers the whole file
        self.assertTrue(parsed['cuda_graphs']['captured'])
        sample = startup_parser.parse(support.SAMPLE / 'startup.txt')
        self.assertFalse(sample['cuda_graphs']['mentioned'])

    def test_parse_requires_timestamps(self):
        for name, text in (('empty.log', ''), ('plain.log', 'Capturing CUDA graphs (decode, FULL)\nno stamps here')):
            with self.assertRaisesRegex(ValueError, 'Missing startup timestamps'):
                startup_parser.parse(write(name, text))
        with self.assertRaises(FileNotFoundError):
            startup_parser.parse(FOLDER / 'absent.log')


if __name__ == '__main__':
    unittest.main()
