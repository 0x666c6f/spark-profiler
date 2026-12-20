"""CLI subcommands end to end: arguments, exit codes, stdout tables, report.json / sqlite / HTML outputs.

Every test runs in-process against sparse fixtures. The module blocks real HTTP: only the mocked Prometheus
opener from ``support`` answers, so no test can reach a live node.
"""
import json
import os
import re
import runpy
import sqlite3
import subprocess
import sys
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

import support
from spark_profiler import cli, monitoring as mon, optimizer

URL = 'http://127.0.0.1:9090'
MEMINFO = ('MemTotal:       127534080 kB\nMemFree:        20971520 kB\nMemAvailable:   62914560 kB\n'
           'Cached:         31457280 kB\nSwapTotal:             0 kB\nSwapFree:              0 kB\n')
RANKED_ROW = re.compile(r'^ *(\d+) +(\d+\.\d\d) (DETECTED|INFO|MITIGATED|UNAVAILABLE) ', re.M)
REQUIRED = ('id', 'detector', 'category', 'title', 'status', 'severity', 'confidence', 'effort', 'priority_rank', 'roi_score',
            'summary', 'evidence', 'impact', 'estimated_impact', 'recommendations', 'flags', 'sources')


def setUpModule():
    global WORK, MODEL, TRUNK, TRACE, PROFILE, MEM
    folder = support.scratch()
    unittest.addModuleCleanup(folder.cleanup)
    WORK = Path(folder.name)
    (WORK / 'model').mkdir()
    MODEL = support.make_model(WORK / 'model')
    # Same checkpoint plus BF16 attention projections in every DSA block: the non-MoE trunk a W25 deployment leaves behind.
    (WORK / 'trunk').mkdir()
    dim = support.DIM
    TRUNK = support.make_model(WORK / 'trunk', {f'layers.{i}.attention.{name}.weight': ((dim, dim), 'BF16', 2 * dim * dim)
                                               for i, kind in enumerate(support.PATTERN) if kind == '*' for name in ('wq', 'wo')})
    TRACE = support.sample_trace(WORK / 'trace.json')
    PROFILE = support.SAMPLE / 'prefill_profile.json'
    MEM = WORK / 'meminfo'
    MEM.write_text(MEMINFO)

    def refuse(self, request, data=None, timeout=None):
        raise AssertionError(f'unexpected network access: {getattr(request, "full_url", request)}')
    guard = mock.patch.object(urllib.request.OpenerDirector, 'open', refuse)
    guard.start()
    unittest.addModuleCleanup(guard.stop)


def analyze(out, *extra):
    return support.run_cli('analyze', '--model-dir', MODEL, '--trace', TRACE, '--out-dir', out, '--prefill-profile', PROFILE,
                           '--meminfo', MEM, *extra)


def report_of(out):
    return json.loads((Path(out) / 'report.json').read_text())


def ranked_rows(stdout):
    """(rank, roi, status) rows of the first ranked table in CLI output."""
    table = stdout[stdout.index('Ranked optimizations'):]
    return [(int(n), float(roi), status) for n, roi, status in RANKED_ROW.findall(table)]


def write_snapshots(path, scenario):
    path.write_text('\n'.join(json.dumps(r) for r in scenario.snapshots()))
    return path


def node_file(path, scenario, label):
    path.write_text(json.dumps(mon.local_summary(scenario.snapshots(), scenario.target, label)))
    return path


class ParserTests(unittest.TestCase):
    def test_layer_ids(self):
        self.assertEqual(cli.ids('0,1,L26, 27,'), (0, 1, 26, 27))
        self.assertEqual(cli.ids(''), ())
        with self.assertRaises(ValueError):
            cli.ids('first')

    def test_usage_errors_exit_2(self):
        cases = [(), ('bogus',), ('analyze',), ('analyze', '--model-dir', MODEL), ('weights',), ('startup',),
                 ('compare',), ('serve', '--report-dir', WORK, '--host', '0.0.0.0'), ('capture', '--out-dir', WORK, '--mode', 'gdb'),
                 ('weights', '--model-dir', MODEL, '--moe-format', 'Q1'), ('weights', '--model-dir', MODEL, '--profile', 'fast'),
                 ('optimize', '--top', 'three'), ('weights', '--model-dir', MODEL, '--protect-layers', 'a,b')]
        for argv in cases:
            with self.subTest(argv=argv):
                out, err, code = support.run_cli(*argv)
                self.assertEqual(code, 2)
                self.assertIn('usage: spark-prof', err)
                self.assertEqual(out, '')

    def test_help_lists_every_subcommand(self):
        out, _, code = support.run_cli('--help')
        self.assertEqual(code, 0)
        for name in ('startup', 'serve', 'capture', 'compare', 'optimize', 'weights', 'sensitivity', 'analyze'):
            self.assertIn(name, out)
        out, _, code = support.run_cli('optimize', '--help')
        self.assertEqual(code, 0)
        for flag in ('--prom-url', '--snapshot-a', '--model-dir', '--moe-format', '--draft-cost', '--context-tokens',
                     '--dequant-overhead', '--regime-points', '--top', '--json', '--ab-compare'):
            self.assertIn(flag, out)

    def test_prometheus_defaults(self):
        parser = cli.build_parser()
        with mock.patch.dict(os.environ, clear=False) as env:
            env.pop('SPARK_PROM_URL', None)
            self.assertEqual(cli.build_parser().parse_args(['compare', '--out-dir', 'x']).prom_url, 'http://127.0.0.1:9090')
            env['SPARK_PROM_URL'] = 'http://prom.example:9090'
            self.assertEqual(cli.build_parser().parse_args(['compare', '--out-dir', 'x']).prom_url, 'http://prom.example:9090')
        # analyze and optimize never query Prometheus unless asked to.
        self.assertIsNone(parser.parse_args(['optimize']).prom_url)
        self.assertIsNone(parser.parse_args(['analyze', '--model-dir', 'm', '--trace', 't', '--out-dir', 'o']).prom_url)
        args = parser.parse_args(['optimize', '--node', 'spark-a'])
        self.assertEqual((args.node, args.node_b, args.ab_compare, args.window, args.step), ('spark-a', 'spark-b', False, '1h', '30s'))


class WeightsTests(unittest.TestCase):
    def weights(self, *extra):
        out, err, code = support.run_cli('weights', '--model-dir', MODEL, *extra)
        self.assertEqual((code, err), (0, ''))
        return json.loads(out)

    def test_production_profile(self):
        w = self.weights()
        self.assertEqual((w['profile'], w['moe_format'], w['prune'], w['shortlist']), ('prod', 'fp3', .35, 40704))
        self.assertEqual(w['moe']['format'], 'fp3-H64')
        self.assertEqual(w['moe']['protected_layers'], 4)
        self.assertEqual(sorted(w['formats']), ['INT4', 'MXFP4', 'Q2', 'fp3-H64'])
        self.assertEqual(len(w['tensors']), 29)

    def test_w25_and_protection_overrides(self):
        fp3, w25 = self.weights(), self.weights('--moe-format', 'W25')
        self.assertEqual((w25['moe_format'], w25['moe']['format']), ('W25', 'W25-WHT64'))
        self.assertLess(w25['runtime_bytes'], fp3['runtime_bytes'])
        self.assertGreater(w25['ceiling'], fp3['ceiling'])
        bare = self.weights('--moe-format', 'W25', '--protect-layers', '')
        self.assertEqual(bare['moe']['protected_layers'], 0)
        self.assertNotIn('MXFP4', bare['formats'])
        self.assertEqual(bare['formats']['W25-WHT64']['runtime_bytes'], 28 * 512 * 4096 * 768 * 9 // 16)   # two 4-bit weights per byte -> 2 x 2.25 bits
        mx = self.weights('--moe-format', 'MXFP4')
        self.assertEqual(mx['moe']['protected_layers'], 28)
        self.assertNotIn('fp3-H64', mx['formats'])
        nv = self.weights('--moe-format', 'NVFP4', '--protect-layers', 'L0,L1')
        self.assertEqual(nv['moe']['protected_layers'], 2)

    def test_stock_profile_and_toggles(self):
        stock = self.weights('--profile', 'stock')
        self.assertEqual((stock['prune'], stock['shortlist']), (0, 262144))
        self.assertEqual(sorted(stock['formats']), ['BF16', 'MXFP4'])
        plain = self.weights('--no-q2', '--no-mtp', '--prune', '0.5', '--shortlist', '1000')
        self.assertNotIn('Q2', plain['formats'])
        self.assertEqual((plain['mtp'], plain['prune'], plain['shortlist']), (False, .5, 1000))

    def test_invalid_model_inputs(self):
        cases = [(('--prune', '1.5'), 'Invalid ordinal, pruning fraction or shortlist'),
                 (('--protect-layers', '0,99'), 'Invalid ordinal'),
                 (('--shortlist', '0'), 'Invalid ordinal'),
                 (('--scores', WORK / 'missing-scores.json'), 'missing-scores.json')]
        for extra, message in cases:
            with self.subTest(extra=extra):
                out, err, code = support.run_cli('weights', '--model-dir', MODEL, *extra)
                self.assertEqual((out, code), ('', 2))
                self.assertTrue(err.startswith('spark-prof: error: '))
                self.assertIn(message, err)
        out, err, code = support.run_cli('weights', '--model-dir', WORK / 'no-such-model')
        self.assertEqual(code, 2)
        self.assertIn('params.json', err)
        self.assertEqual(len(err.splitlines()), 1)

    def test_corrupt_checkpoint_is_an_input_error(self):
        with support.scratch() as folder:
            model = support.make_model(folder)
            index = json.loads((model / 'consolidated.safetensors.index.json').read_text())
            index['metadata']['total_size'] += 1
            (model / 'consolidated.safetensors.index.json').write_text(json.dumps(index))
            _, err, code = support.run_cli('weights', '--model-dir', model)
            self.assertEqual(code, 2)
            self.assertIn('Index and shard sizes disagree', err)
            (model / 'params.json').write_text(json.dumps(dict(dim=1)))
            _, err, code = support.run_cli('weights', '--model-dir', model)
            self.assertEqual(code, 2)
            self.assertIn("missing key 'hybrid_layer_pattern'", err)


class SensitivityTests(unittest.TestCase):
    def test_comparison_without_scores(self):
        out, _, code = support.run_cli('sensitivity', '--model-dir', MODEL, '--candidate', '6,8,65,67,10')
        c = json.loads(out)
        self.assertEqual(code, 0)
        self.assertEqual((c['current_global'], c['candidate_global'], c['delta_mib'], c['source']), ([6, 8, 65, 67], [6, 8, 10, 65, 67], 384, 'user_global'))
        self.assertIsNone(c['local_scores'])

    def test_scores_file(self):
        with support.scratch() as folder:
            scores = Path(folder) / 'scores.json'
            scores.write_text(json.dumps({'6': dict(source='fixture')}))
            out, _, code = support.run_cli('sensitivity', '--model-dir', MODEL, '--scores', scores)
        self.assertEqual(json.loads(out)['local_scores'], {'6': dict(source='fixture')})

    def test_measure_runs_the_audit_in_the_output_directory(self):
        calls = []

        def fake_run(cmd, cwd=None, check=False, **kw):
            calls.append((cmd, cwd, check))
            (Path(cwd) / 'sensitivity_scores.json').write_text(json.dumps({'8': dict(nmse=.1)}))
        with support.scratch() as folder, mock.patch.object(subprocess, 'run', fake_run):
            out, err, code = support.run_cli('sensitivity', '--model-dir', MODEL, '--measure', Path(folder) / 'audit/run1')
            self.assertTrue((Path(folder) / 'audit/run1').is_dir())
        (cmd, cwd, check), = calls
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(cmd[:2], [sys.executable, '-B'])
        self.assertEqual(Path(cmd[2]).name, 'run_audit.py')
        self.assertEqual(cmd[3], MODEL.resolve())
        self.assertTrue(check)
        self.assertEqual(Path(cwd).name, 'run1')
        self.assertEqual(json.loads(out)['local_scores'], {'8': dict(nmse=.1)})

    def test_failed_audit_is_reported(self):
        def fail(cmd, **kw):
            raise subprocess.CalledProcessError(3, cmd)
        with support.scratch() as folder, mock.patch.object(subprocess, 'run', fail):
            out, err, code = support.run_cli('sensitivity', '--model-dir', MODEL, '--measure', Path(folder) / 'audit')
        self.assertEqual((out, code), ('', 2))
        self.assertIn('returned non-zero exit status 3', err)

    def test_protection_lab_from_scores_and_server_log(self):
        scores = {'provenance': dict(pattern=support.PATTERN)}
        for i, g in enumerate(j for j, c in enumerate(support.PATTERN) if c == 'E'):
            scores[str(g)] = dict(ordinal=i, checkpoint_layer=g - 1, delta_bytes=2**20, w13=dict(nmse=.1), w2=dict(nmse=.2),
                                  output=dict(nmse=float(i)), nmse_per_GB=float(i), nmse_per_GiB=float(i))
        with support.scratch() as folder:
            folder = Path(folder)
            (folder / 'scores.json').write_text(json.dumps(scores))
            plain, _, _ = support.run_cli('sensitivity', '--model-dir', MODEL, '--scores', folder / 'scores.json')
            (folder / 'server.log').write_text((support.SAMPLE / 'startup.txt').read_text())
            out, err, code = support.run_cli('sensitivity', '--model-dir', MODEL, '--scores', folder / 'scores.json')
        self.assertIn('local_scores', json.loads(plain))           # no server.log beside the scores: plain comparison
        lab = json.loads(out)
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(sorted(lab), ['delta_bytes', 'note', 'ranking', 'sets'])
        self.assertEqual(lab['ranking'][0]['ordinal'], 27)
        self.assertEqual(lab['sets'][0]['name'], 'Production observed')
        self.assertEqual(lab['sets'][0]['vs_prod_GiB'], 0)


class StartupTests(unittest.TestCase):
    def test_startup_report_includes_cuda_graphs(self):
        out, _, code = support.run_cli('startup', '--log', support.SAMPLE / 'startup.txt')
        r = json.loads(out)
        self.assertEqual((code, r['total_s'], len(r['fp3'])), (0, 132, 19))
        self.assertIn('cuda_graphs', r)
        self.assertEqual(sorted(r['cuda_graphs']), ['capture_s', 'capture_sizes', 'captured', 'enforce_eager', 'max_capture_size',
                                                    'memory_gib', 'mentioned', 'modes', 'warnings'])

    def test_bad_logs(self):
        with support.scratch() as folder:
            log = Path(folder) / 'excerpt.log'
            log.write_text('Capturing CUDA graphs (decode, FULL)\n')
            out, err, code = support.run_cli('startup', '--log', log)
            self.assertEqual((out, code), ('', 2))
            self.assertEqual(err, 'spark-prof: error: Missing startup timestamps\n')
            out, err, code = support.run_cli('startup', '--log', Path(folder) / 'none.log')
            self.assertEqual(code, 2)
            self.assertIn('none.log', err)
            out, err, code = support.run_cli('startup', '--log', folder)
            self.assertEqual(code, 2)
            self.assertIn('Is a directory', err)


class ServeAndCaptureTests(unittest.TestCase):
    def test_serve_binds_loopback_only(self):
        with mock.patch.object(cli, 'ThreadingHTTPServer') as server:
            out, err, code = support.run_cli('serve', '--report-dir', WORK, '--port', '9001')
        (address, handler), _ = server.call_args
        self.assertEqual((code, address), (0, ('127.0.0.1', 9001)))
        self.assertEqual(handler.keywords, dict(directory=str(WORK)))
        server.return_value.__enter__.return_value.serve_forever.assert_called_once_with()
        self.assertEqual(cli.build_parser().parse_args(['serve', '--report-dir', 'x']).port, 8787)

    def test_interrupt_exits_130(self):
        with mock.patch.object(cli, 'ThreadingHTTPServer') as server:
            server.return_value.__enter__.return_value.serve_forever.side_effect = KeyboardInterrupt
            self.assertEqual(support.run_cli('serve', '--report-dir', WORK)[2], 130)
        with mock.patch.object(cli, 'ThreadingHTTPServer', side_effect=OSError(98, 'Address already in use')):
            _, err, code = support.run_cli('serve', '--report-dir', WORK)
        self.assertEqual(code, 2)
        self.assertIn('Address already in use', err)

    def test_capture_forwards_arguments(self):
        with mock.patch.object(cli.collector, 'capture') as capture:
            support.run_cli('capture', '--mode', 'perf', '--out-dir', 'cap', '--duration', '2', '--port', '8001', '--', 'python3', 'w.py', '--flag')
            support.run_cli('capture', '--out-dir', 'cap')
            support.run_cli('capture', '--out-dir', 'cap', '--mode', 'nsys', 'python3', 'w.py')
        self.assertEqual(capture.call_args_list, [mock.call('cap', 8001, 2.0, 'perf', ['python3', 'w.py', '--flag']),
                                                  mock.call('cap', 8000, 10, 'sample', []),
                                                  mock.call('cap', 8000, 10, 'nsys', ['python3', 'w.py'])])

    def test_capture_errors(self):
        with support.scratch() as folder:
            out, err, code = support.run_cli('capture', '--mode', 'perf', '--out-dir', Path(folder) / 'cap')
            self.assertEqual((out, code), ('', 2))
            self.assertEqual(err, 'spark-prof: error: Supply a workload command\n')
        with mock.patch.object(cli.collector, 'capture', side_effect=RuntimeError(('metrics', 503))):
            _, err, code = support.run_cli('capture', '--out-dir', 'cap')
        self.assertEqual(code, 2)
        self.assertIn("('metrics', 503)", err)
        with mock.patch.object(cli.collector, 'capture', side_effect=ConnectionRefusedError(111, 'Connection refused')):
            _, err, code = support.run_cli('capture', '--out-dir', 'cap')
        self.assertEqual(code, 2)
        self.assertIn('Connection refused', err)


class AnalyzeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = WORK / 'analyze-base'
        cls.stdout, cls.stderr, cls.code = analyze(cls.out)
        cls.report = report_of(cls.out)

    def test_exit_and_report_sections(self):
        self.assertEqual((self.code, self.stderr), (0, ''))
        self.assertEqual(sorted(self.report), ['detectors', 'memory', 'optimizations', 'options', 'profile', 'startup', 'trace', 'weights'])
        self.assertEqual(self.report['options'], {})
        self.assertEqual(self.report['startup'], {})
        self.assertEqual(self.report['memory']['total'], 127534080 * 1024)
        self.assertNotIn('monitoring', self.report)

    def test_ranked_findings_carry_the_full_schema(self):
        opt = self.report['optimizations']
        self.assertEqual(opt['schema'], 'spark-profiler/optimizations/v1')
        self.assertEqual(opt['inputs'], dict(weights=True, trace=True, startup=False, memory=True, monitoring=False))
        self.assertIn('273', json.dumps(opt['hardware']))
        findings = opt['findings']
        self.assertEqual([f['priority_rank'] for f in findings], list(range(1, len(findings) + 1)))
        self.assertEqual(len({f['id'] for f in findings}), len(findings))
        order = [optimizer.STATUS_ORDER[f['status']] for f in findings]
        self.assertEqual(order, sorted(order))
        for f in findings:
            with self.subTest(id=f['id']):
                self.assertFalse(set(REQUIRED) - set(f))
                self.assertIn(f['confidence'], ('high', 'medium', 'low'))
                self.assertIn(f['severity'], ('high', 'medium', 'low'))
                self.assertIn(f['impact']['kind'], ('measured', 'estimate'))
                self.assertTrue(f['estimated_impact'].startswith('[MEASURED] ' if f['impact']['kind'] == 'measured' else '[ESTIMATE] '))
                self.assertIsInstance(f['evidence'], dict)
                self.assertIsInstance(f['recommendations'], list)
                self.assertTrue(all(isinstance(r, str) and r for r in f['recommendations']))
                self.assertEqual(f['roi_score'] > 0, f['status'] == 'DETECTED')
                if f['status'] == 'DETECTED':
                    self.assertTrue(f['recommendations'])
        detected = [f['roi_score'] for f in findings if f['status'] == 'DETECTED']
        self.assertEqual(detected, sorted(detected, reverse=True))
        s = opt['summary']
        self.assertEqual(s['total'], len(findings))
        self.assertEqual(s['detected'] + s['mitigated'] + s['info'] + s['unavailable'], s['total'])
        self.assertEqual(s['measured'] + s['estimated'], s['detected'])
        self.assertEqual(s['top'], [f['id'] for f in findings[:3]])

    def test_all_detector_families_are_present(self):
        families = {f['detector'] for f in self.report['optimizations']['findings']}
        self.assertEqual(families, {'regime_crossover', 'bandwidth_attribution', 'mtp_efficiency', 'cuda_graph_launch', 'memory_headroom',
                                    'moe_router', 'legacy'})
        ids = {f['id'] for f in self.report['optimizations']['findings']}
        self.assertTrue({'decode_prefill_regime', 'moe_format_crossover', 'weight_bandwidth_attribution', 'mtp_draft_depth',
                         'mtp_concurrency_attribution', 'cuda_graph_launch_overhead', 'memory_headroom_kv', 'moe_router_pruning',
                         'moe_expert_balance'} <= ids)

    def test_legacy_detector_rows_only_gain_keys(self):
        legacy = self.report['detectors']
        self.assertEqual([d['id'] for d in legacy], ['weight_bw_waste', 'layer_quant_sensitivity', 'lm_head_mtp_bw', 'moe_routing_sparse_w2',
                                                     'gdp_microkernels_copies', 'sm121_tiling_act_math', 'pdl_overlap_guard',
                                                     'unified_mem_cold_load'])
        ranked = {f['id']: f for f in self.report['optimizations']['findings']}
        for d in legacy:
            for key in ('id', 'category', 'title', 'status', 'severity', 'summary', 'estimated_impact', 'evidence', 'recommendation', 'flags'):
                self.assertIn(key, d)
            f = ranked[d['id']]
            self.assertEqual((d['priority_rank'], d['roi_score'], d['confidence'], d['detector']),
                             (f['priority_rank'], f['roi_score'], f['confidence'], 'legacy'))
            self.assertEqual((f['status'], f['title'], sorted(f['evidence'])), (d['status'], d['title'], sorted(d['evidence'])))
            self.assertEqual(d['recommendations'][0], d['recommendation'])
            self.assertIn(d['impact_basis'], ('measured', 'estimate'))

    def test_stdout_tables(self):
        self.assertIn('Optimization Detectors (prod)', self.stdout)
        self.assertIn('Status     Severity  Opportunity', self.stdout)
        rows = ranked_rows(self.stdout)
        findings = self.report['optimizations']['findings']
        self.assertEqual(rows, [(f['priority_rank'], f['roi_score'], f['status']) for f in findings])
        s = self.report['optimizations']['summary']
        self.assertIn(f"Ranked optimizations · {s['detected']} detected ({s['measured']} measured, {s['estimated']} estimated)", self.stdout)
        self.assertEqual(self.stdout.count('[ESTIMATE]') + self.stdout.count('[MEASURED]'), len(findings))
        self.assertEqual(len(re.findall(r'^ {10}→ ', self.stdout, re.M)), s['detected'])      # one recommendation per detected finding
        self.assertLess(self.stdout.index('Optimization Detectors'), self.stdout.index('Ranked optimizations'))

    def test_sqlite_and_html_exports(self):
        findings = self.report['optimizations']['findings']
        db = sqlite3.connect(self.out / 'summary.sqlite')
        try:
            columns = [r[1] for r in db.execute('pragma table_info(optimizations)')]
            stored = db.execute('select priority_rank, id, status, roi_score, evidence, recommendations, node from optimizations order by rowid').fetchall()
            tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
        finally:
            db.close()
        self.assertEqual(columns, ['node', *cli.RANKED_COLUMNS])
        self.assertEqual([(r[0], r[1], r[2], r[3]) for r in stored], [(f['priority_rank'], f['id'], f['status'], f['roi_score']) for f in findings])
        self.assertEqual([json.loads(r[4]) for r in stored], [f['evidence'] for f in findings])
        self.assertEqual([json.loads(r[5]) for r in stored], [f['recommendations'] for f in findings])
        self.assertEqual({r[6] for r in stored}, {None})
        self.assertTrue({'detectors', 'kernels', 'buckets', 'pairs', 'layers', 'summary', 'optimizations'} <= tables)
        html = (self.out / 'report.html').read_text()
        self.assertIn('Ranked optimizations', html)
        self.assertIn('Optimization Detectors', html)
        self.assertNotIn('__REPORT__', html)

    def test_top_limits_the_printed_list_only(self):
        out = WORK / 'analyze-top'
        stdout, _, code = analyze(out, '--top', '3')
        self.assertEqual(code, 0)
        self.assertEqual([r[0] for r in ranked_rows(stdout)], [1, 2, 3])
        self.assertEqual(len(report_of(out)['optimizations']['findings']), len(self.report['optimizations']['findings']))

    def test_options_are_recorded_and_applied(self):
        out = WORK / 'analyze-options'
        _, _, code = analyze(out, '--moe-format', 'W25', '--draft-cost', '0.08', '--context-tokens', '4096', '--dequant-overhead', '0.5',
                             '--tokens', '8192', '--protect-layers', '')
        r = report_of(out)
        self.assertEqual(code, 0)
        self.assertEqual(r['options'], dict(moe_format='W25', draft_cost=.08, context_tokens=4096, dequant_overhead=.5))
        self.assertEqual((r['weights']['moe_format'], r['weights']['moe']['protected_layers']), ('W25', 0))
        by_id = {f['id']: f for f in r['optimizations']['findings']}
        modeled = by_id['moe_format_crossover']['evidence']['modeled']
        self.assertEqual((modeled['dequant_overhead'], modeled['dequant_overhead_basis'], modeled['low_bit']), (.5, 'option', 'W25'))
        self.assertEqual(by_id['moe_format_crossover']['evidence']['format_basis'], 'option')
        attribution = by_id['weight_bandwidth_attribution']['evidence']
        self.assertEqual((attribution['context_tokens'], attribution['context_basis']), (4096, 'option'))
        self.assertEqual(r['memory']['kv_used_estimate'], 8192 * r['weights']['kv_bytes_per_token'])

    def test_stock_profile(self):
        out = WORK / 'analyze-stock'
        stdout, _, code = analyze(out, '--profile', 'stock', '--startup-log', support.SAMPLE / 'startup.txt')
        r = report_of(out)
        self.assertEqual(code, 0)
        self.assertIn('Optimization Detectors (stock)', stdout)
        self.assertEqual((r['weights']['profile'], r['startup']['total_s']), ('stock', 132))
        self.assertEqual([d['status'] for d in r['detectors']], ['DETECTED'] * 8)
        top = r['optimizations']['findings'][0]
        self.assertEqual(top['status'], 'DETECTED')
        self.assertGreater(top['roi_score'], self.report['optimizations']['findings'][0]['roi_score'])

    def test_regime_points(self):
        points = [dict(format='W25', tokens=t, ms=20 + .02 * t) for t in (1, 512, 4096)] + [dict(format='MXFP4', tokens=t, ms=24 + .012 * t) for t in (1, 512, 4096)]
        path = WORK / 'points.json'
        path.write_text(json.dumps(points))
        out = WORK / 'analyze-points'
        _, _, code = analyze(out, '--regime-points', path)
        r = report_of(out)
        self.assertEqual(code, 0)
        self.assertEqual(r['options'], dict(regime_points=points))
        crossover = next(f for f in r['optimizations']['findings'] if f['id'] == 'moe_format_crossover')
        self.assertEqual(crossover['impact']['kind'], 'measured')
        fit, = crossover['evidence']['fits']['crossovers']
        self.assertEqual((fit['below'], fit['above'], fit['crossover_tokens'], fit['observed']), ('W25', 'MXFP4', 500.0, True))
        path.write_text(json.dumps(dict(points=points)))
        _, err, code = analyze(WORK / 'analyze-points-bad', '--regime-points', path)
        self.assertEqual(code, 2)
        self.assertIn('expected a JSON list of {format, tokens, ms} rows', err)
        self.assertFalse((WORK / 'analyze-points-bad').exists())

    def test_live_request_gives_a_measured_only_ranking(self):
        request = WORK / 'request.json'
        request.write_text(json.dumps(dict(usage=dict(prompt_tokens=8192, completion_tokens=64), ttft_ms=2400)))
        out = WORK / 'analyze-live'
        stdout, err, code = analyze(out, '--live-request', request)
        r = report_of(out)
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(r['live']['usage']['prompt_tokens'], 8192)
        self.assertEqual(sorted(r['memory']), ['available', 'cached', 'free', 'other_including_model', 'total'])
        opt = r['optimizations']
        self.assertTrue(opt['measured_only'])
        self.assertTrue(opt['findings'])
        self.assertEqual({f['impact']['kind'] for f in opt['findings']}, {'measured'})
        self.assertTrue(opt['dropped_estimates'])
        self.assertFalse({f['id'] for f in opt['findings']} & set(opt['dropped_estimates']))
        self.assertEqual([f['priority_rank'] for f in opt['findings']], list(range(1, len(opt['findings']) + 1)))
        self.assertEqual(opt['summary']['estimated'], 0)
        self.assertNotIn('[ESTIMATE]', stdout[stdout.index('Ranked optimizations'):])
        self.assertTrue(all(d['estimated_impact'] == '' for d in r['detectors'] if d['id'] in ('weight_bw_waste', 'lm_head_mtp_bw')))

    def test_telemetry_adds_serving_findings(self):
        scenario = support.Scenario(mem_available_gib=60.0, kv_usage=0.03)
        telemetry = write_snapshots(WORK / 'serving.jsonl', scenario)
        out = WORK / 'analyze-telemetry'
        stdout, _, code = analyze(out, '--telemetry', telemetry, '--label-a', 'Spark A (W25 v3)')
        r = report_of(out)
        self.assertEqual(code, 0)
        node = r['monitoring']['node']
        self.assertEqual((node['label'], node['source']), ('Spark A (W25 v3)', 'local_telemetry'))
        self.assertIsNone(r['monitoring']['ab'])
        self.assertEqual(node['host_ram']['breakdown']['kv_basis'], 'used_estimate')
        self.assertEqual(r['optimizations']['node'], 'Spark A (W25 v3)')
        self.assertIn('Ranked optimizations · Spark A (W25 v3) · ', stdout)
        by_id = {f['id']: f for f in r['optimizations']['findings']}
        self.assertEqual(by_id['mtp_concurrency_attribution']['status'], 'DETECTED')
        self.assertEqual(by_id['mtp_concurrency_attribution']['impact']['kind'], 'measured')
        self.assertNotEqual(by_id['mtp_draft_depth']['status'], 'UNAVAILABLE')
        self.assertEqual(by_id['memory_headroom_kv']['status'], 'DETECTED')
        self.assertEqual([d['id'] for d in r['detectors']][-2:], ['mtp_concurrency_variance', 'long_prefill_ram'])
        db = sqlite3.connect(out / 'summary.sqlite')
        try:
            self.assertEqual(db.execute('select count(*) from mtp_buckets').fetchone()[0], 3)
            self.assertEqual(db.execute('select distinct node from optimizations').fetchall(), [('Spark A (W25 v3)',)])
        finally:
            db.close()

    def test_prometheus_source_queries_only_the_analyzed_node(self):
        a, b = support.Scenario(), support.Scenario(target='spark-b')
        out = WORK / 'analyze-prom'
        with support.mocked_prometheus(a, b) as calls:
            _, _, code = analyze(out, '--prom-url', URL, '--window', '330s', '--step', '30s', '--end', a.window['end'])
        self.assertEqual(code, 0)
        self.assertEqual(report_of(out)['monitoring']['node']['source'], 'prometheus')
        self.assertTrue(calls)
        self.assertFalse([q for _, q in calls if 'spark-b' in json.dumps(q)])
        with support.mocked_prometheus(a, b) as calls:
            _, _, code = analyze(WORK / 'analyze-prom-ab', '--prom-url', URL, '--window', '330s', '--step', '30s', '--end', a.window['end'],
                                 '--ab-compare', '--label-b', 'Peer')
        r = report_of(WORK / 'analyze-prom-ab')
        self.assertTrue([q for _, q in calls if 'spark-b' in json.dumps(q)])
        self.assertEqual(r['monitoring']['ab']['b']['label'], 'Peer')
        self.assertEqual(r['optimizations']['peer']['node'], 'Peer')

    def test_sibling_files_are_discovered(self):
        folder = WORK / 'capture-dir'
        folder.mkdir()
        trace = folder / 'trace.json'
        trace.write_text(TRACE.read_text())
        (folder / 'prefill_profile.json').write_text(PROFILE.read_text())
        (folder / 'server_startup.log').write_text((support.SAMPLE / 'startup.txt').read_text())
        (folder / 'kernels.json').write_text(json.dumps([['GDP', 'kernel_a', 1000], ['MoE', 'kernel_b', 2000]]))
        stdout, err, code = support.run_cli('analyze', '--model-dir', MODEL, '--trace', trace, '--out-dir', folder / 'out', '--meminfo', MEM)
        r = report_of(folder / 'out')
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(r['startup']['total_s'], 132)
        self.assertTrue(r['profile']['groups'])
        self.assertIsNotNone(r['trace']['kernels_delta_ns'])
        self.assertTrue(r['optimizations']['inputs']['startup'])
        self.assertIsNone(self.report['trace']['kernels_delta_ns'])

    def test_input_errors(self):
        empty = WORK / 'empty-trace.json'
        empty.write_text(json.dumps(dict(traceEvents=[])))
        notrace = WORK / 'not-a-trace.json'
        notrace.write_text(json.dumps(dict(events=[])))
        cases = [(('--trace', WORK / 'missing.json'), 'missing.json'), (('--trace', empty), 'No kernel events in trace'),
                 (('--trace', notrace), 'no traceEvents array'), (('--meminfo', WORK / 'no-meminfo'), 'no-meminfo'),
                 (('--telemetry', WORK / 'no-telemetry.jsonl'), 'no-telemetry.jsonl'), (('--window', 'soon', '--prom-url', URL), 'invalid duration')]
        for extra, message in cases:
            with self.subTest(extra=extra[0]):
                out = WORK / 'analyze-error'
                stdout, err, code = support.run_cli('analyze', '--model-dir', MODEL, '--out-dir', out, '--prefill-profile', PROFILE,
                                                    *(() if extra[0] == '--trace' else ('--trace', TRACE)),
                                                    *(() if extra[0] == '--meminfo' else ('--meminfo', MEM)), *extra)
                self.assertEqual(code, 2)
                self.assertTrue(err.startswith('spark-prof: error: '), err)
                self.assertIn(message, err)
                self.assertNotIn('Traceback', err)
                self.assertFalse(out.exists())


class CompareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = node_file(WORK / 'node-a.json', support.Scenario(), 'Spark A (W25 v3)')
        cls.b = node_file(WORK / 'node-b.json', support.Scenario(target='spark-b', step_ms=lambda r: 30.0 if r < 2 else 39.0 if r < 6 else 60.0,
                                                                 mem_available_gib=12.0), 'Spark B (MXFP4)')

    def test_ranked_lists_for_both_nodes(self):
        out = WORK / 'compare'
        stdout, err, code = support.run_cli('compare', '--snapshot-a', self.a, '--snapshot-b', self.b, '--out-dir', out)
        r = report_of(out)
        self.assertEqual((code, err), (0, ''))
        self.assertEqual(r['kind'], 'ab_compare')
        self.assertLess(stdout.index('Metric'), stdout.index('Ranked optimizations · Spark A (W25 v3)'))
        self.assertLess(stdout.index('Ranked optimizations · Spark A (W25 v3)'), stdout.index('Ranked optimizations · Spark B (MXFP4)'))
        self.assertIn(f"Wrote {out / 'report.json'} and {out / 'report.html'}", stdout)
        opt = r['optimizations']
        self.assertEqual((opt['node'], opt['peer']['node']), ('Spark A (W25 v3)', 'Spark B (MXFP4)'))
        peer = {f['id']: f for f in opt['peer']['findings']}
        self.assertEqual(peer['memory_headroom_kv']['status'], 'DETECTED')        # 12 GiB available: tight RAM on the peer
        self.assertEqual(peer['memory_headroom_kv']['evidence']['headroom']['state'], 'tight')
        db = sqlite3.connect(out / 'summary.sqlite')
        try:
            nodes = dict(db.execute('select node, count(*) from optimizations group by node').fetchall())
            self.assertGreater(db.execute('select count(*) from ab_deltas').fetchone()[0], 20)
        finally:
            db.close()
        self.assertEqual(nodes, {'Spark A (W25 v3)': len(opt['findings']), 'Spark B (MXFP4)': len(opt['peer']['findings'])})
        self.assertEqual(json.loads((out / 'snapshot-a.json').read_text())['label'], 'Spark A (W25 v3)')

    def test_top_and_silent_peer(self):
        idle = WORK / 'idle-b.json'
        idle.write_text(json.dumps(mon.empty_summary('spark-b', 'Spark B', 'offline')))
        stdout, _, code = support.run_cli('compare', '--snapshot-a', self.a, '--snapshot-b', idle, '--out-dir', WORK / 'compare-idle', '--top', '2')
        self.assertEqual(code, 0)
        self.assertEqual(stdout.count('Ranked optimizations'), 1)       # a peer with nothing but UNAVAILABLE rows is not printed
        self.assertEqual([r[0] for r in ranked_rows(stdout)], [1, 2])
        self.assertIn('note [Spark B]: offline', stdout)

    def test_prometheus_compare_is_read_only_and_labelled(self):
        a, b = support.Scenario(), support.Scenario(target='spark-b')
        with support.mocked_prometheus(a, b) as calls:
            stdout, _, code = support.run_cli('compare', '--prom-url', URL, '--window', '330s', '--end', a.window['end'], '--out-dir', WORK / 'compare-prom',
                                              '--label-a', 'A', '--label-b', 'B', '--memory-a', self.memory_file())
        r = report_of(WORK / 'compare-prom')
        self.assertEqual(code, 0)
        self.assertEqual({q['match[]'][0] for path, q in calls if path.endswith('values')}, {'{target="spark-a"}', '{target="spark-b"}'})
        self.assertEqual(r['monitoring']['ab']['a']['host_ram']['breakdown']['weights_gib'], 40.0)
        self.assertTrue(all(row['better'] in (None, 'tie') for row in r['monitoring']['ab']['rows']))

    def memory_file(self):
        path = WORK / 'memory-a.json'
        path.write_text(json.dumps(dict(weights_gib=40.0, kv_gib=12.0, scratch_gib=4.0)))
        return path

    def test_snapshot_with_memory_breakdown(self):
        stdout, _, code = support.run_cli('compare', '--snapshot-a', self.a, '--snapshot-b', self.b, '--memory-a', self.memory_file(),
                                          '--memory-b', self.memory_file(), '--out-dir', WORK / 'compare-mem')
        ab = report_of(WORK / 'compare-mem')['monitoring']['ab']
        self.assertEqual(ab['a']['host_ram']['breakdown'], dict(weights_gib=40.0, kv_gib=12.0, scratch_gib=4.0, label=None, other_gib=5.625))
        self.assertEqual(ab['a']['host_ram']['mem_available_gib'], 60.0)

    def test_no_sources_and_bad_snapshot(self):
        stdout, _, code = support.run_cli('compare', '--prom-url', '', '--out-dir', WORK / 'compare-none')
        self.assertEqual(code, 0)
        self.assertIn('note [spark-a]: No --prom-url, snapshot or telemetry supplied', stdout)
        bad = WORK / 'bad-node.json'
        bad.write_text(json.dumps(dict(mtp={}, label='Broken')))
        _, err, code = support.run_cli('compare', '--snapshot-a', bad, '--snapshot-b', self.b, '--out-dir', WORK / 'compare-bad')
        self.assertEqual(code, 2)
        self.assertEqual(err, "spark-prof: error: missing key 'moe'\n")
        bad.write_text(json.dumps(dict(weights={})))
        _, err, code = support.run_cli('compare', '--snapshot-a', bad, '--snapshot-b', self.b, '--out-dir', WORK / 'compare-bad')
        self.assertIn('not a spark-profiler telemetry snapshot', err)
        bad.write_text('{nope')
        _, err, code = support.run_cli('compare', '--snapshot-a', bad, '--snapshot-b', self.b, '--out-dir', WORK / 'compare-bad')
        self.assertEqual(code, 2)
        self.assertFalse((WORK / 'compare-bad').exists())


class OptimizeTests(unittest.TestCase):
    def test_needs_an_input(self):
        out, err, code = support.run_cli('optimize')
        self.assertEqual((out, code), ('', 2))
        self.assertIn('optimize needs at least one input', err)
        for flag in ('--prom-url', '--telemetry', '--snapshot-a', '--model-dir', '--startup-log', '--trace', '--meminfo'):
            self.assertIn(flag, err)

    def test_snapshot_scan_writes_json_and_report_directory(self):
        node = node_file(WORK / 'opt-node.json', support.Scenario(), 'Spark A (W25 v3)')
        target, out = WORK / 'nested/dir/smoke.json', WORK / 'optimize-out'
        stdout, err, code = support.run_cli('optimize', '--snapshot-a', node, '--json', target, '--out-dir', out)
        self.assertEqual((code, err), (0, ''))
        r = json.loads(target.read_text())
        self.assertEqual(r, report_of(out))
        self.assertEqual((r['kind'], r['options']), ('optimize', {}))
        self.assertEqual(r['optimizations']['inputs'], dict(weights=False, trace=False, startup=False, memory=False, monitoring=True))
        self.assertIsNone(r['monitoring']['ab'])
        self.assertNotIn('peer', r['optimizations'])
        self.assertEqual(ranked_rows(stdout), [(f['priority_rank'], f['roi_score'], f['status']) for f in r['optimizations']['findings']])
        self.assertIn(f"Wrote {target} and {out / 'report.json'} and {out / 'report.html'}", stdout)
        self.assertIn('Ranked optimizations', (out / 'report.html').read_text())
        db = sqlite3.connect(out / 'summary.sqlite')
        try:
            self.assertEqual(db.execute('select count(*) from optimizations').fetchone()[0], len(r['optimizations']['findings']))
            self.assertEqual(db.execute('select count(*) from mtp_buckets').fetchone()[0], 3)
        finally:
            db.close()
        by_id = {f['id']: f for f in r['optimizations']['findings']}
        self.assertEqual(by_id['memory_headroom_kv']['status'], 'DETECTED')
        self.assertEqual(by_id['cuda_graph_launch_overhead']['status'], 'UNAVAILABLE')
        self.assertEqual(by_id['moe_router_pruning']['status'], 'UNAVAILABLE')

    def test_stdout_only_scan(self):
        node = node_file(WORK / 'opt-node2.json', support.Scenario(), 'A')
        before = sorted(p.name for p in WORK.iterdir())
        stdout, _, code = support.run_cli('optimize', '--snapshot-a', node, '--top', '2')
        self.assertEqual(code, 0)
        self.assertEqual([r[0] for r in ranked_rows(stdout)], [1, 2])
        self.assertNotIn('Wrote', stdout)
        self.assertEqual(sorted(p.name for p in WORK.iterdir()), before)

    def test_telemetry_directory_and_notes(self):
        folder = WORK / 'opt-capture'
        folder.mkdir()
        write_snapshots(folder / 'telemetry.jsonl', support.Scenario(reset_at=6))
        stdout, _, code = support.run_cli('optimize', '--telemetry', folder, '--label-a', 'Spark A')
        self.assertEqual(code, 0)
        self.assertIn('note [Spark A]: 1 counter reset(s) in the window', stdout)
        self.assertIn('Ranked optimizations · Spark A', stdout)
        stdout2, _, _ = support.run_cli('optimize', '--telemetry-a', folder, '--label-a', 'Spark A')
        self.assertEqual(stdout2, stdout)

    def test_prometheus_scan_never_queries_the_peer_unless_asked(self):
        a, b = support.Scenario(), support.Scenario(target='spark-b', mem_available_gib=10.0)
        argv = ('optimize', '--prom-url', URL, '--node', 'spark-a', '--window', '330s', '--step', '30s', '--end', a.window['end'])
        with support.mocked_prometheus(a, b) as calls:
            stdout, _, code = support.run_cli(*argv, '--json', WORK / 'opt-prom.json')
        r = json.loads((WORK / 'opt-prom.json').read_text())
        self.assertEqual(code, 0)
        self.assertEqual(r['monitoring']['node']['source'], 'prometheus')
        self.assertTrue(all('spark-a' in json.dumps(q) and 'spark-b' not in json.dumps(q) for _, q in calls))
        self.assertEqual(stdout.count('Ranked optimizations'), 1)
        with support.mocked_prometheus(a, b) as calls:
            stdout, _, code = support.run_cli(*argv, '--ab-compare', '--label-b', 'Spark B', '--json', WORK / 'opt-prom-ab.json')
        r = json.loads((WORK / 'opt-prom-ab.json').read_text())
        self.assertTrue(any('spark-b' in json.dumps(q) for _, q in calls))
        self.assertEqual(r['optimizations']['peer']['node'], 'Spark B')
        self.assertEqual(stdout.count('Ranked optimizations'), 2)
        self.assertEqual(len(r['monitoring']['ab']['rows']), len(mon.COMPARE_ROWS))

    def test_unreachable_prometheus_still_ranks_what_it_can(self):
        import urllib.error
        with mock.patch.object(urllib.request.OpenerDirector, 'open', side_effect=urllib.error.URLError('Connection refused')):
            stdout, err, code = support.run_cli('optimize', '--prom-url', URL, '--model-dir', MODEL, '--window', '5m')
        self.assertEqual((code, err), (0, ''))
        self.assertIn('note [spark-a]: ', stdout)
        self.assertIn('Connection refused', stdout)
        rows = ranked_rows(stdout)
        self.assertEqual(rows[0][2], 'DETECTED')            # the weight ledger still yields a finding

    def test_model_only_scan_strips_the_tensor_table(self):
        stdout, _, code = support.run_cli('optimize', '--model-dir', MODEL, '--moe-format', 'W25', '--protect-layers', '', '--json', WORK / 'opt-model.json')
        r = json.loads((WORK / 'opt-model.json').read_text())
        self.assertEqual(code, 0)
        self.assertNotIn('tensors', r['weights'])
        self.assertEqual((r['weights']['moe_format'], r['options']), ('W25', dict(moe_format='W25')))
        self.assertLess((WORK / 'opt-model.json').stat().st_size, 400_000)
        by_id = {f['id']: f for f in r['optimizations']['findings']}
        # Every routed expert is already W25 and the LM head INT4: nothing left to save in this sparse checkpoint.
        self.assertEqual(by_id['weight_bandwidth_attribution']['status'], 'MITIGATED')
        self.assertEqual(by_id['weight_bandwidth_attribution']['evidence']['next_savings'], [])
        self.assertNotEqual(by_id['moe_format_crossover']['status'], 'UNAVAILABLE')
        self.assertEqual(by_id['memory_headroom_kv']['status'], 'UNAVAILABLE')
        self.assertNotIn('monitoring', r)

    def test_model_with_bf16_trunk_ranks_the_trunk_lever(self):
        stdout, _, code = support.run_cli('optimize', '--model-dir', TRUNK, '--moe-format', 'W25', '--protect-layers', '', '--json', WORK / 'opt-trunk.json')
        r = json.loads((WORK / 'opt-trunk.json').read_text())
        top = r['optimizations']['findings'][0]
        self.assertEqual((code, top['id'], top['status'], top['impact']['kind']), (0, 'weight_bandwidth_attribution', 'DETECTED', 'estimate'))
        self.assertEqual(top['title'], 'Next bandwidth savings live outside the routed experts')
        trunk_bytes = 8 * 2 * 2 * support.DIM**2
        self.assertEqual(top['evidence']['non_moe_trunk']['bytes'], trunk_bytes)
        best = top['evidence']['next_savings'][0]
        self.assertEqual((best['group'], best['format'], best['to_format'], best['bytes']), ('smqa_attention', 'BF16', 'INT4', trunk_bytes))
        total = top['evidence']['bytes_per_step']
        self.assertAlmostEqual(top['impact']['gain_pct'], 100 * best['bytes_saved'] / (total - best['bytes_saved']), places=2)
        self.assertAlmostEqual(top['evidence']['step_ceiling_per_s'], 273e9 / total, places=4)
        self.assertTrue(top['estimated_impact'].startswith('[ESTIMATE] '))
        self.assertEqual(ranked_rows(stdout)[0], (1, top['roi_score'], 'DETECTED'))

    def test_trace_requires_a_model(self):
        trace = support.decode_trace(WORK / 'decode.json')
        out, err, code = support.run_cli('optimize', '--trace', trace)
        self.assertEqual((out, code), ('', 2))
        self.assertIn('--trace needs --model-dir', err)
        stdout, _, code = support.run_cli('optimize', '--trace', trace, '--model-dir', MODEL, '--tokens', '1', '--json', WORK / 'opt-trace.json')
        r = json.loads((WORK / 'opt-trace.json').read_text())
        self.assertEqual(code, 0)
        graph = next(f for f in r['optimizations']['findings'] if f['id'] == 'cuda_graph_launch_overhead')
        self.assertNotEqual(graph['status'], 'UNAVAILABLE')
        self.assertEqual(graph['impact']['kind'], 'measured')
        self.assertTrue(r['trace']['launch']['graph_launches'])

    def test_startup_log_full_and_excerpt(self):
        stdout, _, code = support.run_cli('optimize', '--startup-log', support.SAMPLE / 'startup.txt', '--json', WORK / 'opt-startup.json')
        r = json.loads((WORK / 'opt-startup.json').read_text())
        self.assertEqual((code, r['startup']['total_s']), (0, 132))
        excerpt = WORK / 'excerpt.log'
        excerpt.write_text("non-default args: {'enforce_eager': True}\nWARNING CUDA graphs disabled: falling back to eager mode\n")
        stdout, _, code = support.run_cli('optimize', '--startup-log', excerpt, '--json', WORK / 'opt-excerpt.json')
        r = json.loads((WORK / 'opt-excerpt.json').read_text())
        self.assertEqual(code, 0)
        self.assertEqual(sorted(r['startup']), ['cuda_graphs'])
        self.assertEqual((r['startup']['cuda_graphs']['enforce_eager'], r['startup']['cuda_graphs']['captured']), (True, False))
        graph = next(f for f in r['optimizations']['findings'] if f['id'] == 'cuda_graph_launch_overhead')
        self.assertEqual(graph['status'], 'DETECTED')
        self.assertIn('eager', json.dumps(graph).lower())

    def test_meminfo_with_and_without_model(self):
        tight = WORK / 'tight-meminfo'
        tight.write_text('MemTotal: 127534080 kB\nMemFree: 1048576 kB\nMemAvailable: 8388608 kB\nCached: 4194304 kB\n')
        stdout, _, code = support.run_cli('optimize', '--meminfo', tight, '--json', WORK / 'opt-mem.json')
        r = json.loads((WORK / 'opt-mem.json').read_text())
        self.assertEqual(code, 0)
        self.assertEqual(r['memory'], dict(total=127534080 * 1024.0, available=8388608 * 1024.0))
        mem = next(f for f in r['optimizations']['findings'] if f['id'] == 'memory_headroom_kv')
        self.assertEqual((mem['status'], mem['evidence']['headroom']['state'], mem['priority_rank']), ('DETECTED', 'tight', 1))
        stdout, _, code = support.run_cli('optimize', '--meminfo', MEM, '--model-dir', MODEL, '--kv-bytes', str(12 * 2**30), '--tokens', '1000',
                                          '--json', WORK / 'opt-mem-model.json')
        r = json.loads((WORK / 'opt-mem-model.json').read_text())
        self.assertEqual((r['memory']['kv_virtual'], r['memory']['kv_used_estimate']), (12 * 2**30, 1000 * r['weights']['kv_bytes_per_token']))
        mem = next(f for f in r['optimizations']['findings'] if f['id'] == 'memory_headroom_kv')
        self.assertEqual((mem['status'], mem['evidence']['headroom']['state'], mem['evidence']['kv']['pool_gib']), ('DETECTED', 'opportunity', 12.0))

    def test_model_pairs_with_telemetry_for_the_ram_breakdown(self):
        telemetry = write_snapshots(WORK / 'opt-serving.jsonl', support.Scenario())
        stdout, _, code = support.run_cli('optimize', '--telemetry', telemetry, '--model-dir', MODEL, '--meminfo', MEM, '--json', WORK / 'opt-pair.json')
        r = json.loads((WORK / 'opt-pair.json').read_text())
        ram = r['monitoring']['node']['host_ram']
        self.assertEqual(code, 0)
        self.assertEqual((ram['source'], ram['mem_total_gib']), ('capture_snapshots', 121.625))     # live RAM wins over meminfo
        self.assertGreater(ram['breakdown']['weights_gib'], 0)
        regime = next(f for f in r['optimizations']['findings'] if f['id'] == 'decode_prefill_regime')
        self.assertNotEqual(regime['status'], 'UNAVAILABLE')

    def test_bad_inputs(self):
        cases = [(('--snapshot-a', WORK / 'nope.json'), 'nope.json'), (('--startup-log', WORK / 'nope.log'), 'nope.log'),
                 (('--meminfo', WORK / 'nope-meminfo'), 'nope-meminfo'), (('--model-dir', WORK / 'nope-model'), 'params.json'),
                 (('--prom-url', URL, '--step', 'fast'), 'invalid duration'),
                 (('--model-dir', MODEL, '--regime-points', WORK / 'nope-points.json'), 'nope-points.json')]
        for extra, message in cases:
            with self.subTest(extra=extra[0]):
                out, err, code = support.run_cli('optimize', *extra)
                self.assertEqual((out, code), ('', 2))
                self.assertIn(message, err)


class MainTests(unittest.TestCase):
    def test_success_returns_none(self):
        with mock.patch('builtins.print'):
            self.assertIsNone(cli.main(['weights', '--model-dir', str(MODEL)]))

    def test_debug_keeps_the_traceback(self):
        with mock.patch.dict(os.environ, dict(SPARK_PROF_DEBUG='1')):
            with self.assertRaises(FileNotFoundError):
                cli.main(['startup', '--log', str(WORK / 'none.log')])
        with mock.patch.dict(os.environ, clear=False) as env:
            env.pop('SPARK_PROF_DEBUG', None)
            with self.assertRaises(SystemExit) as caught, mock.patch('sys.stderr'):
                cli.main(['startup', '--log', str(WORK / 'none.log')])
        self.assertEqual(caught.exception.code, 2)

    def test_errors_without_a_message_name_the_exception(self):
        with mock.patch.object(cli, 'run', side_effect=RuntimeError()):
            _, err, code = support.run_cli('weights')
        self.assertEqual((err, code), ('spark-prof: error: RuntimeError\n', 2))
        with mock.patch.object(cli, 'run', side_effect=sqlite3.OperationalError('database is locked')):
            _, err, code = support.run_cli('weights')
        self.assertEqual((err, code), ('spark-prof: error: database is locked\n', 2))
        with mock.patch.object(cli, 'run', side_effect=TypeError('a bug, not an input error')):
            with self.assertRaises(TypeError):
                support.run_cli('weights')

    def test_argv_defaults_to_sys_argv(self):
        import contextlib
        import io
        out = io.StringIO()
        with mock.patch.object(sys, 'argv', ['spark-prof', 'sensitivity', '--model-dir', str(MODEL)]), contextlib.redirect_stdout(out):
            cli.main()
        self.assertIn('current_global', json.loads(out.getvalue()))

    def test_python_dash_m_entry_point(self):
        import contextlib
        import io
        out = io.StringIO()
        with mock.patch.object(sys, 'argv', ['spark_profiler', 'startup', '--log', str(support.SAMPLE / 'startup.txt')]), \
                contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as caught:
            runpy.run_module('spark_profiler', run_name='__main__')
        self.assertIsNone(caught.exception.code)
        self.assertEqual(json.loads(out.getvalue())['total_s'], 132)
        with mock.patch.object(sys, 'argv', ['spark_profiler']), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            runpy.run_module('spark_profiler', run_name='__main__')
        self.assertEqual(caught.exception.code, 2)


class TableHelperTests(unittest.TestCase):
    def test_write_tables_replaces_and_skips_empty(self):
        path = WORK / 'tables.sqlite'
        cli.write_tables(path, dict(rows=[dict(a=1, b=dict(x=1)), dict(a=2, c=[1, 2])], empty=[]))
        cli.write_tables(path, dict(rows=[dict(a=3)], empty=[]))
        db = sqlite3.connect(path)
        try:
            self.assertEqual(db.execute('select * from rows').fetchall(), [(3,)])
            self.assertEqual([r[0] for r in db.execute("select name from sqlite_master where type='table'")], ['rows'])
        finally:
            db.close()
        cli.write_tables(path, dict(rows=[dict(a=1, b=dict(x=1)), dict(a=2, c=[1, 2])]))
        db = sqlite3.connect(path)
        try:
            self.assertEqual(db.execute('select a, b, c from rows').fetchall(), [(1, '{"x": 1}', None), (2, None, '[1, 2]')])
        finally:
            db.close()

    def test_row_helpers(self):
        self.assertEqual(cli.monitoring_rows(None), {})
        self.assertEqual(cli.optimization_rows(None), {})
        self.assertEqual(cli.optimization_rows({}), {})
        node = mon.local_summary(support.Scenario().snapshots(), 'spark-a', 'A')
        rows = cli.monitoring_rows(dict(node=node, ab=None))
        self.assertEqual(sorted(rows), ['mtp_buckets', 'ttft_segments'])
        self.assertEqual([r['bucket'] for r in rows['mtp_buckets']], list(mon.CONCURRENCY))
        self.assertEqual(cli._ram_bytes(dict(mem_total_gib=2, mem_available_gib=None)),
                         dict(total=2 * 2**30, available=None, min_available=None, source=None))
        optimizations = optimizer.optimize(dict(monitoring=dict(node=node, ab=mon.compare(node, dict(node, label='B')))))
        flat = cli.optimization_rows(optimizations)['optimizations']
        self.assertEqual({r['node'] for r in flat}, {'A', 'B'})
        self.assertEqual(set(flat[0]), {'node', *cli.RANKED_COLUMNS})


if __name__ == '__main__':
    unittest.main()
