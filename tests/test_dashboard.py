"""dashboard.html: JSON embedding, escaping, self-containment, and the embedded script executed against a DOM stub.

The script tests need a JavaScript engine (node or gjs) and are skipped when none is installed; nothing is downloaded.
"""
import json
import re
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

import support
from spark_profiler import dashboard, monitoring as mon, optimizer

TEMPLATE = (support.ROOT / 'spark_profiler/dashboard.html').read_text()
MEMINFO = ('MemTotal:       127534080 kB\nMemFree:        20971520 kB\nMemAvailable:   62914560 kB\n'
           'Cached:         31457280 kB\nSwapTotal:             0 kB\nSwapFree:              0 kB\n')
BROKEN = ('undefined', 'NaN', '[object Object]', 'Infinity')
REPORTS = {}


def embedded(html):
    """The report object embedded in a rendered page."""
    start = html.index('=', html.index('const {live,')) + 1
    return json.JSONDecoder().raw_decode(html, start)[0]


def setUpModule():
    """Render one report per CLI flow once; the tests below inspect the pages."""
    global WORK
    folder = support.scratch()
    unittest.addModuleCleanup(folder.cleanup)
    WORK = Path(folder.name)
    guard = mock.patch.object(urllib.request.OpenerDirector, 'open', side_effect=AssertionError('unexpected network access'))
    guard.start()
    unittest.addModuleCleanup(guard.stop)
    (WORK / 'model').mkdir()
    model = support.make_model(WORK / 'model')
    trace = support.sample_trace(WORK / 'trace.json')
    decode = support.decode_trace(WORK / 'decode.json', replays=3)
    (WORK / 'meminfo').write_text(MEMINFO)
    hot = {('3', str(i)): (60.0 if i == 0 else 1.0) for i in range(32)}
    a = support.Scenario(moe=dict(active_k=6.5, distinct=44), expert_tokens=hot,
                         prompts={1: [(400, 0.05)] * 4, 2: [(4000, 0.9)] * 2, 3: [(30000, 9.0)], 5: [(400, 0.05)], 8: [(4000, 1.1)]})
    b = support.Scenario(target='spark-b', step_ms=lambda r: 30.0 if r < 2 else 39.0 if r < 6 else 60.0, mem_available_gib=12.0)
    (WORK / 'a.jsonl').write_text('\n'.join(json.dumps(r) for r in a.snapshots()))
    (WORK / 'a.json').write_text(json.dumps(mon.local_summary(a.snapshots(), 'spark-a', 'Spark A (W25 v3)')))
    (WORK / 'b.json').write_text(json.dumps(mon.local_summary(b.snapshots(), 'spark-b', 'Spark B (MXFP4)')))
    (WORK / 'live.json').write_text(json.dumps(dict(phase='prefill', prompt_tokens=8192, prompt_tok_s_http=3400.5, wall_ns=2.4e9)))
    scores = {'provenance': dict(pattern=support.PATTERN)}          # a local audit, as audit_gpu.py writes it
    for i, g in enumerate(j for j, c in enumerate(support.PATTERN) if c == 'E'):
        scores[str(g)] = dict(ordinal=i, checkpoint_layer=g - 1, delta_bytes=2**28, nmse=.01 * (i + 1), w13=dict(nmse=.1), w2=dict(nmse=.2),
                              output=dict(nmse=.01 * (i + 1)), nmse_per_GB=.04 * (i + 1), nmse_per_GiB=.04 * (i + 1))
    (WORK / 'scores.json').write_text(json.dumps(scores))
    common = ('--model-dir', model, '--meminfo', WORK / 'meminfo')
    profile = ('--prefill-profile', support.SAMPLE / 'prefill_profile.json')
    flows = dict(
        analyze=('analyze', *common, *profile, '--trace', trace, '--telemetry', WORK / 'a.jsonl', '--label-a', 'Spark A (W25 v3)',
                 '--ab-compare', '--snapshot-b', WORK / 'b.json', '--startup-log', support.SAMPLE / 'startup.txt', '--moe-format', 'W25'),
        plain=('analyze', *common, *profile, '--trace', trace),
        live=('analyze', *common, *profile, '--trace', trace, '--live-request', WORK / 'live.json'),
        live_lab=('analyze', *common, *profile, '--trace', trace, '--live-request', WORK / 'live.json', '--scores', WORK / 'scores.json',
                  '--startup-log', support.SAMPLE / 'startup.txt'),
        compare=('compare', '--snapshot-a', WORK / 'a.json', '--snapshot-b', WORK / 'b.json'),
        optimize=('optimize', '--snapshot-a', WORK / 'a.json'),
        optimize_trace=('optimize', '--model-dir', model, '--trace', decode, '--tokens', '1'),
        optimize_full=('optimize', *common, '--trace', decode, '--tokens', '1', '--telemetry', WORK / 'a.jsonl',
                       '--startup-log', support.SAMPLE / 'startup.txt', '--moe-format', 'W25', '--protect-layers', ''))
    for name, argv in flows.items():
        out = WORK / name
        _, err, code = support.run_cli(*argv, '--out-dir', out)
        assert code == 0, (name, err)
        REPORTS[name] = (json.loads((out / 'report.json').read_text()), (out / 'report.html').read_text())


class TemplateTests(unittest.TestCase):
    def test_single_placeholder_and_script(self):
        self.assertEqual(TEMPLATE.count('__REPORT__'), 1)
        self.assertEqual(TEMPLATE.count('<script>'), 1)
        self.assertEqual(TEMPLATE.count('</script>'), 1)
        self.assertEqual(TEMPLATE.count('<style>'), 1)

    def test_self_contained(self):
        for needle in ('http://', 'https://', '//cdn', '<link', '<iframe', '<img', '<object', '<embed', '@import', 'url(', 'fetch(',
                       'XMLHttpRequest', 'import(', 'require(', 'WebSocket', 'sendBeacon', 'localStorage', 'document.cookie', 'eval('):
            self.assertNotIn(needle, TEMPLATE, needle)
        self.assertIsNone(re.search(r'<[a-z]+[^>]*\s(src|href|srcset|data|action)\s*=', TEMPLATE))     # no element loads a resource
        self.assertIsNone(re.search(r'\bNaN\b', TEMPLATE))

    def test_sections_and_tags_exist(self):
        for text in ('Ranked optimizations', 'Optimization Detectors', 'Spark A / B', 'Serving telemetry', 'Not exposed on this node',
                     'MEASURED', 'ESTIMATE', 'peer node', 'Measured-only view', 'No analysis sections in this report.',
                     'ALL', 'DETECTED', 'MITIGATED', 'INFO', 'UNAVAILABLE'):
            self.assertIn(text, TEMPLATE, text)

    def test_every_status_and_tag_has_a_style(self):
        style = TEMPLATE[TEMPLATE.index('<style>'):TEMPLATE.index('</style>')]
        for selector in ('.DETECTED', '.MITIGATED', '.INFO', '.UNAVAILABLE', '.tag.MEASURED', '.tag.ESTIMATE', '.rank', '.ranked', '.muted'):
            self.assertIn(selector, style, selector)


class EmbeddingTests(unittest.TestCase):
    def test_round_trip(self):
        report = dict(kind='optimize', note='é “quoted” \\ back\nslash', nested=dict(values=[1, 2.5, None, True], text="it's"),
                      optimizations=optimizer.optimize({}))
        html = dashboard.render(report)
        self.assertEqual(embedded(html), dict(report, detectors=[]))
        self.assertNotIn('__REPORT__', html)
        self.assertTrue(html.startswith('<!doctype html>'))

    def test_markup_in_data_cannot_close_the_script(self):
        hostile = '</script><script>alert(1)</script><!-- <img src=x onerror=alert(2)>'
        report = dict(detectors=[dict(id='x', title=hostile)], monitoring=dict(node=dict(label=hostile)))
        html = dashboard.render(report)
        self.assertEqual(html.count('</script>'), 1)
        self.assertEqual(html.count('<script>'), 1)
        self.assertNotIn('<img', html)
        self.assertNotIn('<!--', html)
        self.assertEqual(embedded(html)['detectors'][0]['title'], hostile)
        script = html[html.index('<script>') + len('<script>'):html.index('</script>')]
        self.assertNotIn('<', json.dumps(embedded(html)).replace('<', r'\u003c'))
        self.assertIn(r'\u003c/script>', script)

    def test_tensor_table_is_dropped_without_mutating_the_report(self):
        weights = dict(tensors={'a.weight': dict(shape=[1])}, layers=[dict(layer_idx=0)], runtime_bytes=5)
        report = dict(weights=weights, detectors=[dict(id='kept')])
        data = embedded(dashboard.render(report))
        self.assertEqual(data['weights'], dict(layers=[dict(layer_idx=0)], runtime_bytes=5))
        self.assertEqual(data['detectors'], [dict(id='kept')])
        self.assertIn('tensors', report['weights'])
        self.assertNotIn('weights', embedded(dashboard.render({})))

    def test_non_finite_numbers_are_rejected(self):
        for value in (float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                dashboard.render(dict(trace=dict(busy_pct=value)))

    def test_cli_pages_embed_the_written_report(self):
        for name, (report, html) in REPORTS.items():
            with self.subTest(flow=name):
                data = embedded(html)
                expected = dict(report, detectors=report.get('detectors', []))
                if 'weights' in expected:
                    expected['weights'] = {k: v for k, v in report['weights'].items() if k != 'tensors'}
                self.assertEqual(data, expected)
                self.assertEqual(data['optimizations']['findings'], report['optimizations']['findings'])
                self.assertEqual(html.count('</script>'), 1)
                self.assertLess(len(html), 2_500_000)


@unittest.skipUnless(support.js_engine(), 'no JavaScript engine (node or gjs) installed')
class ScriptTests(unittest.TestCase):
    """Run the embedded script: every tab is opened and every button, slider and sortable header is exercised once."""

    @classmethod
    def setUpClass(cls):
        cls.tabs = {name: support.run_dashboard(html, WORK) for name, (_, html) in REPORTS.items()}

    def assert_clean(self, tabs):
        for name, html in tabs.items():
            self.assertTrue(html.strip(), name)
            for token in BROKEN:
                self.assertNotIn(token, html, f'{token} in tab {name}')

    def test_tab_order_per_report_kind(self):
        legacy = ['Optimization Detectors', 'PDL & kernels', 'CPU & gaps', 'Weight map', 'Unified memory', 'Cold load']
        self.assertEqual(list(self.tabs['analyze']), ['Overview', 'Ranked optimizations', *legacy, 'Spark A / B'])
        self.assertEqual(list(self.tabs['plain']), ['Overview', 'Ranked optimizations', *legacy])
        self.assertEqual(list(self.tabs['live']), ['Overview', 'Ranked optimizations', *[x.replace('Weight map', 'Protection Lab') for x in legacy]])
        self.assertEqual(list(self.tabs['compare']), ['Spark A / B', 'Ranked optimizations'])
        self.assertEqual(list(self.tabs['optimize']), ['Ranked optimizations', 'Serving telemetry'])
        # A trace without startup and memory sections cannot feed the trace tabs: only the ranking is shown.
        self.assertEqual(list(self.tabs['optimize_trace']), ['Ranked optimizations'])
        # A scan with every input has no legacy detector rows, so that one tab is left out.
        self.assertEqual(list(self.tabs['optimize_full']), ['Overview', 'Ranked optimizations', *legacy[1:], 'Serving telemetry'])

    def test_no_broken_values_in_any_tab(self):
        for name, tabs in self.tabs.items():
            with self.subTest(flow=name):
                self.assert_clean(tabs)

    def test_ranked_tab_lists_every_finding_with_rank_and_tags(self):
        for name in ('analyze', 'plain', 'optimize', 'optimize_trace', 'optimize_full', 'compare'):
            report, _ = REPORTS[name]
            html = self.tabs[name]['Ranked optimizations']
            opt = report['optimizations']
            with self.subTest(flow=name):
                for f in opt['findings'] + (opt.get('peer') or {}).get('findings', []):
                    self.assertIn(f'<span class=rank>#{f["priority_rank"]}</span>', html)
                    self.assertIn(f'· {f["id"]}', html)
                    self.assertIn(f'confidence {f["confidence"]}', html)
                kinds = {f['impact']['kind'] for f in opt['findings']}
                for kind, tag in (('measured', 'MEASURED'), ('estimate', 'ESTIMATE')):
                    if kind in kinds:
                        self.assertIn(f'<span class="pill tag {tag}">{tag}</span> ', html)
                self.assertNotIn('[ESTIMATE]', html)            # the bracket prefix is rendered as a pill
                self.assertNotIn('[MEASURED]', html)
                for state in ('ALL', 'DETECTED', 'MITIGATED', 'INFO', 'UNAVAILABLE'):
                    self.assertIn(f'>{state} · ', html)
                self.assertIn('<details><summary>Evidence</summary>', html)
                self.assertIn('273 GB/s unified memory', html)

    def test_filter_chips_narrow_the_list(self):
        report, _ = REPORTS['optimize_trace']
        html = self.tabs['optimize_trace']['Ranked optimizations']
        counts = {s: sum(f['status'] == s for f in report['optimizations']['findings']) for s in ('DETECTED', 'MITIGATED', 'INFO', 'UNAVAILABLE')}
        for state, n in counts.items():
            self.assertIn(f'">{state} · {n}</button>', html)
        self.assertIn(f'">ALL · {len(report["optimizations"]["findings"])}</button>', html)
        self.assertEqual(html.count('<button class="on">'), 6)                 # initial view plus one re-render per chip
        empty = [s for s, n in counts.items() if not n]
        self.assertEqual(html.count('No findings with this status.'), len(empty))

    def test_recommendations_and_evidence_visuals(self):
        report, _ = REPORTS['optimize_full']
        html = self.tabs['optimize_full']['Ranked optimizations']
        by_id = {f['id']: f for f in report['optimizations']['findings']}
        for f in by_id.values():
            if f['status'] == 'DETECTED':
                self.assertIn('<li>' + f['recommendations'][0].replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;') + '</li>', html)
        self.assertIn('Bytes per decode step', html)
        self.assertIn('Host RAM headroom', html)
        self.assertIn('Kernel launches', html)
        self.assertIn('Modeled speedup by draft depth', html)
        self.assertIn('Hottest experts', html)
        self.assertIn('Router top-k', html)
        self.assertIn('ROI score of the detected findings', html)

    def test_peer_node_section(self):
        for name in ('compare', 'analyze'):
            html = self.tabs[name]['Ranked optimizations']
            self.assertIn('Spark A (W25 v3)', html)
            self.assertIn('Spark B (MXFP4) · peer node', html)
        self.assertNotIn('peer node', self.tabs['optimize']['Ranked optimizations'])

    def test_measured_only_note(self):
        report, _ = REPORTS['live']
        html = self.tabs['live']['Ranked optimizations']
        self.assertIn(f"Measured-only view: {len(report['optimizations']['dropped_estimates'])} model estimates were dropped.", html)
        self.assertNotIn('pill tag ESTIMATE">ESTIMATE</span> <', html)
        self.assertNotIn('Measured-only view', self.tabs['plain']['Ranked optimizations'])
        self.assertIn('Live capture', self.tabs['live']['Overview'])

    def test_protection_lab_with_and_without_a_local_audit(self):
        self.assertIn('No audit loaded', self.tabs['live']['Protection Lab'])
        lab = self.tabs['live_lab']['Protection Lab']
        self.assertIn('Deployable budgets', lab)
        self.assertIn('Best deployable', lab)
        self.assertIn('Production observed', lab)
        self.assertIn('Layer ranking · output NMSE per GB', lab)
        self.assertNotIn('No audit loaded', lab)

    def test_legacy_cards_show_rank_and_confidence(self):
        report, _ = REPORTS['plain']
        html = self.tabs['plain']['Optimization Detectors']
        for d in report['detectors']:
            self.assertIn(f"rank #{d['priority_rank']}", html)
            self.assertIn(d['title'], html)
        self.assertIn('confidence', html)

    def test_telemetry_tab_states(self):
        self.assertIn('Not exposed on this node', self.tabs['compare']['Spark A / B'])       # the peer exposes no MoE router metrics
        self.assertIn('Spark B (MXFP4)', self.tabs['compare']['Spark A / B'])
        self.assertIn('Spark A (W25 v3)', self.tabs['optimize']['Serving telemetry'])

    def test_markup_in_findings_is_escaped(self):
        node = mon.local_summary(support.Scenario().snapshots(), 'spark-a', '<b onclick=x>Node</b>')
        report = dict(kind='optimize', monitoring=dict(node=node, ab=None))
        report['optimizations'] = optimizer.optimize(report)
        first = report['optimizations']['findings'][0]
        first.update(title='<img src=x onerror=alert(1)>', summary='a < b && c > d', recommendations=['use <script>'], flags=['<FLAG>'],
                     estimated_impact='[ESTIMATE] <i>big</i>', evidence=dict(first['evidence'], note='<u>raw</u>', rows=[dict(k='<s>')]))
        tabs = support.run_dashboard(dashboard.render(report), WORK)
        html = tabs['Ranked optimizations']
        for raw in ('<img', '<script>', '<FLAG>', '<i>big', '<u>raw', '<s>', '<b onclick'):
            self.assertNotIn(raw, html, raw)
        for safe in ('&lt;img src=x onerror=alert(1)&gt;', 'a &lt; b &amp;&amp; c &gt; d', 'use &lt;script&gt;', '&lt;FLAG&gt;', '&lt;i&gt;big&lt;/i&gt;',
                     '&lt;b onclick=x&gt;Node&lt;/b&gt;'):
            self.assertIn(safe, html, safe)
        self.assert_clean(tabs)

    def test_partial_and_empty_reports(self):
        self.assertEqual(support.run_dashboard(dashboard.render({}), WORK), {})
        only = dict(optimizations=optimizer.optimize({}))
        tabs = support.run_dashboard(dashboard.render(only), WORK)
        self.assertEqual(list(tabs), ['Ranked optimizations'])
        self.assertIn('This report', tabs['Ranked optimizations'])
        self.assert_clean(tabs)
        idle = mon.empty_summary('spark-a', 'Idle node', 'No --prom-url, snapshot or telemetry supplied')
        report = dict(kind='ab_compare', monitoring=dict(node=idle, ab=mon.compare(idle, dict(idle, label='Idle peer'))))
        report['optimizations'] = optimizer.optimize(report)
        tabs = support.run_dashboard(dashboard.render(report), WORK)
        self.assertEqual(list(tabs), ['Spark A / B', 'Ranked optimizations'])
        self.assert_clean(tabs)

    def test_report_without_ranking_still_renders(self):
        report, _ = REPORTS['plain']
        old = {k: v for k, v in report.items() if k != 'optimizations'}
        old['detectors'] = [{k: v for k, v in d.items() if k not in ('priority_rank', 'roi_score', 'confidence', 'detector', 'impact_basis',
                                                                    'recommendations')} for d in report['detectors']]
        tabs = support.run_dashboard(dashboard.render(old), WORK)
        self.assertNotIn('Ranked optimizations', tabs)
        self.assertIn('Optimization Detectors', tabs)
        self.assert_clean(tabs)


class RunnerTests(unittest.TestCase):
    def test_runner_reports_script_errors(self):
        if not support.js_engine():
            self.skipTest('no JavaScript engine (node or gjs) installed')
        broken = '<script>const b=document.createElement("button");document.querySelector("nav").append(b);b.textContent="x";b.onclick=()=>{throw new Error("boom")}</script>'
        with self.assertRaises(AssertionError) as caught:
            support.run_dashboard(broken, WORK)
        self.assertIn('boom', str(caught.exception))

    def test_runner_without_engine_returns_none(self):
        with mock.patch.object(support.shutil, 'which', return_value=None):
            self.assertIsNone(support.js_engine())
            self.assertIsNone(support.run_dashboard('<script></script>', WORK))


if __name__ == '__main__':
    unittest.main()
