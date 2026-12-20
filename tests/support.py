"""Shared fixtures for the test suite: a sparse model directory, synthetic traces, node summaries and a
dashboard runner that executes the embedded script against a DOM stub when a JS engine is installed."""
import contextlib
import io
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / 'samples/nemochonk-8k-prefill'
PATTERN = 'M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-'
PARAMS = dict(hybrid_layer_pattern=PATTERN, dim=3072, vocab_size=262144, n_heads=32, n_kv_heads=8, head_dim=128,
              dsa=dict(head_dim=128), residual=dict(wide_residual=dict(num_residuals=4)),
              moe=dict(num_experts=512, num_experts_per_tok=10, expert_hidden_dim=4096, expert_latent_dim=768),
              gdp=dict(n_qk_heads=16, qk_head_dim=128, n_v_heads=32, v_head_dim=128, num_householder=1))


def scratch():
    """Temporary directory inside the repository (git-ignored, removed by the caller's cleanup)."""
    return tempfile.TemporaryDirectory(dir=ROOT, prefix='tmp-test-')


def write_shard(folder, tensors, name='consolidated-001.safetensors', params=PARAMS):
    """Sparse safetensors shard plus index: real header and offsets, no weight data on disk."""
    folder = Path(folder)
    header, offset = {}, 0
    for key, (shape, dtype, size) in tensors.items():
        header[key] = dict(shape=list(shape), dtype=dtype, data_offsets=[offset, offset + size])
        offset += size
    data = json.dumps(header).encode()
    with (folder / name).open('wb') as stream:
        stream.write(struct.pack('<Q', len(data)) + data)
        stream.truncate(8 + len(data) + offset)
    (folder / 'params.json').write_text(json.dumps(params))
    (folder / 'consolidated.safetensors.index.json').write_text(json.dumps(
        dict(metadata=dict(total_size=offset), weight_map={k: name for k in header})))
    return folder


def make_model(folder, extra=None):
    """The sparse NemoChonk-shaped checkpoint used across the suite: 28 MoE layers and a BF16 LM head."""
    tensors = {f'layers.{i - 1}.mlp.experts.weight': ((512, 4096, 768), 'U8', 512 * 4096 * 768)
               for i, kind in enumerate(PATTERN) if kind == 'E'}
    tensors['output.weight'] = ((262144, 3072), 'BF16', 2 * 262144 * 3072)
    tensors.update(extra or {})
    return write_shard(folder, tensors)


def sample_trace(path):
    """The bundled 8K prefill sample expanded to a Chrome trace."""
    with (SAMPLE / 'events.jsonl').open() as stream:
        names = json.loads(next(stream))
        events = [dict(ph='X', name=names[i], cat=cat, ts=ts, dur=dur, pid=pid, tid=tid, args=dict(correlation=corr, grid=grid))
                  for i, cat, ts, dur, pid, tid, corr, grid in map(json.loads, stream)]
    Path(path).write_text(json.dumps(dict(traceEvents=events)))
    return Path(path)


def event(name, cat, ts, dur, correlation=None, tid=1, **args):
    if correlation is not None:
        args['correlation'] = correlation
    return dict(ph='X', name=name, cat=cat, ts=ts, dur=dur, pid=1, tid=tid, args=args)


def decode_trace(path, graph=True, eager=4, sync=True, kernels=24, step_us=400, replays=1):
    """Synthetic decode steps: CUDA graph replays (or eager launches), optional eager stragglers and a sync stall."""
    events, ts, corr = [], 1000, 100
    for _ in range(replays):
        corr += 1
        if graph:
            events.append(event('cudaGraphLaunch', 'cuda_runtime', ts - 30, 20, corr))
            for i in range(kernels):
                events.append(event(f'graph_kernel_{i % 3}(int)', 'kernel', ts, 12, corr))
                ts += 14
        else:
            for i in range(kernels):
                corr += 1
                events.append(event('cudaLaunchKernel', 'cuda_runtime', ts - 9, 6, corr))
                events.append(event(f'eager_kernel_{i % 3}(int)', 'kernel', ts, 6, corr))
                ts += 30
        for i in range(eager):
            corr += 1
            ts += 40
            events.append(event('cudaLaunchKernel', 'cuda_runtime', ts - 25, 20, corr))
            events.append(event('straggler_gather(float)', 'kernel', ts, 5, corr))
        ts += 60
    if sync:
        events.append(event('cudaStreamSynchronize', 'cuda_runtime', ts + 10, step_us))
        corr += 1
        events.append(event('cudaLaunchKernel', 'cuda_runtime', ts + step_us + 12, 4, corr))
        events.append(event('final_sample(int)', 'kernel', ts + step_us + 20, 8, corr))
    Path(path).write_text(json.dumps(dict(traceEvents=events)))
    return Path(path)


def run_cli(*argv):
    """Run the CLI in-process. Returns (stdout, stderr, exit code)."""
    from spark_profiler import cli
    out, err, code = io.StringIO(), io.StringIO(), 0
    with mock.patch.object(sys, 'argv', ['spark-prof']), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            cli.main([str(a) for a in argv])
        except SystemExit as e:
            code = e.code
    return out.getvalue(), err.getvalue(), code


def cumulative(values):
    out, total = [], 0
    for v in values:
        total += v
        out.append(total)
    return out


# ---------------------------------------------------------------- dashboard runner

DOM_STUB = r'''
var __html = [], __made = [];
function __el(tag) {
  var el = {tag: tag, kids: [], className: '', value: '1', style: {}, onclick: null, oninput: null, _text: '', _inner: '', _q: {}};
  el.insertAdjacentHTML = function (pos, h) { __html.push(String(h)); el._last = null; };
  el.replaceChildren = function () { el.kids = []; el._q = {}; el._last = null; };
  el.append = function (child) { el.kids.push(child); };
  el.querySelector = function (sel) { return el._q[sel] || (el._q[sel] = __el(sel)); };
  el.querySelectorAll = function (sel) { return [el.querySelector(sel + ':0'), el.querySelector(sel + ':1')]; };
  el.click = function () { if (el.onclick) el.onclick(); };
  Object.defineProperty(el, 'lastElementChild', {get: function () { return el._last || (el._last = __el('last')); }});
  Object.defineProperty(el, 'firstChild', {get: function () { return el.kids[0] || null; }});
  Object.defineProperty(el, 'children', {get: function () { return el.kids; }});
  Object.defineProperty(el, 'innerHTML', {get: function () { return el._inner; }, set: function (h) { el._inner = String(h); __html.push(String(h)); }});
  Object.defineProperty(el, 'textContent', {get: function () { return el._text; }, set: function (h) { el._text = String(h); if (tag !== 'button') __html.push(String(h)); }});
  __made.push(el);
  return el;
}
var __main = __el('main'), __nav = __el('nav');
var document = {querySelector: function (sel) { return sel === 'nav' ? __nav : __main; }, createElement: __el};
'''

DOM_DRIVER = r'''
;(function () {
  var emit = typeof print === 'function' ? print : console.log, tabs = [];
  try {
    __nav.kids.forEach(function (button) {
      __html.length = 0; __made.length = 0;
      button.click();
      // One level of interaction: sort headers, filter chips, sliders and toggles created by this tab.
      __made.slice().forEach(function (el) { if (el.onclick) el.onclick(); if (el.oninput) el.oninput(); });
      tabs.push({name: button.textContent, html: __html.join('\n')});
    });
    emit(JSON.stringify({tabs: tabs}));
  } catch (e) {
    emit(JSON.stringify({error: String(e), stack: String(e && e.stack), tabs: tabs}));
  }
})();
'''


def js_engine():
    for name in ('node', 'gjs'):
        path = shutil.which(name)
        if path:
            return path
    return None


def run_dashboard(html, folder):
    """Execute the dashboard script of a rendered report. Returns {tab name: html written by that tab}.

    Raises ``AssertionError`` with the JS error when the script throws; returns None without a JS engine.
    """
    engine = js_engine()
    if not engine:
        return None
    script = re.search(r'<script>(.*)</script>', html, re.S)[1]
    source = Path(folder) / 'dashboard-run.js'
    source.write_text(DOM_STUB + script + DOM_DRIVER)
    done = subprocess.run([engine, str(source)], capture_output=True, text=True, timeout=120)
    lines = [line for line in done.stdout.splitlines() if line.startswith('{')]
    if not lines:
        raise AssertionError(f'dashboard script produced no output: {done.stderr[-2000:]}')
    result = json.loads(lines[-1])
    if 'error' in result:
        raise AssertionError(f"dashboard script failed in tab {len(result['tabs']) + 1}: {result['error']}\n{result['stack']}")
    return {tab['name']: tab['html'] for tab in result['tabs']}


# ---------------------------------------------------------------- serving scenario: one source, two transports

INF = float('inf')
STEP, START = 30, 1_700_000_000
LATENCY_LE = (0.05, 0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, INF)
TOKENS_LE = (100.0, 1000.0, 2000.0, 5000.0, 10000.0, 50000.0, INF)
ITERATION_LE = (1.0, 8.0, 64.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, INF)
TPOT_LE = (0.005, 0.01, 0.02, 0.05, 0.1, INF)


class Scenario:
    """Synthetic vLLM-style serving window, exposed as offline snapshots or behind a mocked Prometheus API.

    ``running`` is the concurrency per 30 s step. ``step_ms`` and ``acceptance`` map concurrency to the engine
    step time and the per-position MTP acceptance. ``prompts`` maps a step index to ``[(computed tokens, prefill s)]``.
    """

    def __init__(self, running=(0, 1, 1, 1, 4, 4, 4, 8, 8, 8, 0, 1), step_ms=None, acceptance=None, prompts=None,
                 family='vllm', target='spark-a', mem_total_gib=121.625, mem_available_gib=60.0, kv_pool_gib=12,
                 kv_tokens=2057607, kv_usage=0.03, prefix_hit=0.75, moe=None, expert_tokens=None, chunk=2048,
                 oom_kills=0, preemptions=0, waiting=0, reset_at=None, per_position=True, rounds_counter=True,
                 timing=True, capture_free=True):
        self.target, self.family, self.steps = target, family, len(running)
        self.ts = [START + i * STEP for i in range(self.steps)]
        step_ms = step_ms or (lambda r: 20.0 if r < 2 else 26.0 if r < 6 else 40.0)
        acceptance = acceptance or (lambda r: (0.65, 0.41))
        prompts = prompts if prompts is not None else {i: [(200, 0.06)] * 2 for i, r in enumerate(running) if r}
        f = family
        inc = {}                      # counter name -> per-step increments
        hist = {}                     # histogram name -> per-step {le: increment}
        positions = {}

        def add(name, i, value):
            inc.setdefault(name, [0.0] * self.steps)[i] += value

        def observe(name, les, i, value, n=1.0):
            row = hist.setdefault(name, {}).setdefault(i, dict.fromkeys(les, 0.0))
            for le in les:
                if value <= le:
                    row[le] += n
            add(name[:-len('_bucket')] + '_sum', i, value * n)
            add(name[:-len('_bucket')] + '_count', i, n)

        for i, r in enumerate(running):
            if not r:
                continue
            tau = step_ms(r) / 1000
            rounds = r * STEP / tau
            rates = acceptance(r)
            accepted = sum(rates) * rounds
            add(f'{f}:spec_decode_num_draft_tokens_total', i, len(rates) * rounds)
            add(f'{f}:spec_decode_num_accepted_tokens_total', i, accepted)
            if rounds_counter:
                add(f'{f}:spec_decode_num_drafts_total', i, rounds)
            for j, rate in enumerate(rates):
                positions.setdefault(str(j), [0.0] * self.steps)[i] += rate * rounds
            add(f'{f}:generation_tokens_total', i, rounds + accepted)
            if timing:
                add(f'{f}:inter_token_latency_seconds_sum', i, rounds * tau)
                add(f'{f}:inter_token_latency_seconds_count', i, rounds)
            add(f'{f}:request_inference_time_seconds_sum', i, r * STEP)
            observe(f'{f}:iteration_tokens_total_bucket', ITERATION_LE, i, r, rounds / r)
            for tokens, seconds in prompts.get(i, ()):
                observe(f'{f}:request_prefill_time_seconds_bucket', LATENCY_LE, i, seconds)
                observe(f'{f}:request_prefill_kv_computed_tokens_bucket', TOKENS_LE, i, tokens)
                observe(f'{f}:request_prompt_tokens_bucket', TOKENS_LE, i, tokens / (1 - prefix_hit) if prefix_hit < 1 else tokens)
                observe(f'{f}:time_to_first_token_seconds_bucket', LATENCY_LE, i, seconds + 0.02)
                observe(f'{f}:request_time_per_output_token_seconds_bucket', TPOT_LE, i, tau / (1 + sum(rates)))
                add(f'{f}:request_decode_time_seconds_sum', i, 5.0)
                add(f'{f}:request_decode_time_seconds_count', i, 1)
                add(f'{f}:request_queue_time_seconds_sum', i, 0.004)
                add(f'{f}:request_queue_time_seconds_count', i, 1)
                add(f'{f}:prompt_tokens_total', i, tokens / (1 - prefix_hit) if prefix_hit < 1 else tokens)
                add(f'{f}:prompt_tokens_cached_total', i, tokens / (1 - prefix_hit) - tokens if prefix_hit < 1 else 0)
                add(f'{f}:prefix_cache_queries_total', i, 100)
                add(f'{f}:prefix_cache_hits_total', i, 100 * prefix_hit)
                left = tokens
                while left > 0:
                    observe(f'{f}:iteration_tokens_total_bucket', ITERATION_LE, i, min(left, chunk))
                    left -= chunk
        add(f'{f}:num_preemptions_total', self.steps - 1, preemptions)
        gib = 2**30
        available = list(mem_available_gib) if isinstance(mem_available_gib, (list, tuple)) else [mem_available_gib] * self.steps
        self.scalars = {name: cumulative(values) for name, values in inc.items()}
        if reset_at is not None:    # server restart: every counter starts again from zero
            for name, values in self.scalars.items():
                base = values[reset_at - 1]
                self.scalars[name] = values[:reset_at] + [v - base for v in values[reset_at:]]
        self.scalars.update({
            f'{f}:num_requests_running': list(running), f'{f}:num_requests_waiting': [waiting if r else 0 for r in running],
            f'{f}:kv_cache_usage_perc': [kv_usage if r else 0 for r in running],
            'node_memory_MemAvailable_bytes': [v * gib for v in available], 'node_memory_MemTotal_bytes': [mem_total_gib * gib] * self.steps,
            'node_memory_Cached_bytes': [20 * gib] * self.steps, 'node_memory_SwapTotal_bytes': [0.0] * self.steps,
            'node_memory_SwapFree_bytes': [0.0] * self.steps, 'node_vmstat_oom_kill': [3.0] * (self.steps - 1) + [3.0 + oom_kills],
            'spark_inference_container_restart_count': [1.0] * self.steps, 'spark_inference_container_oom_killed': [0.0] * self.steps,
            'spark_gpu_utilization_ratio': [0.9 if r else 0.0 for r in running], 'spark_gpu_power_watts': [140.0] * self.steps})
        if capture_free:
            self.scalars['node_memory_MemFree_bytes'] = [v * gib - 10 * gib for v in available]
        self.hists = {name: {i: {le: sum(rows.get(j, {}).get(le, 0.0) for j in range(i + 1)) for le in next(iter(rows.values()))}
                             for i in range(self.steps)} for name, rows in hist.items()}
        self.series = {}
        if per_position and positions:
            self.series[f'{f}:spec_decode_num_accepted_tokens_per_pos_total'] = (('position',), {(k,): cumulative(v) for k, v in positions.items()})
        self.info = {f'{f}:cache_config_info': dict(kv_cache_memory_bytes=str(kv_pool_gib * gib), kv_cache_size_tokens=str(kv_tokens),
                                                    kv_cache_max_concurrency='3.92', enable_prefix_caching='True', block_size='16',
                                                    num_gpu_blocks='128600', cache_dtype='auto', gpu_memory_utilization='None')}
        if moe:
            busy = [r > 0 for r in running]
            self.scalars[f'{f}:moe_active_k'] = [moe.get('active_k', 6.5) if b else moe.get('nominal_k', 10) for b in busy]
            self.scalars[f'{f}:moe_distinct_experts_per_step'] = [moe.get('distinct', 44) + r for r in running]
            self.scalars[f'{f}:moe_nominal_k'] = [moe.get('nominal_k', 10)] * self.steps
        if expert_tokens:
            self.series[f'{f}:moe_expert_tokens_total'] = (('layer', 'expert'), {
                key: [value * (i + 1) for i in range(self.steps)] for key, value in expert_tokens.items()})

    # -- offline snapshots (what `capture --mode sample` writes)
    def snapshots(self):
        out = []
        for i, ts in enumerate(self.ts):
            metrics = {name: values[i] for name, values in self.scalars.items()}
            for name, rows in self.hists.items():
                metrics[name] = {'inf' if le == INF else str(le): v for le, v in rows[i].items()}
            for name, (_, rows) in self.series.items():
                metrics[name] = sum(v[i] for v in rows.values())
                metrics[name + '|series'] = {'/'.join(key): v[i] for key, v in rows.items()}
            for name, labels in self.info.items():
                metrics[name] = 1.0
                metrics[name + '|labels'] = labels
            out.append(dict(kind='snapshot', ts=float(ts), metrics=metrics))
        return out

    def exposition(self, i):
        """Prometheus text exposition of step ``i`` (what a /metrics scrape returns)."""
        lines = [f'{name}{{engine="0"}} {values[i]}' for name, values in self.scalars.items()]
        for name, rows in self.hists.items():
            lines += [f'{name}{{le="{"+Inf" if le == INF else le}"}} {v}' for le, v in rows[i].items()]
        for name, (by, rows) in self.series.items():
            lines += ['%s{%s} %s' % (name, ','.join(f'{k}="{x}"' for k, x in zip(by, key)), v[i]) for key, v in rows.items()]
        for name, labels in self.info.items():
            lines.append('%s{%s} 1.0' % (name, ','.join(f'{k}="{v}"' for k, v in labels.items())))
        return '\n'.join(['# HELP ignored comment', 'unrelated_metric 5', 'vllm:broken_value{le="x"} abc'] + lines) + '\n'

    # -- Prometheus HTTP API answers
    def names(self, target):
        if target != self.target:
            return []
        return sorted(set(self.scalars) | set(self.hists) | set(self.series) | set(self.info))

    def range(self, expr, end=None):
        name, target = re.search(r'([a-zA-Z_:][a-zA-Z0-9_:]*)\{target="([^"]+)"\}', expr).groups()
        if target != self.target:
            return []
        points = lambda values: [[t, str(v)] for t, v in zip(self.ts, values)]
        by = re.match(r'sum by \(([^)]*)\)', expr)
        if by and by[1] != 'le':
            labels, rows = self.series.get(name, ((), {}))
            if tuple(by[1].split(',')) != labels:
                return []
            value = (lambda v: v[-1] - v[0]) if 'increase(' in expr else (lambda v: sum(v) / len(v))
            return [dict(metric=dict(zip(labels, key)), values=[[end or self.ts[-1], str(value(v))]]) for key, v in rows.items()]
        if name in self.hists:
            les = list(next(iter(self.hists[name].values())))
            return [dict(metric=dict(le='+Inf' if le == INF else str(le)),
                         values=points([self.hists[name][i][le] for i in range(self.steps)])) for le in les]
        if name in self.info:
            return [dict(metric=dict(self.info[name], __name__=name), values=points([1.0] * self.steps))]
        if name in self.series:
            return [dict(metric={}, values=points([sum(v[i] for v in self.series[name][1].values()) for i in range(self.steps)]))]
        if name in self.scalars:
            return [dict(metric={}, values=points(self.scalars[name]))]
        return []

    @property
    def window(self):
        return dict(window=f'{STEP * (self.steps - 1)}s', step=f'{STEP}s', end=START + STEP * (self.steps - 1))


@contextlib.contextmanager
def mocked_prometheus(*scenarios, fail=None):
    """Patch the opener used by monitoring.Prometheus. No socket is opened; every request must be a GET.

    ``fail`` maps a substring of the PromQL expression to an exception raised for matching queries.
    """
    import urllib.parse
    import urllib.request
    calls = []

    def fake_open(self, request, data=None, timeout=None):
        assert request.get_method() == 'GET' and data is None and request.data is None, 'Prometheus access must be read-only'
        url = urllib.parse.urlsplit(request.full_url)
        query = urllib.parse.parse_qs(url.query)
        calls.append((url.path, query))
        if url.path.endswith('/label/__name__/values'):
            target = re.search(r'target="([^"]+)"', query['match[]'][0])[1]
            data = sorted({n for s in scenarios for n in s.names(target)})
        elif url.path.endswith('/query_range'):
            expr = query['query'][0]
            for needle, error in (fail or {}).items():
                if needle in expr:
                    raise error
            data = dict(resultType='matrix', result=[row for s in scenarios for row in s.range(expr, float(query['end'][0]))])
        else:
            raise AssertionError(f'unexpected Prometheus path {url.path}')
        return io.BytesIO(json.dumps(dict(status='success', data=data)).encode())

    with mock.patch.object(urllib.request.OpenerDirector, 'open', fake_open):
        yield calls


# ---------------------------------------------------------------- richer checkpoint: every ledger component kind

DIM = PARAMS['dim']
RICH = {
    'layers.0.gdp.wq.weight': ((DIM, DIM), 'BF16', 2 * DIM * DIM),                         # GDP trunk -> INT4
    'layers.0.gdp.conv.weight': ((64, 64), 'BF16', 2 * 64 * 64),                           # conv stays BF16
    'layers.1.ffn.w1.weight': ((DIM, DIM), 'BF16', 2 * DIM * DIM),                         # dense -> INT4
    'layers.5.attention.wq.weight': ((DIM, DIM), 'BF16', 2 * DIM * DIM),                   # DSA attention stays BF16
    'layers.5.attention.wk.weight': ((1024, DIM), 'BF16', 2 * 1024 * DIM),                 # DSA K -> FP8
    'layers.5.attention.indexer.proj.weight': ((128, DIM), 'BF16', 2 * 128 * DIM),         # DSA indexer -> FP8
    'layers.5.mlp.shared_experts.w1.weight': ((4096, DIM), 'BF16', 2 * 4096 * DIM),        # shared experts -> INT4
    'layers.5.mlp.gate.weight': ((512, DIM), 'BF16', 2 * 512 * DIM),                       # MoE router stays BF16
    'layers.5.mlp.proj.weight': ((768, DIM), 'BF16', 2 * 768 * DIM),                       # MoE projection stays BF16
    'layers.5.mlp.experts.weight_scale': ((512, 4096, 24), 'U8', 512 * 4096 * 24),         # routed expert scales
    'mtp.block.attn.weight': ((DIM, DIM), 'BF16', 2 * DIM * DIM),                          # MTP draft block
    'mtp.head.qscale_weight': ((DIM,), 'BF16', 2 * DIM),                                   # excluded from runtime
    'vision_encoder.patch.weight': ((1024, 588), 'BF16', 2 * 1024 * 588),                  # never read in text decode
    'tok_embeddings.weight': ((262144, DIM), 'BF16', 2 * 262144 * DIM),                    # one row per token
    'norm.weight': ((DIM,), 'BF16', 2 * DIM),                                              # final
}


def rich_model(folder):
    return make_model(folder, RICH)
