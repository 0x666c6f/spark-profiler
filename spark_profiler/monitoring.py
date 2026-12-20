"""Serving telemetry: MTP acceptance by concurrency, MoE router stats, prompt-segmented TTFT,
host RAM and Spark A/B comparison.

Data sources share one summarizer:
  * Prometheus HTTP API (read-only GET ``query_range`` / label values), selected by ``target`` label.
  * ``collector`` captures: ``*.metrics`` exposition snapshots or ``telemetry.jsonl`` records.
  * Local JSON/JSONL records: request rows (prompt tokens + TTFT), MTP samples, MoE router steps.
"""
import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import memory_budget

GiB = 2**30
NOMINAL_K = 10
CONCURRENCY = ('c1', 'c4', 'c8+')
SEGMENTS = ('<1K', '1K–8K', '>8K')
FAMILIES = ('vllm', 'tensorfold')
MTP_PAIRS = (('vllm:spec_decode_num_accepted_tokens_total', 'vllm:spec_decode_num_draft_tokens_total'),
             ('tensorfold:mtp_accepted_total', 'tensorfold:mtp_drafted_total'),
             ('tensorfold:spec_decode_num_accepted_tokens_total', 'tensorfold:spec_decode_num_draft_tokens_total'))
MOE_PATTERN = re.compile(r'^(vllm|tensorfold):moe_')
WANTED = re.compile(r'^((vllm|tensorfold):(num_requests_(running|waiting)|spec_decode_.*|mtp_.*|moe_.*|'
                    r'(time_to_first_token_seconds|request_time_per_output_token_seconds|request_prompt_tokens)_(bucket|sum|count)|'
                    r'generation_tokens_total|prompt_tokens_total|kv_cache_usage_perc|'
                    r'(request_inference_time_seconds|e2e_request_latency_seconds)_sum)|'
                    r'node_memory_Mem(Available|Total)_bytes|spark_gpu_(utilization_ratio|power_watts|temperature_celsius))$')
VARIANCE_PP = 10.0  # acceptance spread across buckets that marks MTP-driven throughput variance
MIN_BUCKET_SAMPLES = 3
INF = math.inf


# ---------------------------------------------------------------- statistics

def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def num(x, digits=4):
    return round(float(x), digits) if finite(x) else None


def ratio(a, b):
    return a / b if finite(a) and finite(b) and b > 0 else None


def quantile(values, q):
    xs = sorted(v for v in values if finite(v))
    if not xs:
        return None
    pos = (len(xs) - 1) * q
    lo = math.floor(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def stdev(values):
    xs = [v for v in values if finite(v)]
    if len(xs) < 2:
        return None
    mean = sum(xs) / len(xs)
    return math.sqrt(sum((x - mean) ** 2 for x in xs) / (len(xs) - 1))


def latency_stats(values_s):
    """count / p50 / p95 / mean in milliseconds from per-request seconds."""
    xs = [v * 1000 for v in values_s if finite(v)]
    return dict(count=len(xs), p50_ms=num(quantile(xs, .5), 3), p95_ms=num(quantile(xs, .95), 3),
                mean_ms=num(sum(xs) / len(xs), 3) if xs else None)


def hist_quantile(buckets, q):
    """Prometheus-style histogram_quantile over cumulative ``{le: count}``."""
    items = sorted((float(le), c) for le, c in buckets.items())
    if not items or items[-1][1] <= 0:
        return None
    total, rank = items[-1][1], q * items[-1][1]
    prev_le = prev_c = 0.0
    for le, c in items:
        c = max(c, prev_c)
        if c >= rank and c > 0:
            if le == INF:
                return prev_le
            if c == prev_c:
                return le
            return prev_le + (le - prev_le) * (rank - prev_c) / (c - prev_c)
        prev_le, prev_c = (le if le != INF else prev_le), c
    return prev_le if total else None


def hist_stats(buckets, total_sum=None, total_count=None):
    count = max(buckets.values(), default=0)
    mean = ratio(total_sum, total_count)
    return dict(count=num(count, 1), p50_ms=num(_ms(hist_quantile(buckets, .5)), 3),
                p95_ms=num(_ms(hist_quantile(buckets, .95)), 3), mean_ms=num(_ms(mean), 3))


def _ms(x):
    return x * 1000 if finite(x) else None


def concurrency_bucket(running):
    """Bucket active-request concurrency. c1: 0<r<=1, c4: 2<=r<=5, c8+: r>=6. Fractional step averages fill the gaps (1<r<2 → c1, 5<r<6 → c4)."""
    if not finite(running) or running <= 0:
        return None
    return 'c1' if running < 2 else 'c4' if running < 6 else 'c8+'


def prompt_segment(tokens):
    if not finite(tokens) or tokens < 0:
        return None
    return '<1K' if tokens < 1024 else '1K–8K' if tokens <= 8192 else '>8K'


def segment_fractions(cumulative):
    """Split a prompt-length histogram (cumulative ``{le: n}``) into SEGMENTS by linear interpolation."""
    items = sorted((float(le), c) for le, c in cumulative.items())
    total = items[-1][1] if items else 0
    if total <= 0:
        return None
    finite_items = [(le, c) for le, c in items if le != INF]

    def below(x):
        prev_le = prev_c = 0.0
        for le, c in finite_items:
            if x <= le:
                return prev_c + (c - prev_c) * (x - prev_le) / (le - prev_le) if le > prev_le else c
            prev_le, prev_c = le, c
        return prev_c
    f1, f2 = below(1024), below(8192)
    parts = (f1 / total, max(0.0, f2 - f1) / total, max(0.0, total - f2) / total)
    return dict(zip(SEGMENTS, parts))


# ---------------------------------------------------------------- deltas

def counter_deltas(points):
    """Sorted ``{ts: cumulative}`` → ``[(ts, delta, dt)]``. Counter resets restart from the new value."""
    out = []
    items = sorted(points.items())
    for (t0, v0), (t1, v1) in zip(items, items[1:]):
        out.append((t1, v1 - v0 if v1 >= v0 else v1, t1 - t0))
    return out


def hist_deltas(points):
    """``{ts: {le: cumulative}}`` → ``{ts: {le: delta}}`` handling resets."""
    out = {}
    items = sorted(points.items())
    for (_, h0), (t1, h1) in zip(items, items[1:]):
        reset = any(h1.get(le, 0) < v for le, v in h0.items())
        out[t1] = {le: (v if reset else v - h0.get(le, 0)) for le, v in h1.items()}
    return out


def _step_of(points):
    ts = sorted(points)
    gaps = sorted(b - a for a, b in zip(ts, ts[1:]))
    return gaps[len(gaps) // 2] if gaps else None


# ---------------------------------------------------------------- Prometheus

class PromError(RuntimeError):
    pass


class Prometheus:
    """Minimal read-only Prometheus HTTP API client (GET only)."""

    def __init__(self, url, timeout=10):
        self.url = url.rstrip('/')
        self.timeout = timeout
        host = urllib.parse.urlsplit(self.url).hostname or ''
        handlers = [urllib.request.ProxyHandler({})] if host in ('127.0.0.1', 'localhost', '::1') else []
        self.opener = urllib.request.build_opener(*handlers)

    def get(self, path, params):
        query = urllib.parse.urlencode(params, doseq=True)
        request = urllib.request.Request(f'{self.url}/api/v1/{path}?{query}', method='GET',
                                         headers={'User-Agent': 'spark-profiler'})
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                body = json.load(response)
        except urllib.error.HTTPError as e:
            try:
                body = json.load(e)
            except ValueError:
                raise PromError(f'HTTP {e.code} for {path}') from None
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise PromError(f'{type(e).__name__}: {getattr(e, "reason", e)}') from None
        if body.get('status') != 'success':
            raise PromError(body.get('error', 'query failed'))
        return body['data']

    def names(self, selector, start, end):
        return set(self.get('label/__name__/values', {'match[]': selector, 'start': start, 'end': end}))

    def query_range(self, expr, start, end, step):
        data = self.get('query_range', dict(query=expr, start=start, end=end, step=step))
        return [(r['metric'], {round(float(t), 3): float(v) for t, v in r['values'] if finite(float(v))})
                for r in data.get('result', [])]


class PromSource:
    origin = 'prometheus'

    def __init__(self, prom, target, start, end, step):
        if not re.fullmatch(r'[\w.:-]+', target):
            raise ValueError(f'invalid target label {target!r}')
        self.prom, self.target, self.start, self.end, self.step = prom, target, start, end, step
        self.sel = f'target="{target}"'

    def names(self):
        return {n for n in self.prom.names('{%s}' % self.sel, self.start, self.end) if WANTED.match(n)}

    def _single(self, expr):
        rows = self.prom.query_range(expr, self.start, self.end, self.step)
        return rows[0][1] if rows else {}

    def counter(self, name):
        return self._single(f'sum({name}{{{self.sel}}})')

    def gauge(self, name, agg='sum', over='avg'):
        return self._single(f'{agg}({over}_over_time({name}{{{self.sel}}}[{int(self.step)}s]))')

    def hist(self, name):
        out = {}
        for labels, points in self.prom.query_range(f'sum by (le)({name}{{{self.sel}}})', self.start, self.end, self.step):
            le = float(labels.get('le', 'inf').replace('+Inf', 'inf'))
            for ts, v in points.items():
                out.setdefault(ts, {})[le] = v
        return out


# ---------------------------------------------------------------- exposition snapshots

SAMPLE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{(.*)\})?\s+(\S+)')
LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def parse_exposition(text, wanted=WANTED):
    """Prometheus text format → ``{name: value}`` (summed over label sets) or ``{name: {le: value}}`` for buckets."""
    out = {}
    for line in text.splitlines():
        m = SAMPLE.match(line)
        if not m or not wanted.match(m[1]):
            continue
        try:
            value = float(m[4])
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        name = m[1]
        if name.endswith('_bucket'):
            le = dict(LABEL.findall(m[3] or '')).get('le', '+Inf')
            key = 'inf' if le == '+Inf' else le
            h = out.setdefault(name, {})
            h[key] = h.get(key, 0.0) + value
        else:
            out[name] = out.get(name, 0.0) + value
    return out


def meminfo_metrics(text):
    info = {line.split(':')[0]: int(line.split()[1]) * 1024 for line in text.splitlines() if line.endswith('kB')}
    return {f'node_memory_{k}_bytes': float(info[k]) for k in ('MemAvailable', 'MemTotal') if k in info}


def snapshot_record(metrics_text, meminfo_text=None, ts=None):
    """Compact telemetry.jsonl record written by ``collector.capture``."""
    metrics = parse_exposition(metrics_text)
    if meminfo_text:
        metrics.update(meminfo_metrics(meminfo_text))
    return dict(kind='snapshot', ts=round(ts if ts is not None else time.time(), 3), metrics=metrics)


class SnapshotSource:
    origin = 'capture_snapshots'

    def __init__(self, records):
        self.records = sorted(((float(r['ts']), r['metrics']) for r in records), key=lambda r: r[0])
        self.step = _step_of({ts: 0 for ts, _ in self.records})

    def names(self):
        return {n for _, m in self.records for n in m}

    def _scalar(self, name):
        return {ts: float(m[name]) for ts, m in self.records if finite(m.get(name))}

    def counter(self, name):
        return self._scalar(name)

    def gauge(self, name, agg='sum', over='avg'):
        return self._scalar(name)

    def hist(self, name):
        return {ts: {float(le): float(v) for le, v in m[name].items()} for ts, m in self.records
                if isinstance(m.get(name), dict)}


# ---------------------------------------------------------------- feature summaries

def mtp_summary(samples, source, metric=None):
    """Acceptance overall and by concurrency bucket from ``[{running, accepted, drafted, generation?, seconds?}]``."""
    samples = [s for s in samples if finite(s.get('drafted')) and s['drafted'] > 0 and finite(s.get('accepted'))]
    if not samples:
        return dict(available=False, source=source, metric=metric,
                    reason='No speculative/MTP draft activity in the window' if metric else 'No MTP acceptance metrics found')
    buckets = {}
    unbucketed = dict(gap=0, no_concurrency=0)
    basis = {}
    for s in samples:
        if s.get('basis'):
            basis[s['basis']] = basis.get(s['basis'], 0) + 1
        key = concurrency_bucket(s.get('running')) if s.get('aligned', True) else None
        if key is None:
            unbucketed['gap' if not s.get('aligned', True) else 'no_concurrency'] += 1
            continue
        b = buckets.setdefault(key, dict(rates=[], accepted=0.0, drafted=0.0, gen=0.0, secs=0.0))
        b['rates'].append(100 * s['accepted'] / s['drafted'])
        b['accepted'] += s['accepted']
        b['drafted'] += s['drafted']
        if finite(s.get('generation')) and finite(s.get('seconds')) and s['seconds'] > 0:
            b['gen'] += s['generation']
            b['secs'] += s['seconds']
    rows = {}
    for key in CONCURRENCY:
        b = buckets.get(key)
        if not b:
            rows[key] = dict(samples=0, accepted=0, drafted=0, acceptance_pct=None, stdev_pp=None, generation_tok_s=None)
            continue
        rows[key] = dict(samples=len(b['rates']), accepted=num(b['accepted'], 1), drafted=num(b['drafted'], 1),
                         acceptance_pct=num(100 * b['accepted'] / b['drafted'], 2),
                         stdev_pp=num(stdev(b['rates']), 2),
                         generation_tok_s=num(ratio(b['gen'], b['secs']), 2))
    accepted = sum(s['accepted'] for s in samples)
    drafted = sum(s['drafted'] for s in samples)
    rated = {k: r['acceptance_pct'] for k, r in rows.items() if r['samples'] >= MIN_BUCKET_SAMPLES and r['acceptance_pct'] is not None}
    spread = max(rated.values()) - min(rated.values()) if len(rated) >= 2 else None
    flag = spread is not None and spread >= VARIANCE_PP
    if spread is None:
        verdict = f'Need ≥{MIN_BUCKET_SAMPLES} samples in two or more buckets to compare acceptance across concurrency.'
    elif flag:
        low = min(rated, key=rated.get)
        verdict = (f'Acceptance varies {spread:.1f} pp across concurrency (lowest at {low}). '
                   f'Throughput dips at {low} are consistent with MTP variance, not a kernel regression.')
    else:
        verdict = (f'Acceptance is stable across concurrency (spread {spread:.1f} pp). '
                   'Throughput dips are unlikely to come from MTP; inspect kernels and scheduling.')
    return dict(available=True, source=source, metric=metric,
                overall=dict(samples=len(samples), accepted=num(accepted, 1), drafted=num(drafted, 1),
                             acceptance_pct=num(100 * accepted / drafted, 2)),
                buckets=rows, unbucketed=sum(unbucketed.values()), unbucketed_reasons=unbucketed,
                concurrency_basis=basis or None, spread_pp=num(spread, 2),
                stdev_pp=num(stdev(list(rated.values())), 2), variance_flag=flag,
                lowest_bucket=min(rated, key=rated.get) if rated else None, interpretation=verdict)


def moe_summary(active_k, distinct=None, nominal_k=NOMINAL_K, source=None, metrics=(), reason=None):
    active = [v for v in active_k if finite(v)]
    if not active:
        return dict(available=False, source=source, nominal_k=nominal_k,
                    reason=reason or 'MoE router metrics not exposed on this node')
    nominal_k = nominal_k or NOMINAL_K
    mean = sum(active) / len(active)
    distinct = [v for v in (distinct or ()) if finite(v)]
    return dict(available=True, source=source, nominal_k=nominal_k, steps=len(active), metrics=sorted(metrics),
                active_k=dict(mean=num(mean, 3), min=num(min(active), 3), max=num(max(active), 3),
                              p95=num(quantile(active, .95), 3)),
                pruning_rate_pct=num(100 * (1 - mean / nominal_k), 2),
                distinct_experts_per_step=dict(mean=num(sum(distinct) / len(distinct), 2), max=num(max(distinct), 2),
                                               steps=len(distinct)) if distinct else None)


def ttft_from_requests(rows):
    segs = {k: [] for k in SEGMENTS}
    for r in rows:
        seg = prompt_segment(r['prompt_tokens'])
        if seg:
            segs[seg].append(r['ttft_s'])
    return dict(source='request_samples', overall=latency_stats([r['ttft_s'] for r in rows]),
                segments={k: latency_stats(v) for k, v in segs.items()},
                note='Exact per-request prompt length and TTFT.')


def ttft_from_histograms(ttft, prompt, ttft_sum, ttft_count, origin):
    """Best-effort segmentation: each step's TTFT histogram delta is split by that step's prompt-length mix."""
    td, pd = hist_deltas(ttft), hist_deltas(prompt)
    sums = {t: d for t, d, _ in counter_deltas(ttft_sum)}
    counts = {t: d for t, d, _ in counter_deltas(ttft_count)}
    overall, seg_h = {}, {k: {} for k in SEGMENTS}
    seg_sum, seg_n = dict.fromkeys(SEGMENTS, 0.0), dict.fromkeys(SEGMENTS, 0.0)
    steps = mixed = 0
    unattributed = 0.0
    for ts, h in td.items():
        n = max(h.values(), default=0)
        if n <= 0:
            continue
        steps += 1
        for le, v in h.items():
            overall[le] = overall.get(le, 0) + v
        fractions = segment_fractions(pd[ts]) if ts in pd else None
        if not fractions:
            unattributed += n
            continue
        mixed += max(fractions.values()) < .999
        for seg, f in fractions.items():
            if f <= 0:
                continue
            for le, v in h.items():
                seg_h[seg][le] = seg_h[seg].get(le, 0) + v * f
            seg_sum[seg] += sums.get(ts, 0) * f
            seg_n[seg] += counts.get(ts, 0) * f
    if not overall:
        return None
    return dict(source='prometheus_range_estimate', origin=origin,
                overall=hist_stats(overall, sum(sums.values()), sum(counts.values())),
                segments={k: hist_stats(seg_h[k], seg_sum[k], seg_n[k]) if seg_h[k] else
                          dict(count=0, p50_ms=None, p95_ms=None, mean_ms=None) for k in SEGMENTS},
                steps_with_requests=steps, mixed_steps=mixed, unattributed_requests=num(unattributed, 1),
                note='Histogram estimate. Steps mixing prompt lengths are split proportionally; prompt length is '
                     'recorded at request completion, so long generations can shift attribution by a step.')


def host_ram(total=None, available=None, min_available=None, breakdown=None, source=None):
    used = total - available if finite(total) and finite(available) else None
    row = dict(source=source, mem_total_gib=num(ratio(total, GiB), 3), mem_available_gib=num(ratio(available, GiB), 3),
               min_available_gib=num(ratio(min_available, GiB), 3), used_gib=num(ratio(used, GiB), 3), breakdown=None)
    if breakdown:
        b = dict(breakdown)
        known = [b.get(k) for k in ('weights_gib', 'kv_gib', 'scratch_gib')]
        if row['used_gib'] is not None and all(finite(k) for k in known):
            b['other_gib'] = num(max(0.0, row['used_gib'] - sum(known)), 3)
        row['breakdown'] = b
    return row


def empty_summary(node, label, reason, nominal_k=NOMINAL_K):
    return dict(node=node, label=label or node, source=None, active=False, family=None, window=None,
                concurrency=None, mtp=dict(available=False, reason=reason), moe=moe_summary([], nominal_k=nominal_k, reason=reason),
                ttft=None, tpot=None, throughput=None, kv_cache=None, host_ram=host_ram(), gpu=None, errors=[reason])


def _resolve(names, candidates):
    return next((c for c in candidates if c in names), None)


def _gauge_stats(points, scale=1.0):
    xs = [v * scale for v in points.values()]
    if not xs:
        return None
    return dict(mean=num(sum(xs) / len(xs), 3), max=num(max(xs), 3), last=num(points[max(points)] * scale, 3))


def summarize(source, node, label=None, nominal_k=NOMINAL_K, breakdown=None):
    """Node summary from a PromSource or SnapshotSource."""
    errors = []

    def safe(fn, *args, default=None):
        try:
            return fn(*args)
        except PromError as e:
            errors.append(f'{args[0] if args else fn.__name__}: {e}')
            return default if default is not None else {}

    names = safe(source.names, default=set())
    if not names and not errors:
        errors.append(f'No serving or host metrics for target {node!r} in the window')
    step = getattr(source, 'step', None) or 1
    pair = next((p for p in MTP_PAIRS if p[0] in names and p[1] in names), None)
    family = pair[0].split(':')[0] if pair else next((f for f in FAMILIES if f'{f}:num_requests_running' in names), None)
    fams = [family] + [f for f in FAMILIES if f != family] if family else list(FAMILIES)

    def pick(suffix):
        return _resolve(names, [f'{f}:{suffix}' for f in fams])

    running_name, waiting_name = pick('num_requests_running'), pick('num_requests_waiting')
    running = safe(source.gauge, running_name) if running_name else {}
    peak = safe(source.gauge, running_name, 'sum', 'max') if running_name and isinstance(source, PromSource) else running
    waiting = safe(source.gauge, waiting_name) if waiting_name else {}
    gen_name = pick('generation_tokens_total')
    gen = {t: (d, dt) for t, d, dt in counter_deltas(safe(source.counter, gen_name))} if gen_name else {}

    # 1. MTP acceptance aligned with concurrency at each step
    if pair:
        acc = {t: (d, dt) for t, d, dt in counter_deltas(safe(source.counter, pair[0]))}
        dra = {t: d for t, d, _ in counter_deltas(safe(source.counter, pair[1]))}
        busy_name = pick('request_inference_time_seconds_sum') or pick('e2e_request_latency_seconds_sum')
        little = {t: d / dt for t, d, dt in counter_deltas(safe(source.counter, busy_name)) if dt > 0} if busy_name else {}
        samples = []
        for t, (a, dt) in acc.items():
            if t not in dra:
                continue
            basis, value = next(((b, v) for b, v in (('gauge_avg', running.get(t)), ('gauge_max', peak.get(t)),
                                                      ('littles_law', little.get(t))) if finite(v) and v > 0), (None, None))
            samples.append(dict(running=value, basis=basis, accepted=a, drafted=dra[t], aligned=dt <= 1.5 * step,
                                generation=gen.get(t, (None,))[0], seconds=dt))
        mtp = mtp_summary(samples, source.origin, metric=f'{pair[0]} / {pair[1]}')
    else:
        mtp = mtp_summary([], source.origin)

    # 2. MoE router
    moe_names = sorted(n for n in names if MOE_PATTERN.match(n))
    moe = _moe_from_source(source, moe_names, running, nominal_k, safe, node)

    # 3. TTFT segmented by prompt length, TPOT
    ttft = tpot = None
    tname, pname = pick('time_to_first_token_seconds_bucket'), pick('request_prompt_tokens_bucket')
    if tname:
        base = tname[:-len('_bucket')]
        ttft = ttft_from_histograms(safe(source.hist, tname), safe(source.hist, pname) if pname else {},
                                    safe(source.counter, base + '_sum'), safe(source.counter, base + '_count'),
                                    source.origin)
    oname = pick('request_time_per_output_token_seconds_bucket')
    if oname:
        base = oname[:-len('_bucket')]
        total = {}
        for h in hist_deltas(safe(source.hist, oname)).values():
            for le, v in h.items():
                total[le] = total.get(le, 0) + v
        sums = sum(d for _, d, _ in counter_deltas(safe(source.counter, base + '_sum')))
        counts = sum(d for _, d, _ in counter_deltas(safe(source.counter, base + '_count')))
        tpot = dict(source='prometheus_range_estimate', origin=source.origin,
                    overall=hist_stats(total, sums, counts)) if total else None

    # throughput / KV / concurrency
    throughput = None
    if gen:
        span = sum(dt for _, dt in gen.values())
        busy = [(d, dt) for t, (d, dt) in gen.items() if (running.get(t) or 0) > 0]
        throughput = dict(generation_tok_s=num(ratio(sum(d for d, _ in gen.values()), span), 2),
                          busy_generation_tok_s=num(ratio(sum(d for d, _ in busy), sum(dt for _, dt in busy)), 2),
                          generated_tokens=num(sum(d for d, _ in gen.values()), 1), busy_seconds=num(sum(dt for _, dt in busy), 1))
        pt = pick('prompt_tokens_total')
        if pt:
            pdel = counter_deltas(safe(source.counter, pt))
            throughput['prompt_tok_s'] = num(ratio(sum(d for _, d, _ in pdel), sum(dt for _, _, dt in pdel)), 2)
    kv_name = pick('kv_cache_usage_perc')
    kv = _gauge_stats(safe(source.gauge, kv_name, 'avg'), 100) if kv_name else None
    kv = dict(mean_pct=kv['mean'], max_pct=kv['max'], last_pct=kv['last']) if kv else None
    concurrency = dict(running=_gauge_stats(running), waiting=_gauge_stats(waiting),
                       busy_steps=sum(v > 0 for v in running.values()), steps=len(running)) if running else None

    # 4. host RAM and GPU
    avail = safe(source.gauge, 'node_memory_MemAvailable_bytes') if 'node_memory_MemAvailable_bytes' in names else {}
    total = safe(source.gauge, 'node_memory_MemTotal_bytes') if 'node_memory_MemTotal_bytes' in names else {}
    ram = host_ram(total[max(total)] if total else None, avail[max(avail)] if avail else None,
                   min(avail.values()) if avail else None, breakdown, source.origin if avail else None)
    gpu = {}
    for key, metric, scale in (('utilization_pct', 'spark_gpu_utilization_ratio', 100),
                               ('power_w', 'spark_gpu_power_watts', 1), ('temperature_c', 'spark_gpu_temperature_celsius', 1)):
        if metric in names:
            stats = _gauge_stats(safe(source.gauge, metric, 'avg'), scale)
            if stats:
                gpu[key] = stats
    requests = ttft['overall']['count'] if ttft else 0
    active = bool(mtp.get('available') or (requests or 0) > 0 or (concurrency and concurrency['busy_steps']))
    window = (dict(start=source.start, end=source.end, step_s=source.step) if isinstance(source, PromSource) else
              dict(start=source.records[0][0], end=source.records[-1][0], step_s=num(source.step, 3)) if source.records else None)
    return dict(node=node, label=label or node, source=source.origin, active=active, family=family, window=window,
                concurrency=concurrency, mtp=mtp, moe=moe, ttft=ttft, tpot=tpot, throughput=throughput,
                kv_cache=kv, host_ram=ram, gpu=gpu or None, errors=errors)


def _moe_from_source(source, moe_names, running, nominal_k, safe, node):
    if not moe_names:
        return moe_summary([], nominal_k=nominal_k, source=source.origin,
                           reason=f'MoE router metrics not exposed on {node} (no (vllm|tensorfold):moe_* series)')
    nominal = next((n for n in moe_names if 'nominal_k' in n), None)
    if nominal:
        values = safe(source.gauge, nominal, 'max')
        nominal_k = values[max(values)] if values else nominal_k

    def series(word):
        names = [n for n in moe_names if word in n]
        s = next((n for n in names if n.endswith('_sum') and n[:-4] + '_count' in names), None)
        if s:
            sums = {t: d for t, d, _ in counter_deltas(safe(source.counter, s))}
            counts = {t: d for t, d, _ in counter_deltas(safe(source.counter, s[:-4] + '_count'))}
            return {t: sums[t] / c for t, c in counts.items() if c > 0 and t in sums}, [s, s[:-4] + '_count']
        g = next((n for n in names if not n.endswith(('_bucket', '_count', '_sum', '_total'))), None)
        return (safe(source.gauge, g, 'avg') if g else {}), [g] if g else []

    active, used_a = series('active_k')
    distinct, used_d = series('distinct_experts')
    if running and any(v > 0 for v in running.values()):
        active = {t: v for t, v in active.items() if (running.get(t) or 0) > 0} or active
        distinct = {t: v for t, v in distinct.items() if (running.get(t) or 0) > 0} or distinct
    return moe_summary(list(active.values()), list(distinct.values()), nominal_k, source.origin, used_a + used_d,
                       reason=f'MoE metrics {", ".join(moe_names)} present on {node} but no active_k samples in window')


# ---------------------------------------------------------------- local telemetry records

ALIASES = dict(
    running=('running', 'num_requests_running', 'concurrency', 'active_requests'),
    accepted=('accepted', 'accepted_tokens', 'mtp_accepted', 'num_accepted_tokens'),
    drafted=('drafted', 'draft_tokens', 'mtp_drafted', 'num_draft_tokens'),
    prompt_tokens=('prompt_tokens', 'prompt_len', 'input_tokens', 'num_prompt_tokens'),
    active_k=('active_k', 'moe_active_k'),
    distinct=('distinct_experts', 'distinct_experts_per_step', 'moe_distinct_experts'),
    nominal_k=('nominal_k',),
)


def _get(record, key):
    for alias in ALIASES[key]:
        if alias in record:
            return record[alias]
        if isinstance(record.get('usage'), dict) and alias in record['usage']:
            return record['usage'][alias]
    return None


def _seconds(record, base, *names):
    for n in (base + '_ms',):
        if finite(record.get(n)):
            return record[n] / 1000
    for n in (base + '_s', base) + names:
        if finite(record.get(n)):
            return float(record[n])
    return None


def load_records(path):
    """Records from a JSON/JSONL file, or a capture directory (telemetry.jsonl, *.jsonl, *.metrics + *.meminfo)."""
    path = Path(path)
    if path.is_dir():
        records = []
        for f in sorted(path.glob('*.jsonl')) + sorted(path.glob('*.json')):
            records += load_records(f)
        if not any(r.get('kind') == 'snapshot' for r in records):
            for f in sorted(path.glob('*.metrics')):
                mem = f.with_suffix('.meminfo')
                records.append(snapshot_record(f.read_text(errors='replace'),
                                               mem.read_text() if mem.exists() else None,
                                               int(f.stem) / 1e9 if f.stem.isdigit() else f.stat().st_mtime))
        return records
    text = path.read_text()
    if path.suffix == '.jsonl':
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return data
    for key in ('records', 'samples', 'requests', 'steps'):
        if isinstance(data.get(key), list):
            return [r for k in ('records', 'samples', 'requests', 'steps') for r in data.get(k, []) if isinstance(r, dict)]
    return [data]


def local_summary(records, node='local', label=None, nominal_k=NOMINAL_K, breakdown=None):
    """Node summary from local records. Exact request/sample records override snapshot estimates."""
    records = [r for r in records if isinstance(r, dict)]
    snapshots = [r for r in records if r.get('kind') == 'snapshot' and isinstance(r.get('metrics'), dict)]
    out = (summarize(SnapshotSource(snapshots), node, label, nominal_k, breakdown) if snapshots else
           dict(empty_summary(node, label, 'No snapshot metrics in local telemetry', nominal_k), errors=[],
                host_ram=host_ram(breakdown=breakdown)))
    out['source'] = 'local_telemetry'
    requests, mtp, active, distinct, tpot = [], [], [], [], []
    for r in records:
        if r.get('kind') == 'snapshot':
            continue
        prompt, ttft = _get(r, 'prompt_tokens'), _seconds(r, 'ttft', 'time_to_first_token')
        if finite(prompt) and finite(ttft):
            requests.append(dict(prompt_tokens=prompt, ttft_s=ttft))
        tp = _seconds(r, 'tpot', 'time_per_output_token')
        if finite(tp):
            tpot.append(tp)
        acc, dra = _get(r, 'accepted'), _get(r, 'drafted')
        if finite(acc) and finite(dra):
            mtp.append(dict(running=_get(r, 'running'), accepted=acc, drafted=dra,
                            generation=r.get('generation_tokens'), seconds=r.get('seconds')))
        k = _get(r, 'active_k')
        if isinstance(k, list):
            active += [v for v in k if finite(v)]
        elif finite(k):
            active.append(k)
        d = _get(r, 'distinct')
        if finite(d):
            distinct.append(d)
        if finite(_get(r, 'nominal_k')):
            nominal_k = _get(r, 'nominal_k')
    if requests:
        out['ttft'] = ttft_from_requests(requests)
    if tpot:
        out['tpot'] = dict(source='request_samples', overall=latency_stats(tpot))
    if mtp:
        out['mtp'] = mtp_summary(mtp, 'telemetry_samples', metric='local accepted / drafted')
    if active or distinct:
        out['moe'] = moe_summary(active, distinct, nominal_k, 'telemetry_samples', ('local active_k', 'local distinct_experts'))
    elif not out['moe'].get('available'):
        out['moe'] = moe_summary([], nominal_k=nominal_k, source='local_telemetry',
                                 reason=f'MoE router metrics not exposed on {node} (no active_k / distinct_experts records'
                                        + (' or moe_* snapshot metrics)' if snapshots else ')'))
    out['active'] = bool(out['active'] or requests or out['mtp'].get('available'))
    if not snapshots:
        out['errors'] = [] if (requests or mtp or active) else ['No usable telemetry records']
    return out


# ---------------------------------------------------------------- A/B comparison

def _dig(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d if finite(d) else None


# (group, metric, unit, path, better) — better: 'lower', 'higher' or None (context dependent)
COMPARE_ROWS = (
    [('TTFT', 'overall p50', 'ms', ('ttft', 'overall', 'p50_ms'), 'lower'),
     ('TTFT', 'overall p95', 'ms', ('ttft', 'overall', 'p95_ms'), 'lower')]
    + [('TTFT', f'{s} {q}', 'ms', ('ttft', 'segments', s, q + '_ms'), 'lower') for s in SEGMENTS for q in ('p50', 'p95')]
    + [('TPOT', 'p50', 'ms', ('tpot', 'overall', 'p50_ms'), 'lower'),
       ('TPOT', 'p95', 'ms', ('tpot', 'overall', 'p95_ms'), 'lower'),
       ('Throughput', 'generation (window mean)', 'tok/s', ('throughput', 'generation_tok_s'), 'higher'),
       ('Throughput', 'generation (busy steps)', 'tok/s', ('throughput', 'busy_generation_tok_s'), 'higher'),
       ('MTP', 'acceptance overall', '%', ('mtp', 'overall', 'acceptance_pct'), 'higher')]
    + [('MTP', f'acceptance {c}', '%', ('mtp', 'buckets', c, 'acceptance_pct'), 'higher') for c in CONCURRENCY]
    + [('MTP', 'bucket spread', 'pp', ('mtp', 'spread_pp'), 'lower'),
       ('MoE router', 'active_k mean', 'experts', ('moe', 'active_k', 'mean'), None),
       ('MoE router', 'pruning rate', '%', ('moe', 'pruning_rate_pct'), None),
       ('MoE router', 'distinct experts / step', 'experts', ('moe', 'distinct_experts_per_step', 'mean'), None),
       ('KV cache', 'usage mean', '%', ('kv_cache', 'mean_pct'), None),
       ('KV cache', 'usage max', '%', ('kv_cache', 'max_pct'), None),
       ('Host RAM', 'MemAvailable', 'GiB', ('host_ram', 'mem_available_gib'), 'higher'),
       ('Host RAM', 'MemTotal', 'GiB', ('host_ram', 'mem_total_gib'), None),
       ('Host RAM', 'used', 'GiB', ('host_ram', 'used_gib'), 'lower')])


def compare(a, b):
    rows = []
    for group, metric, unit, path, better in COMPARE_ROWS:
        va, vb = _dig(a, *path), _dig(b, *path)
        delta = va - vb if va is not None and vb is not None else None
        pct = 100 * delta / abs(vb) if delta is not None and vb else None
        winner = None
        if delta is not None and better:
            winner = 'tie' if (abs(pct) < 1 if pct is not None else delta == 0) else (
                'a' if (delta < 0) == (better == 'lower') else 'b')
        badge = ('Δ n/a' if delta is None else
                 f'Δ {pct:+.1f}%' if pct is not None else f'Δ {delta:+.3g} {unit}')
        rows.append(dict(group=group, metric=metric, unit=unit, a=va, b=vb, delta=num(delta, 4),
                         delta_pct=num(pct, 2), better=winner, badge=badge))
    moe_note = {k: n['moe'].get('reason') for k, n in (('a', a), ('b', b)) if not n['moe'].get('available')}
    return dict(a=a, b=b, rows=rows, generated_at=round(time.time(), 3),
                notes=dict(delta='Δ = (A − B) / |B|. Badge colour marks the better node where direction is unambiguous.',
                           moe_unavailable=moe_note or None,
                           inactive=[n['label'] for n in (a, b) if not n.get('active')] or None))


# ---------------------------------------------------------------- entry points

def parse_duration(text):
    m = re.fullmatch(r'(\d+(?:\.\d+)?)([smhd]?)', str(text).strip())
    if not m:
        raise ValueError(f'invalid duration {text!r} (use e.g. 30s, 5m, 1h)')
    return float(m[1]) * dict(s=1, m=60, h=3600, d=86400)[m[2] or 's']


def prom_summary(url, target, label=None, window=3600, step=30, end=None, nominal_k=NOMINAL_K, breakdown=None, timeout=10):
    end = float(end) if end is not None else time.time()
    end -= end % step
    try:
        source = PromSource(Prometheus(url, timeout), target, end - window, end, step)
    except ValueError as e:
        return empty_summary(target, label, str(e), nominal_k)
    return summarize(source, target, label, nominal_k, breakdown)


def load_snapshot(path, index=0):
    """A saved node summary, or a report.json carrying monitoring.node / monitoring.ab."""
    data = json.loads(Path(path).read_text())
    mon = data.get('monitoring', data)
    if 'mtp' in mon:
        node = mon
    elif mon.get('ab'):
        node = mon['ab']['b' if index else 'a']
    elif mon.get('node'):
        node = mon['node']
    else:
        raise ValueError(f'{path}: not a spark-profiler telemetry snapshot')
    return dict(node, source=f'snapshot:{Path(path).name}' if not str(node.get('source', '')).startswith('snapshot') else node['source'])


def load_breakdown(path):
    if not path:
        return None
    data = json.loads(Path(path).read_text())
    return memory_budget.ram_breakdown(data.get('memory', data))
