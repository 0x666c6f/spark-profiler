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
WANTED = re.compile(r'^((vllm|tensorfold):(num_requests_(running|waiting)|spec_decode_.*|mtp_.*|moe_.*|decode_rounds_total|'
                    r'(time_to_first_token_seconds|request_time_per_output_token_seconds|request_prompt_tokens|'
                    r'request_prefill_time_seconds|request_prefill_seconds|request_prefill_kv_computed_tokens|'
                    r'iteration_tokens_total)_(bucket|sum|count)|'
                    r'(request_decode_time_seconds|request_decode_seconds|request_queue_time_seconds|inter_token_latency_seconds)_(sum|count)|'
                    r'generation_tokens_total|prompt_tokens_total|prompt_tokens_cached_total|kv_cache_usage_perc|'
                    r'prefix_cache_(hits|queries)_total|(num_)?preemptions_total|cache_config_info|'
                    r'(request_inference_time_seconds|e2e_request_latency_seconds)_sum)|'
                    r'node_memory_(MemAvailable|MemTotal|MemFree|Cached|SwapTotal|SwapFree)_bytes|node_vmstat_oom_kill|'
                    r'spark_inference_container_(oom_killed|restart_count)|'
                    r'spark_gpu_(utilization_ratio|power_watts|temperature_celsius))$')
LABELED = re.compile(r'moe_.*expert|_per_pos_total$')  # series kept per label set as well as summed
SERIES_LABELS = ('layer', 'expert', 'position')
EXPERT_LOAD = re.compile(r'moe_.*expert_?(tokens|hits|load|count|select)')
VARIANCE_PP = 10.0  # acceptance spread across buckets that marks MTP-driven throughput variance
MIN_BUCKET_SAMPLES = 3
DIP = 0.05  # per-stream throughput drop versus the reference bucket that counts as a dip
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
    """``{ts: {le: cumulative}}`` → ``{ts: {le: delta}}`` handling resets.

    A bucket that first appears mid-window (a restart onto a build with another bucket layout) has no
    baseline, so it is left out of that step instead of counting its whole cumulative value as new requests.
    """
    out = {}
    items = sorted(points.items())
    for (_, h0), (t1, h1) in zip(items, items[1:]):
        reset = any(h1.get(le, 0) < v for le, v in h0.items())
        out[t1] = dict(h1) if reset else {le: v - h0[le] for le, v in h1.items() if le in h0}
    return out


def counter_resets(points):
    """Number of decreases in a cumulative series: server restarts inside the window."""
    values = [v for _, v in sorted(points.items())]
    return sum(b < a for a, b in zip(values, values[1:]))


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

    def labeled(self, name, by, counter=True):
        """``{label values joined by '/': value}``: window increase for counters, window mean for gauges."""
        window = int(max(self.end - self.start, self.step))
        fn = 'increase' if counter else 'avg_over_time'
        expr = f'sum by ({",".join(by)})({fn}({name}{{{self.sel}}}[{window}s]))'
        out = {}
        for labels, points in self.prom.query_range(expr, self.end, self.end, self.step):
            if points:
                out['/'.join(labels[k] for k in by if k in labels)] = points[max(points)]
        return out

    def labels(self, name):
        """Label set of an info-style metric (latest series in the window)."""
        rows = [r for r in self.prom.query_range(f'{name}{{{self.sel}}}', self.start, self.end, self.step) if r[1]]
        return dict(max(rows, key=lambda r: max(r[1]))[0]) if rows else {}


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
        labels = dict(LABEL.findall(m[3] or ''))
        if name.endswith('_bucket'):
            le = labels.get('le', '+Inf')
            key = 'inf' if le == '+Inf' else le
            h = out.setdefault(name, {})
            h[key] = h.get(key, 0.0) + value
            continue
        out[name] = out.get(name, 0.0) + value
        if name.endswith('_info'):
            out[name + '|labels'] = labels
        elif LABELED.search(name):
            key = '/'.join(labels[k] for k in SERIES_LABELS if k in labels)
            if key:
                series = out.setdefault(name + '|series', {})
                series[key] = series.get(key, 0.0) + value
    return out


def meminfo_metrics(text):
    info = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[2] == 'kB' and parts[1].isdigit():
            info[parts[0].rstrip(':')] = int(parts[1]) * 1024
    return {f'node_memory_{k}_bytes': float(info[k])
            for k in ('MemAvailable', 'MemTotal', 'MemFree', 'Cached', 'SwapTotal', 'SwapFree') if k in info}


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
        return {n for _, m in self.records for n in m if '|' not in n}

    def labeled(self, name, by, counter=True):
        rows = [m[name + '|series'] for _, m in self.records if isinstance(m.get(name + '|series'), dict)]
        if not rows:
            return {}
        out = {}
        for key in rows[-1]:
            values = [float(r[key]) for r in rows if finite(r.get(key))]
            if not values:
                continue
            if counter:
                # A lone snapshot has no window: report the cumulative value.
                out[key] = values[-1] - values[0] if len(values) > 1 and values[-1] >= values[0] else values[-1]
            else:
                out[key] = sum(values) / len(values)
        return out

    def labels(self, name):
        return next((dict(m[name + '|labels']) for _, m in reversed(self.records)
                     if isinstance(m.get(name + '|labels'), dict)), {})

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


def moe_summary(active_k, distinct=None, nominal_k=NOMINAL_K, source=None, metrics=(), reason=None, expert_load=None):
    active = [v for v in active_k if finite(v)]
    extra = dict(expert_load=expert_load) if expert_load else {}
    if not active:
        return dict(available=False, source=source, nominal_k=nominal_k,
                    reason=reason or 'MoE router metrics not exposed on this node', **extra)
    nominal_k = nominal_k or NOMINAL_K
    mean = sum(active) / len(active)
    distinct = [v for v in (distinct or ()) if finite(v)]
    return dict(available=True, source=source, nominal_k=nominal_k, steps=len(active), metrics=sorted(metrics),
                active_k=dict(mean=num(mean, 3), min=num(min(active), 3), max=num(max(active), 3),
                              p95=num(quantile(active, .95), 3)),
                pruning_rate_pct=num(100 * (1 - mean / nominal_k), 2),
                distinct_experts_per_step=dict(mean=num(sum(distinct) / len(distinct), 2), max=num(max(distinct), 2),
                                               steps=len(distinct)) if distinct else None, **extra)


def expert_load_stats(loads, num_experts=None, top=8):
    """Skew statistics for per-expert routing load ``{expert or layer/expert: tokens}``."""
    values = {str(k): float(v) for k, v in (loads or {}).items() if finite(v) and v >= 0}
    total = sum(values.values())
    if not values or total <= 0:
        return None
    n = max(len(values), int(num_experts or 0))
    shares = sorted((v / total for v in values.values()), reverse=True) + [0.0] * (n - len(values))
    uniform = 1 / n
    entropy = -sum(x * math.log(x) for x in shares if x > 0)
    gini = sum((2 * (i + 1) - n - 1) * x for i, x in enumerate(reversed(shares))) / n
    cv = math.sqrt(sum((x - uniform) ** 2 for x in shares) / n) / uniform
    head = max(1, math.ceil(.05 * n))
    hot = sorted(values.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
    return dict(experts=n, observed=len(values), total=num(total, 1), max_share_pct=num(100 * shares[0], 3),
                max_over_uniform=num(shares[0] / uniform, 2), top5pct_share_pct=num(100 * sum(shares[:head]), 2),
                gini=num(gini, 4), cv=num(cv, 4),
                normalized_entropy=num(entropy / math.log(n), 4) if n > 1 else 1.0,
                effective_experts=num(math.exp(entropy), 1), cold_experts=sum(x == 0 for x in shares),
                hot=[dict(expert=k, share_pct=num(100 * v / total, 3), x_uniform=num(v / total / uniform, 2)) for k, v in hot])


def speculative_summary(samples, positions=None, source=None, k_hint=None):
    """MTP efficiency from ``[{running, accepted, drafted, rounds?, generation?, seconds?}]``.

    Tokens per decode round, per-position acceptance, and for each concurrency bucket a split of the
    per-stream throughput change into an acceptance component and a step-time component.
    """
    rows = [s for s in samples if finite(s.get('drafted')) and s['drafted'] > 0 and finite(s.get('accepted'))]
    if not rows:
        return dict(available=False, source=source, reason='No speculative/MTP draft activity in the window')
    counted = [s for s in rows if finite(s.get('rounds')) and s['rounds'] > 0]
    positions = [p for p in (positions or ()) if finite(p.get('accepted'))]
    if counted:
        k, basis = sum(s['drafted'] for s in counted) / sum(s['rounds'] for s in counted), 'draft_rounds_counter'
    elif positions or k_hint:
        k, basis = (len(positions) or k_hint), 'drafted_over_k'
    else:
        k, basis = None, 'generation_minus_accepted'

    def rounds_of(s):
        if finite(s.get('rounds')) and s['rounds'] > 0:
            return s['rounds']
        if k:
            return s['drafted'] / k
        return s['generation'] - s['accepted'] if finite(s.get('generation')) and s['generation'] > s['accepted'] else None

    paired = [(s, rounds_of(s)) for s in rows]
    paired = [(s, r) for s, r in paired if r]
    rounds = sum(r for _, r in paired)
    accepted, drafted = sum(s['accepted'] for s in rows), sum(s['drafted'] for s in rows)
    per_round = 1 + sum(s['accepted'] for s, _ in paired) / rounds if rounds else None
    pos_rows, prev = [], None
    for p in sorted(positions, key=lambda p: p.get('position', 0)):
        base = p['verified'] if finite(p.get('verified')) and p['verified'] > 0 else rounds
        rate = ratio(p['accepted'], base)
        pos_rows.append(dict(position=p.get('position'), accepted=num(p['accepted'], 1), verified=num(base, 1),
                             acceptance_pct=num(100 * rate, 2) if rate is not None else None,
                             conditional_pct=num(100 * p['accepted'] / prev, 2) if prev else (num(100 * rate, 2) if rate is not None else None)))
        prev = p['accepted']
    buckets = {}
    for s, r in paired:
        key = concurrency_bucket(s.get('running')) if s.get('aligned', True) else None
        if key is None or not finite(s.get('seconds')) or s['seconds'] <= 0:
            continue
        b = buckets.setdefault(key, dict(n=0, rounds=0.0, acc=0.0, gen=0.0, secs=0.0, stream=0.0, itl_s=0.0, itl_n=0.0))
        b['n'] += 1
        b['rounds'] += r
        b['acc'] += s['accepted']
        b['gen'] += s['generation'] if finite(s.get('generation')) else r + s['accepted']
        b['secs'] += s['seconds']
        b['stream'] += s['running'] * s['seconds']
        if finite(s.get('itl_seconds')) and finite(s.get('itl_count')) and s['itl_count'] > 0:
            b['itl_s'] += s['itl_seconds']
            b['itl_n'] += s['itl_count']
    table = {}
    for key in CONCURRENCY:
        b = buckets.get(key)
        if not b:
            table[key] = dict(samples=0, rounds=0, tokens_per_round=None, round_ms=None, step_basis=None, stream_tok_s=None,
                              aggregate_tok_s=None, running_mean=None)
            continue
        # Inter-token latency is observed once per decode round, so it gives the step time each stream saw.
        # Without it, request-seconds (running x dt) per round is the fallback and inherits gauge sampling error.
        measured = b['itl_n'] > 0
        step_s = b['itl_s'] / b['itl_n'] if measured else b['stream'] / b['rounds']
        emitted = 1 + b['acc'] / b['rounds']
        table[key] = dict(samples=b['n'], rounds=num(b['rounds'], 1), tokens_per_round=num(emitted, 4),
                          round_ms=num(1000 * step_s, 3), step_basis='inter_token_latency' if measured else 'request_seconds',
                          stream_tok_s=num(emitted / step_s, 3) if step_s > 0 else None,
                          aggregate_tok_s=num(b['gen'] / b['secs'], 3), running_mean=num(b['stream'] / b['secs'], 3))
    eligible = [key for key in CONCURRENCY if table[key]['samples'] >= MIN_BUCKET_SAMPLES and table[key]['round_ms']
                and table[key]['stream_tok_s']]
    split = []
    for key in eligible[1:]:
        a, ref = table[key], table[eligible[0]]
        acc_ratio = a['tokens_per_round'] / ref['tokens_per_round']
        step_ratio = a['round_ms'] / ref['round_ms']
        stream_ratio = a['stream_tok_s'] / ref['stream_tok_s']
        cause, share = 'none', None
        if stream_ratio > 0 and 1 - stream_ratio >= DIP:
            mtp, step = max(0.0, -math.log(acc_ratio)), max(0.0, math.log(step_ratio))
            share = 100 * mtp / (mtp + step) if mtp + step > 0 else 0.0
            cause = 'mtp_acceptance' if share >= 60 else 'step_time' if share <= 40 else 'mixed'
        ideal = a['running_mean'] / ref['running_mean']
        scaling = a['aggregate_tok_s'] / ref['aggregate_tok_s']
        split.append(dict(bucket=key, reference=eligible[0], stream_tok_s_ratio=num(stream_ratio, 4),
                          acceptance_ratio=num(acc_ratio, 4), step_time_ratio=num(step_ratio, 4),
                          stream_drop_pct=num(100 * (1 - stream_ratio), 2), mtp_share_pct=num(share, 1),
                          step_share_pct=num(100 - share, 1) if share is not None else None, cause=cause,
                          aggregate_scaling=num(scaling, 3), ideal_scaling=num(ideal, 3),
                          batch_efficiency_pct=num(100 * scaling / ideal, 1) if ideal > 0 else None))
    return dict(available=True, source=source, rounds_basis=basis, rounds=num(rounds, 1) if rounds else None,
                accepted=num(accepted, 1), drafted=num(drafted, 1), acceptance_pct=num(100 * accepted / drafted, 2),
                draft_tokens_per_round=num(sum(s['drafted'] for s, _ in paired) / rounds, 3) if rounds else None,
                tokens_per_round=num(per_round, 4), positions=pos_rows or None, buckets=table, decomposition=split,
                note='round_ms is engine step time: request-seconds per decode round. '
                     'Per-stream tok/s = tokens per round / step time, so its change splits into an acceptance and a step-time part.')


SEGMENT_BOUNDS = ((0.0, 1024.0), (1024.0, 8192.0), (8192.0, INF))


def segment_tokens(cumulative):
    """Request count and token mass per prompt segment from a cumulative length histogram (bucket midpoints)."""
    out = {k: dict(count=0.0, tokens=0.0) for k in SEGMENTS}
    prev_le = prev_c = 0.0
    for le, c in sorted((float(le), c) for le, c in cumulative.items()):
        n = c - prev_c
        if n > 0 and le == INF:
            # Open-ended bucket: counted as >8K like segment_fractions, length unknown so 1.5x the last bound.
            out[SEGMENTS[2]]['count'] += n
            out[SEGMENTS[2]]['tokens'] += n * 1.5 * max(prev_le, 8192.0)
        elif n > 0:
            for key, (a, b) in zip(SEGMENTS, SEGMENT_BOUNDS):
                lo, hi = max(prev_le, a), min(le, b)
                if hi > lo:
                    part = n * (hi - lo) / (le - prev_le)
                    out[key]['count'] += part
                    out[key]['tokens'] += part * (lo + hi) / 2
        if le != INF:
            prev_le = le
        prev_c = max(c, prev_c)
    return out


def _prefill_row(count, seconds, tokens, hist=None, samples=None):
    stats = hist_stats(hist) if hist else latency_stats(samples or [])
    return dict(count=num(count, 1), p50_ms=stats['p50_ms'], p95_ms=stats['p95_ms'],
                mean_ms=num(_ms(ratio(seconds, count)), 3), mean_tokens=num(ratio(tokens, count), 1),
                tok_s=num(ratio(tokens, seconds), 1), ms_per_ktok=num(_ms(ratio(seconds, tokens / 1000 if tokens else None)), 3))


def match_segments(latency, counts):
    """Comonotone split of one step's latency histogram across segments ordered by length.

    Prefill time grows with computed tokens, so within a step the longest prompts take the slowest
    buckets. Returns ``{segment: [(lo, hi, n)]}`` bucket increments.
    """
    out = {k: [] for k in SEGMENTS}
    queue = [[k, counts[k]] for k in SEGMENTS if counts[k] > 0]
    prev_le = prev_c = 0.0
    for le, c in sorted((float(le), c) for le, c in latency.items()):
        n = c - prev_c
        while n > 1e-9 and queue:
            take = n if len(queue) == 1 else min(n, queue[0][1])
            out[queue[0][0]].append((prev_le, le, take))
            n -= take
            queue[0][1] -= take
            if queue[0][1] <= 1e-9 and len(queue) > 1:
                queue.pop(0)
        if le != INF:
            prev_le = le
        prev_c = max(c, prev_c)
    return out


def prefill_from_histograms(prefill, lengths, total_sum, origin, basis, tokens_total=None):
    """Prefill latency and tok/s by prompt segment from per-step histogram deltas."""
    td, ld = hist_deltas(prefill), hist_deltas(lengths)
    sums = {t: d for t, d, _ in counter_deltas(total_sum)}
    overall, seg_inc = {}, {k: {} for k in SEGMENTS}
    seg = {k: dict(count=0.0, tokens=0.0, seconds=0.0) for k in SEGMENTS}
    unattributed = 0.0
    mixed = 0
    for ts, h in td.items():
        n = max(h.values(), default=0)
        if n <= 0:
            continue
        for le, v in h.items():
            overall[le] = overall.get(le, 0) + v
        mix = segment_tokens(ld[ts]) if ts in ld else None
        requests = sum(m['count'] for m in mix.values()) if mix else 0
        if requests <= 0:
            unattributed += n
            continue
        mixed += sum(m['count'] > 0 for m in mix.values()) > 1
        parts = match_segments(h, {k: n * m['count'] / requests for k, m in mix.items()})
        # Bucket midpoints give each segment's share of the step's exact prefill seconds.
        weight = {k: sum(c * ((lo + hi) / 2 if hi != INF else lo) for lo, hi, c in v) for k, v in parts.items()}
        scale = ratio(sums.get(ts, 0), sum(weight.values()))
        for key, rows in parts.items():
            for _, hi, c in rows:
                seg_inc[key][hi] = seg_inc[key].get(hi, 0) + c
            seg[key]['count'] += sum(c for _, _, c in rows)
            seg[key]['tokens'] += mix[key]['tokens'] * n / requests
            seg[key]['seconds'] += weight[key] * scale if scale is not None else 0.0
    if not overall:
        return None

    def cumulative(increments):
        total, out = 0.0, {}
        for le, c in sorted(increments.items()):
            total += c
            out[le] = total
        return out
    count, seconds = max(overall.values()), sum(sums.values())
    estimated = sum(x['tokens'] for x in seg.values())
    exact = finite(tokens_total) and tokens_total > 0
    calibration = None
    if exact and estimated > 0:
        # The exact token counter removes the midpoint bias. Requests without a length histogram keep the mean length,
        # and a segment's mean never leaves its own bounds.
        calibration = tokens_total * (1 - unattributed / count) / estimated
        for key, (lo, hi) in zip(SEGMENTS, SEGMENT_BOUNDS):
            n = seg[key]['count']
            seg[key]['tokens'] = min(max(seg[key]['tokens'] * calibration, lo * n), hi * n) if n > 0 else 0.0
    tokens = tokens_total if exact else estimated or None     # unknown lengths: no tok/s rather than 0
    return dict(source='prometheus_range_estimate', origin=origin, basis=basis, token_calibration=num(calibration, 4),
                overall=_prefill_row(count, seconds, tokens, overall),
                segments={k: _prefill_row(seg[k]['count'], seg[k]['seconds'], seg[k]['tokens'], cumulative(seg_inc[k]))
                          if seg_inc[k] else _prefill_row(0, None, None) for k in SEGMENTS},
                mixed_steps=mixed, unattributed_requests=num(unattributed, 1),
                note='Histogram estimate. Segment lengths use bucket midpoints, rescaled to the exact token counter when it '
                     'is exposed. In a step mixing lengths the longest prompts are matched to the slowest prefill buckets.')


def phases_from_requests(rows):
    """Exact prefill / decode phases from request records ``{tokens, prefill_s, decode_s?, output_tokens?}``."""
    segs = {k: [] for k in SEGMENTS}
    for r in rows:
        key = prompt_segment(r['tokens'])
        if key:
            segs[key].append(r)
    total = lambda items, field: sum(r[field] for r in items if finite(r.get(field)))
    row = lambda items: _prefill_row(len(items), total(items, 'prefill_s'), total(items, 'tokens'),
                                     samples=[r['prefill_s'] for r in items])
    decoded = [r for r in rows if finite(r.get('decode_s')) and r['decode_s'] > 0]
    seconds, generated = total(decoded, 'decode_s'), total(decoded, 'output_tokens')
    prefill_s = total(rows, 'prefill_s')
    return dict(source='request_samples',
                prefill=dict(source='request_samples', basis='request_tokens', overall=row(rows),
                             segments={k: row(v) for k, v in segs.items()}, note='Exact per-request prefill time and length.'),
                decode=dict(seconds=num(seconds, 3), requests=len(decoded), generation_tokens=num(generated, 1),
                            stream_tok_s=num(ratio(generated, seconds), 2), round_ms=None, rounds=None) if decoded else None,
                queue=None, iteration_tokens=None,
                split=dict(prefill_pct=num(100 * prefill_s / (prefill_s + seconds), 2),
                           decode_pct=num(100 * seconds / (prefill_s + seconds), 2)) if prefill_s + seconds > 0 else None)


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
                ttft=None, tpot=None, throughput=None, kv_cache=None, host_ram=host_ram(), gpu=None,
                speculative=dict(available=False, reason=reason), phases=None, cache=None, system=None, errors=[reason])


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
    gen_points = safe(source.counter, gen_name) if gen_name else {}
    gen = {t: (d, dt) for t, d, dt in counter_deltas(gen_points)}
    restarts = counter_resets(gen_points)
    if restarts:
        errors.append(f'{restarts} counter reset(s) in the window: the server restarted, so metrics may mix deployments')

    # 1. MTP acceptance aligned with concurrency at each step
    if pair:
        acc = {t: (d, dt) for t, d, dt in counter_deltas(safe(source.counter, pair[0]))}
        dra = {t: (d, dt) for t, d, dt in counter_deltas(safe(source.counter, pair[1]))}
        busy_name = pick('request_inference_time_seconds_sum') or pick('e2e_request_latency_seconds_sum')
        little = {t: d / dt for t, d, dt in counter_deltas(safe(source.counter, busy_name)) if dt > 0} if busy_name else {}
        rounds_name = pick('spec_decode_num_drafts_total') or pick('decode_rounds_total')
        rounds = {t: d for t, d, _ in counter_deltas(safe(source.counter, rounds_name))} if rounds_name else {}
        itl = pick('inter_token_latency_seconds_sum')
        itl_s = {t: d for t, d, _ in counter_deltas(safe(source.counter, itl))} if itl else {}
        itl_n = {t: d for t, d, _ in counter_deltas(safe(source.counter, itl[:-len('_sum')] + '_count'))} if itl else {}
        samples = []
        for t, (a, dt) in acc.items():
            if t not in dra or dra[t][1] != dt:
                continue    # a missed scrape of one counter: the two deltas would cover different intervals
            basis, value = next(((b, v) for b, v in (('gauge_avg', running.get(t)), ('gauge_max', peak.get(t)),
                                                      ('littles_law', little.get(t))) if finite(v) and v > 0), (None, None))
            samples.append(dict(running=value, basis=basis, accepted=a, drafted=dra[t][0], aligned=dt <= 1.5 * step,
                                generation=gen.get(t, (None,))[0], seconds=dt, rounds=rounds.get(t),
                                itl_seconds=itl_s.get(t), itl_count=itl_n.get(t)))
        mtp = mtp_summary(samples, source.origin, metric=f'{pair[0]} / {pair[1]}')
        pos_name, ver_name = pick('spec_decode_num_accepted_tokens_per_pos_total'), pick('spec_decode_num_verified_tokens_per_pos_total')
        by_pos = safe(source.labeled, pos_name, ('position',)) if pos_name else {}
        verified = safe(source.labeled, ver_name, ('position',)) if ver_name else {}
        positions = [dict(position=int(k), accepted=v, verified=verified.get(k))
                     for k, v in by_pos.items() if str(k).isdigit()]
        speculative = speculative_summary(samples, positions, source.origin)
    else:
        mtp = mtp_summary([], source.origin)
        speculative = dict(available=False, source=source.origin, reason='No MTP acceptance metrics found')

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
    if window:
        window['counter_resets'] = restarts
    return dict(node=node, label=label or node, source=source.origin, active=active, family=family, window=window,
                concurrency=concurrency, mtp=mtp, moe=moe, ttft=ttft, tpot=tpot, throughput=throughput,
                kv_cache=kv, host_ram=ram, gpu=gpu or None, speculative=speculative,
                phases=_phases(source, pick, safe, gen), cache=_cache(source, pick, safe),
                system=_system(source, names, safe), errors=errors)


def _phases(source, pick, safe, gen):
    """Prefill versus decode regime: per-segment prefill tok/s, decode round time, queueing and chunk sizes."""
    total = lambda name: sum(d for _, d, _ in counter_deltas(safe(source.counter, name))) if name else None
    pname = pick('request_prefill_time_seconds_bucket') or pick('request_prefill_seconds_bucket')
    dname = pick('request_decode_time_seconds_sum') or pick('request_decode_seconds_sum')
    if not pname and not dname:
        return None
    prefill = decode = queue = chunks = None
    prefill_s = decode_s = None
    if pname:
        computed = pick('request_prefill_kv_computed_tokens_bucket')
        lname, basis = (computed, 'kv_computed_tokens') if computed else (pick('request_prompt_tokens_bucket'), 'prompt_tokens')
        base = pname[:-len('_bucket')]
        psum = safe(source.counter, base + '_sum')
        prefill_s = sum(d for _, d, _ in counter_deltas(psum))
        tokens = total(lname[:-len('_bucket')] + '_sum') if lname else None
        prefill = prefill_from_histograms(safe(source.hist, pname), safe(source.hist, lname) if lname else {},
                                          psum, source.origin, basis, tokens)
    if dname:
        decode_s = total(dname)
        requests = total(dname[:-len('_sum')] + '_count')
        generated = sum(d for d, _ in gen.values()) if gen else None
        itl = pick('inter_token_latency_seconds_sum')
        rounds = total(itl[:-len('_sum')] + '_count') if itl else None
        decode = dict(seconds=num(decode_s, 3), requests=num(requests, 1), generation_tokens=num(generated, 1),
                      stream_tok_s=num(ratio(generated, decode_s), 2),
                      round_ms=num(_ms(ratio(total(itl), rounds)), 3) if itl else None, rounds=num(rounds, 1)) if decode_s else None
    qname = pick('request_queue_time_seconds_sum')
    if qname:
        waited, n = total(qname), total(qname[:-len('_sum')] + '_count')
        queue = dict(seconds=num(waited, 3), mean_ms=num(_ms(ratio(waited, n)), 3))
    iname = pick('iteration_tokens_total_bucket')
    if iname:
        hist = {}
        for h in hist_deltas(safe(source.hist, iname)).values():
            for le, v in h.items():
                hist[le] = hist.get(le, 0) + v
        if hist and max(hist.values()) > 0:
            base = iname[:-len('_bucket')]
            prev, top = 0.0, None
            for le, c in sorted(hist.items()):
                if c > prev and le != INF:
                    top = le
                prev = max(prev, c)
            count = max(hist.values())
            small = max((c for le, c in hist.items() if le <= 512), default=0.0)
            chunks = dict(iterations=num(count, 1), mean=num(ratio(total(base + '_sum'), total(base + '_count')), 2),
                          p50=num(hist_quantile(hist, .5), 1), p95=num(hist_quantile(hist, .95), 1), max_le=top,
                          # Iterations above 512 tokens are prefill chunks; their median is the typical chunk size.
                          prefill_chunks=num(count - small, 1),
                          prefill_chunk_p50=num(hist_quantile(hist, (small + .5 * (count - small)) / count), 1) if count > small else None)
    busy = (prefill_s or 0) + (decode_s or 0)
    tname = pick('request_prompt_tokens_sum')
    prompt = num(ratio(total(tname), total(tname[:-len('_sum')] + '_count')), 1) if tname else None
    return dict(source=source.origin, prefill=prefill, decode=decode, queue=queue, iteration_tokens=chunks,
                mean_prompt_tokens=prompt,
                split=dict(prefill_pct=num(100 * (prefill_s or 0) / busy, 2), decode_pct=num(100 * (decode_s or 0) / busy, 2))
                if busy > 0 else None)


def _typed(value):
    if value in (None, '', 'None'):
        return None
    if value in ('True', 'False'):
        return value == 'True'
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    return int(number) if number.is_integer() and math.isfinite(number) else number if math.isfinite(number) else None


KV_CONFIG_KEYS = ('kv_cache_memory_bytes', 'kv_cache_size_tokens', 'kv_cache_max_concurrency', 'num_gpu_blocks', 'block_size',
                  'enable_prefix_caching', 'cache_dtype', 'gpu_memory_utilization', 'kv_offloading_backend')


def _cache(source, pick, safe):
    """Prefix-cache effectiveness, KV pool configuration (``cache_config_info`` labels) and preemptions."""
    total = lambda name: sum(d for _, d, _ in counter_deltas(safe(source.counter, name))) if name else None
    hits, queries = total(pick('prefix_cache_hits_total')), total(pick('prefix_cache_queries_total'))
    cfg_name = pick('cache_config_info')
    labels = safe(source.labels, cfg_name) if cfg_name else {}
    config = {k: _typed(labels[k]) for k in KV_CONFIG_KEYS if k in labels} or None
    preempt = pick('num_preemptions_total') or pick('preemptions_total')
    cached = total(pick('prompt_tokens_cached_total'))
    if hits is None and queries is None and not config and not preempt and cached is None:
        return None
    pool, size = (config or {}).get('kv_cache_memory_bytes'), (config or {}).get('kv_cache_size_tokens')
    return dict(prefix=dict(queries=num(queries, 1), hits=num(hits, 1), hit_rate_pct=num(_pct(hits, queries), 2),
                            cached_prompt_tokens=num(cached, 1), enabled=(config or {}).get('enable_prefix_caching')),
                kv_config=config, kv_pool_gib=num(ratio(pool, GiB), 3) if finite(pool) else None,
                kv_bytes_per_token=num(ratio(pool, size), 1) if finite(pool) and finite(size) else None,
                preemptions=num(total(preempt), 1) if preempt else None)


def _pct(a, b):
    r = ratio(a, b)
    return 100 * r if r is not None else None


def _system(source, names, safe):
    """Memory pressure signals beyond MemAvailable: free, page cache, swap, OOM kills, container restarts."""
    def last(name, agg='sum', over='avg'):
        points = safe(source.gauge, name, agg, over) if name in names else {}
        return points[max(points)] if points else None

    def grew(name):
        points = safe(source.gauge, name, 'max', 'max') if name in names else {}
        return max(points.values()) - min(points.values()) if points else None
    free, cached = last('node_memory_MemFree_bytes'), last('node_memory_Cached_bytes')
    swap_total, swap_free = last('node_memory_SwapTotal_bytes'), last('node_memory_SwapFree_bytes')
    out = dict(mem_free_gib=num(ratio(free, GiB), 3), cached_gib=num(ratio(cached, GiB), 3),
               swap_total_gib=num(ratio(swap_total, GiB), 3),
               swap_used_gib=num((swap_total - swap_free) / GiB, 3) if finite(swap_total) and finite(swap_free) else None,
               oom_kills=num(grew('node_vmstat_oom_kill'), 1),
               container_oom_killed=num(last('spark_inference_container_oom_killed', 'max', 'max'), 1),
               container_restarts=num(grew('spark_inference_container_restart_count'), 1))
    return out if any(v is not None for v in out.values()) else None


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
    load_name = next((n for n in moe_names if EXPERT_LOAD.search(n) and not n.endswith(('_bucket', '_sum', '_count'))), None)
    load = expert_load_stats(safe(source.labeled, load_name, ('layer', 'expert'), load_name.endswith('_total'))) if load_name else None
    if load:
        load['metric'] = load_name
    return moe_summary(list(active.values()), list(distinct.values()), nominal_k, source.origin, used_a + used_d,
                       reason=f'MoE metrics {", ".join(moe_names)} present on {node} but no active_k samples in window',
                       expert_load=load)


# ---------------------------------------------------------------- local telemetry records

ALIASES = dict(
    running=('running', 'num_requests_running', 'concurrency', 'active_requests'),
    accepted=('accepted', 'accepted_tokens', 'mtp_accepted', 'num_accepted_tokens'),
    drafted=('drafted', 'draft_tokens', 'mtp_drafted', 'num_draft_tokens'),
    prompt_tokens=('prompt_tokens', 'prompt_len', 'input_tokens', 'num_prompt_tokens'),
    active_k=('active_k', 'moe_active_k'),
    distinct=('distinct_experts', 'distinct_experts_per_step', 'moe_distinct_experts'),
    nominal_k=('nominal_k',),
    rounds=('rounds', 'drafts', 'num_drafts', 'decode_rounds'),
    positions=('accepted_per_pos', 'accepted_per_position'),
    expert_counts=('expert_counts', 'expert_tokens', 'expert_load', 'moe_expert_counts'),
    cached_tokens=('cached_tokens', 'prompt_tokens_cached', 'cached_prompt_tokens'),
    output_tokens=('output_tokens', 'completion_tokens', 'generation_tokens'),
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
    phased, positions, loads = [], {}, {}
    for r in records:
        if r.get('kind') == 'snapshot':
            continue
        prompt, ttft = _get(r, 'prompt_tokens'), _seconds(r, 'ttft', 'time_to_first_token')
        if finite(prompt) and finite(ttft):
            requests.append(dict(prompt_tokens=prompt, ttft_s=ttft))
        prefill = _seconds(r, 'prefill', 'prefill_time')
        if finite(prompt) and finite(prefill):
            cached = _get(r, 'cached_tokens')
            phased.append(dict(tokens=max(0, prompt - cached) if finite(cached) else prompt, prefill_s=prefill,
                               decode_s=_seconds(r, 'decode', 'decode_time'), output_tokens=_get(r, 'output_tokens')))
        tp = _seconds(r, 'tpot', 'time_per_output_token')
        if finite(tp):
            tpot.append(tp)
        acc, dra = _get(r, 'accepted'), _get(r, 'drafted')
        if finite(acc) and finite(dra):
            sample = dict(running=_get(r, 'running'), accepted=acc, drafted=dra,
                          generation=r.get('generation_tokens'), seconds=r.get('seconds'), rounds=_get(r, 'rounds'))
            step = _seconds(r, 'round', 'step_time')
            if finite(step) and finite(sample['rounds']) and sample['rounds'] > 0:
                sample.update(itl_seconds=step * sample['rounds'], itl_count=sample['rounds'])
            mtp.append(sample)
            per_pos = _get(r, 'positions')
            for i, v in enumerate(per_pos if isinstance(per_pos, list) else ()):
                if finite(v):
                    positions[i] = positions.get(i, 0.0) + v
        counts = _get(r, 'expert_counts')
        layer = f"{r['layer']}/" if r.get('layer') is not None else ''
        for key, v in (enumerate(counts) if isinstance(counts, list) else counts.items() if isinstance(counts, dict) else ()):
            if finite(v):
                loads[f'{layer}{key}'] = loads.get(f'{layer}{key}', 0.0) + v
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
    if phased:
        out['phases'] = phases_from_requests(phased)
    if mtp:
        out['mtp'] = mtp_summary(mtp, 'telemetry_samples', metric='local accepted / drafted')
        out['speculative'] = speculative_summary(mtp, [dict(position=i, accepted=v) for i, v in sorted(positions.items())],
                                                 'telemetry_samples')
    load = expert_load_stats(loads)
    if active or distinct:
        out['moe'] = moe_summary(active, distinct, nominal_k, 'telemetry_samples', ('local active_k', 'local distinct_experts'),
                                 expert_load=load or out['moe'].get('expert_load'))
    elif not out['moe'].get('available'):
        out['moe'] = moe_summary([], nominal_k=nominal_k, source='local_telemetry',
                                 reason=f'MoE router metrics not exposed on {node} (no active_k / distinct_experts records'
                                        + (' or moe_* snapshot metrics)' if snapshots else ')'),
                                 expert_load=load or out['moe'].get('expert_load'))
    out['active'] = bool(out['active'] or requests or out['mtp'].get('available'))
    if not snapshots:
        out['errors'] = [] if (requests or mtp or active or phased or load) else ['No usable telemetry records']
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
       ('Throughput', 'prefill (computed tokens)', 'tok/s', ('phases', 'prefill', 'overall', 'tok_s'), 'higher'),
       ('TPOT', 'decode round', 'ms', ('phases', 'decode', 'round_ms'), 'lower'),
       ('MTP', 'acceptance overall', '%', ('mtp', 'overall', 'acceptance_pct'), 'higher')]
    + [('MTP', f'acceptance {c}', '%', ('mtp', 'buckets', c, 'acceptance_pct'), 'higher') for c in CONCURRENCY]
    + [('MTP', 'bucket spread', 'pp', ('mtp', 'spread_pp'), 'lower'),
       ('MTP', 'tokens per round', 'tok', ('speculative', 'tokens_per_round'), 'higher'),
       ('MoE router', 'active_k mean', 'experts', ('moe', 'active_k', 'mean'), None),
       ('MoE router', 'pruning rate', '%', ('moe', 'pruning_rate_pct'), None),
       ('MoE router', 'distinct experts / step', 'experts', ('moe', 'distinct_experts_per_step', 'mean'), None),
       ('KV cache', 'usage mean', '%', ('kv_cache', 'mean_pct'), None),
       ('KV cache', 'usage max', '%', ('kv_cache', 'max_pct'), None),
       ('KV cache', 'prefix hit rate', '%', ('cache', 'prefix', 'hit_rate_pct'), 'higher'),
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
