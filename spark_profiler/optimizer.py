"""Ranked optimization identification for DGX Spark GB10 (sm_121a, 273 GB/s unified memory).

Detector families read whatever a report carries: weight ledger, CUDA trace, startup log, memory
budget, serving telemetry. Each emits findings with structured evidence, an impact tagged
``[ESTIMATE]`` or ``[MEASURED]``, a confidence and concrete recommendations. Missing inputs yield an
explicit ``UNAVAILABLE`` finding with the reason, never an exception. ``optimize`` ranks all
findings, including the legacy ``detectors`` list, by return on investment.
"""
import math
import re

from . import memory_budget
from .monitoring import CONCURRENCY, MIN_BUCKET_SAMPLES, NOMINAL_K, SEGMENTS, VARIANCE_PP, finite, num, ratio

SCHEMA = 'spark-profiler/optimizations/v1'
HARDWARE = dict(name='NVIDIA DGX Spark GB10', arch='sm_121a', bandwidth_gbs=273.0, usable_ram_gib=121.6)
BW = HARDWARE['bandwidth_gbs'] * 1e9
FOUND, DONE, INFO, MISSING = 'DETECTED', 'MITIGATED', 'INFO', 'UNAVAILABLE'
STATUS_ORDER = {FOUND: 0, INFO: 1, DONE: 2, MISSING: 3}
SEVERITY_ORDER = dict(high=0, medium=1, low=2)

# ROI = min(gain %, 100) x confidence x measured bonus / effort. Findings without a quantified gain
# fall back to a severity default so risks still rank.
CONFIDENCE_WEIGHT = dict(high=1.0, medium=0.7, low=0.4)
EFFORT_WEIGHT = dict(low=1.0, medium=2.0, high=4.0)   # config flag / tuning + benchmark / new kernel or format
SEVERITY_GAIN = dict(high=20.0, medium=8.0, low=3.0)
MEASURED_BONUS = 1.15

# Bits per weight including scales, matching weight_ledger.MOE_FORMATS.
FORMATS = dict(W25=dict(label='W25 2.25 bpw (WHT64 + LDLQ)', bpw=2.25, low_bit=True),
               fp3=dict(label='fp3-H64 3-bit + Hadamard 64', bpw=3.25, low_bit=True),
               MXFP4=dict(label='Humming MXFP4 (E2M1, E8M0 scale / 32)', bpw=4.25, low_bit=False),
               NVFP4=dict(label='NVFP4 (E2M1, FP8 scale / 16)', bpw=4.5, low_bit=False))
LEDGER_FORMAT = {'W25-WHT64': 'W25', 'fp3-H64': 'fp3', 'MXFP4': 'MXFP4', 'NVFP4': 'NVFP4'}
LABEL_FORMAT = (('W25', r'w25|2\.25 ?bpw|wht64|ldlq'), ('NVFP4', r'nvfp4'), ('MXFP4', r'mxfp4'), ('fp3', r'fp3|3[- ]?bit'))
# Next denser storage tier per runtime format: (target, bytes kept, effort). INT4 is 4.125 bpw with scales.
NEXT_TIER = {'BF16': ('INT4', 4.125 / 16, 'medium'), 'FP8': ('INT4', 4.125 / 8, 'medium'),
             'INT4': ('2.25 bpw (W25-class)', 2.25 / 4.125, 'high'), 'MXFP4': ('W25', 2.25 / 4.25, 'high'),
             'NVFP4': ('W25', 2.25 / 4.5, 'high'), 'fp3-H64': ('W25', 2.25 / 3.25, 'high')}
GROUPS = dict(routed_experts='Routed MoE experts', shared_experts='Shared experts', moe_router_proj='MoE router + projections',
              gdp_trunk='GDP trunk', smqa_attention='SMQA / DSA attention', dense='Dense layers',
              lm_head='LM head + Q2', mtp_draft='MTP draft head', kv_cache='KV cache', other='Embed / final / vision')
TRUNK = ('gdp_trunk', 'smqa_attention', 'dense', 'shared_experts', 'moe_router_proj')

BOUND_PCT, OVERHEAD_PCT = 60.0, 35.0      # bandwidth floor / measured time: above = memory bound, below = overhead bound
CHUNK_FLOOR_PCT = 20.0                    # a prefill chunk should spend at most this share re-reading weights
SUPERLINEAR = 1.25                        # >8K ms/ktok over 1K-8K ms/ktok that marks long-prefill overhead
DEFAULT_OMEGA = 0.25                      # assumed sub-4-bit dequant compute overhead relative to an FP4 GEMM
OMEGA_SWEEP = (0.1, 0.25, 0.5, 1.0)
MOE_GEMM_SHARE = 0.184                    # expert GEMM share of prefill kernel time in the reference 8K trace
DEFAULT_DRAFT_COST = 0.05                 # MTP block bytes over one target pass when no ledger is supplied
MIN_GAIN_PCT = 3.0
GRAPH_COVERAGE_PCT, LAUNCH_GAP_PCT, SYNC_GAP_PCT = 90.0, 5.0, 1.0
DECODE_TOKENS = 64                        # traces at or below this token count are decode steps
PRUNE_ACTIVE_PCT = 5.0
SKEW = dict(normalized_entropy=0.92, max_over_uniform=4.0, top5pct_share_pct=20.0)
# new finding id -> (legacy id, replaces it even when the legacy row is DETECTED). A DETECTED legacy row is otherwise kept.
SUPERSEDES = dict(mtp_concurrency_attribution=('mtp_concurrency_variance', True), memory_headroom_kv=('long_prefill_ram', False))
GUARDS = ('pdl_overlap_guard',)            # measurement-hygiene findings: ranked with the low severity default, not a speedup
LEGACY = dict(weight_bw_waste=('high', 'estimate', 'medium'), layer_quant_sensitivity=('medium', 'estimate', 'medium'),
              lm_head_mtp_bw=('high', 'estimate', 'medium'), moe_routing_sparse_w2=('medium', 'estimate', 'medium'),
              gdp_microkernels_copies=('medium', 'measured', 'high'), sm121_tiling_act_math=('medium', 'measured', 'medium'),
              pdl_overlap_guard=('high', 'measured', 'low'), unified_mem_cold_load=('high', 'measured', 'medium'),
              mtp_concurrency_variance=('medium', 'measured', 'low'), long_prefill_ram=('medium', 'measured', 'medium'))


# ---------------------------------------------------------------- helpers

def dig(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def clean(x):
    """JSON-safe evidence: no NaN / inf, floats rounded, mappings and sequences made plain."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [clean(v) for v in x]
    if isinstance(x, float):
        return (round(x, 6) if abs(x) < 1e15 else x) if math.isfinite(x) else None
    return x


def size(n):
    return '—' if not finite(n) else f'{n / 1e9:.2f} GB' if abs(n) >= 1e9 else f'{n / 1e6:.1f} MB'


def pct(a, b):
    r = ratio(a, b)
    return 100 * r if r is not None else None


def crossing(f, lo=1.0, hi=1e7):
    """Smallest x in [lo, hi] where f turns from negative to non-negative, by geometric bisection."""
    if f(lo) >= 0:
        return lo
    if f(hi) < 0:
        return None
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return hi


def finding(key, detector, category, title, status, severity, confidence, summary, evidence, impact, recommendations,
            effort='medium', flags=(), sources=()):
    kind = 'measured' if impact.get('kind') == 'measured' else 'estimate'
    return dict(id=key, detector=detector, category=category, title=title, status=status, severity=severity,
                confidence=confidence, effort=effort, roi_score=0.0, priority_rank=None, summary=summary,
                estimated_impact=f"[{kind.upper()}] {impact.get('text') or 'not quantified'}",
                impact=dict(kind=kind, gain_pct=num(impact.get('gain_pct'), 2),
                            gain_basis=impact.get('basis') or ('quantified by the detector' if finite(impact.get('gain_pct')) else 'severity default'),
                            metric=impact.get('metric'), value=clean(impact.get('value')), unit=impact.get('unit')),
                evidence=clean(evidence), recommendations=list(recommendations),
                recommendation=recommendations[0] if recommendations else '', flags=list(flags), sources=list(sources),
                supersedes=SUPERSEDES[key][0] if key in SUPERSEDES else None)


def unavailable(key, detector, category, title, reason, recommendations, evidence=None):
    return finding(key, detector, category, title, MISSING, 'low', 'low', reason,
                   dict(available=False, reason=reason, **(evidence or {})),
                   dict(kind='estimate', text=f'not quantified: {reason}'), recommendations, effort='low')


class Bandwidth:
    """Weight bytes read per engine step as a function of tokens in the step, from the weight ledger."""

    def __init__(self, weights, draft_passes=1):
        active = weights['active_bytes']
        moe = weights.get('moe') or {}
        self.weights_total = sum(active.values())
        self.routed = active.get('MoE experts', 0)
        self.experts = moe.get('num_experts') or 0
        self.layers = moe.get('layers') or 0
        self.active_k = moe.get('active_k') or (weights.get('topk') or NOMINAL_K) * (1 - (weights.get('prune') or 0))
        self.per_expert = moe.get('weights_per_expert') or 0
        self.routed_all = moe.get('routed_runtime_bytes') or (self.routed * self.experts / self.active_k if self.active_k else 0)
        self.draft = sum(v for k, v in active.items() if k.startswith('mtp'))
        self.draft_passes = max(1, draft_passes or 1)
        self.fixed = self.weights_total - self.routed + (self.draft_passes - 1) * self.draft

    def touched(self, tokens):
        """Fraction of experts per layer hit by ``tokens`` uniformly routed tokens."""
        if not self.experts:
            return None
        return 1 - (1 - min(1.0, self.active_k / self.experts)) ** max(tokens, 0)

    def bytes(self, tokens=1):
        share = self.touched(tokens)
        return self.fixed + (self.routed_all * share if share is not None else self.routed)

    def floor_ms(self, tokens=1):
        return 1000 * self.bytes(tokens) / BW


class Context:
    def __init__(self, report, target=None):
        weights = report.get('weights')
        self.weights = weights if isinstance(weights, dict) and weights.get('active_bytes') else None
        self.target = target if isinstance(target, dict) and target.get('active_bytes') else self.weights
        self.trace = report.get('trace') if isinstance(report.get('trace'), dict) and report['trace'].get('rows') is not None else None
        self.startup = report.get('startup') if isinstance(report.get('startup'), dict) else {}
        self.memory = report.get('memory') if isinstance(report.get('memory'), dict) else {}
        self.profile = report.get('profile') if isinstance(report.get('profile'), dict) else {}
        mon = report.get('monitoring') if isinstance(report.get('monitoring'), dict) else {}
        self.node = mon.get('node') if isinstance(mon.get('node'), dict) else None
        self.ab = mon.get('ab') if isinstance(mon.get('ab'), dict) else None
        self.options = report.get('options') if isinstance(report.get('options'), dict) else {}
        self.spec = dig(self.node, 'speculative') if dig(self.node, 'speculative', 'available') else None
        self.model = Bandwidth(self.weights, self.draft_passes()) if self.weights else None
        self.resets = dig(self.node, 'window', 'counter_resets') or 0
        self.regime_evidence = None   # filled by regime() so crossover() can reuse the measured prefill rows

    def draft_passes(self):
        k = dig(self.spec, 'draft_tokens_per_round')
        return max(1, round(k)) if finite(k) else 1

    def moe_format(self):
        """(format key, basis). An explicit option wins, then the node label, then the ledger."""
        option = self.options.get('moe_format')
        if option in FORMATS:
            return option, 'option'
        label = str(dig(self.node, 'label') or '').lower()
        for key, pattern in LABEL_FORMAT:
            if re.search(pattern, label):
                return key, 'node label'
        ledger = LEDGER_FORMAT.get(dig(self.weights, 'moe', 'format'))
        return (ledger, 'weight ledger') if ledger else (None, None)

    def decode_step(self):
        """(round ms, source, tokens per step) for the lowest-concurrency decode measurement available."""
        for key in CONCURRENCY:
            row = dig(self.spec, 'buckets', key) or {}
            if row.get('round_ms') and row.get('samples', 0) >= MIN_BUCKET_SAMPLES:
                return row['round_ms'], f"speculative {key} ({row.get('step_basis')})", max(1.0, row.get('running_mean') or 1.0)
        step = dig(self.node, 'phases', 'decode', 'round_ms')
        if step:
            return step, 'inter-token latency', 1.0
        tpot = dig(self.node, 'tpot', 'overall', 'p50_ms')
        if tpot:
            return tpot * (dig(self.spec, 'tokens_per_round') or 1), 'TPOT p50 x tokens per round', 1.0
        return None, None, None

    def telemetry_confidence(self, level):
        """Telemetry spanning server restarts mixes deployments, so its confidence is capped."""
        return 'medium' if self.resets and level == 'high' else level


# ---------------------------------------------------------------- 1. decode vs prefill regime, format crossover

def regime(ctx):
    node, model = ctx.node or {}, ctx.model
    prefill = dig(node, 'phases', 'prefill')
    chunks = dig(node, 'phases', 'iteration_tokens') or {}
    step_ms, step_source, batch = ctx.decode_step()
    trace = ctx.trace
    if not step_ms and not prefill and not trace:
        return [unavailable('decode_prefill_regime', 'regime_crossover', 'Regime', 'Decode vs prefill regime',
                            'No decode step time, prefill histogram or trace in this report',
                            ['Supply serving telemetry (--prom-url / --telemetry) or a CUDA trace.'])]
    evidence = dict(bandwidth_gbs=HARDWARE['bandwidth_gbs'], thresholds=dict(memory_bound_pct=BOUND_PCT, overhead_bound_pct=OVERHEAD_PCT))
    label = lambda util: 'memory-bandwidth-bound' if util >= BOUND_PCT else 'mixed' if util >= OVERHEAD_PCT else 'compute/overhead-bound'
    signals, recs, sources = [], [], []
    gains, overhead = [], False
    if step_ms:
        sources.append('telemetry')
        decode = dict(round_ms=step_ms, source=step_source, tokens_per_step=batch)
        if model:
            floor = model.floor_ms(batch)
            util = 100 * floor / step_ms
            decode.update(weight_bytes_per_step=model.bytes(batch), bandwidth_floor_ms=floor, bandwidth_utilization_pct=util,
                          residual_ms=step_ms - floor, regime=label(util))
            if util < OVERHEAD_PCT:
                overhead = True
                signals.append(f'decode is overhead-bound: weight bandwidth explains {util:.0f}% of the {step_ms:.1f} ms step')
                recs.append(f'Decode spends {step_ms - floor:.1f} ms/step outside weight reads: chase launch overhead, graph '
                            'coverage and small kernels before removing more bytes.')
            elif util >= BOUND_PCT:
                recs.append(f'Decode is memory-bandwidth-bound ({util:.0f}% of the step is weight reads at 273 GB/s): '
                            'fewer bytes per step convert almost 1:1 into tok/s.')
            else:
                recs.append(f'Decode is mixed: {floor:.1f} ms of the {step_ms:.1f} ms step is weight bandwidth, '
                            f'{step_ms - floor:.1f} ms is compute, launch and KV. Byte savings convert at about {util:.0f}%.')
        evidence['decode'] = decode
    # Prefill by prompt segment: bandwidth floor of the weight passes against the measured time.
    chunk = chunks.get('prefill_chunk_p50')
    rows, per_token, compute_ms, compute_tokens = [], None, 0.0, 0.0
    for key in SEGMENTS:
        r = dig(prefill, 'segments', key) or {}
        if not (r.get('count') and r.get('mean_tokens') and r.get('mean_ms')):
            continue
        row = dict(segment=key, requests=r['count'], mean_tokens=r['mean_tokens'], mean_ms=r['mean_ms'], tok_s=r.get('tok_s'),
                   ms_per_ktok=r.get('ms_per_ktok'))
        if model:
            per_pass = min(r['mean_tokens'], chunk) if chunk else r['mean_tokens']
            passes = math.ceil(r['mean_tokens'] / per_pass)
            floor = passes * model.floor_ms(per_pass)
            util = min(100.0, 100 * floor / r['mean_ms'])
            row.update(weight_passes=passes, experts_touched_pct=100 * (model.touched(per_pass) or 0),
                       bandwidth_floor_ms=floor, bandwidth_utilization_pct=util, regime=label(util))
            compute_ms += r['count'] * (r['mean_ms'] - min(floor, .9 * r['mean_ms']))
            compute_tokens += r['count'] * r['mean_tokens']
        rows.append(row)
    if compute_tokens:
        per_token = max(1e-9, compute_ms / 1000 / compute_tokens)      # request-weighted compute seconds per prefill token
    if rows:
        sources.append('telemetry')
        evidence['prefill'] = dict(basis=prefill.get('basis'), source=prefill.get('source'), segments=rows)
        short, mid, long = (next((r for r in rows if r['segment'] == key), None) for key in SEGMENTS)
        if mid and long and mid.get('ms_per_ktok') and long.get('ms_per_ktok') and long['ms_per_ktok'] > SUPERLINEAR * mid['ms_per_ktok']:
            growth = long['ms_per_ktok'] / mid['ms_per_ktok']
            evidence['prefill']['long_over_mid_ms_per_ktok'] = growth
            signals.append(f">8K prefill costs {growth:.2f}x the per-token time of 1K–8K ({long['ms_per_ktok']:.0f} vs {mid['ms_per_ktok']:.0f} ms/ktok)")
            recs.append('Per-token prefill cost grows with length: profile the >8K path for dequant passes repeated per chunk, '
                        'DSA index scans and KV writes.')
            gains.append(100 * (1 - 1 / growth))
        if short and short.get('regime') == 'memory-bandwidth-bound':
            recs.append(f"Short prompts ({short['mean_tokens']:.0f} tokens) already touch {short['experts_touched_pct']:.0f}% of the "
                        f"experts in every MoE layer, so their prefill is bandwidth-bound: prefix caching and fewer bits per weight help, "
                        'faster GEMMs do not.')
    if trace and trace.get('token_count'):
        sources.append('trace')
        tokens, wall = trace['token_count'], trace.get('gpu_wall_ms') or 0
        tagged = {}
        for b in trace.get('buckets') or []:
            if b.get('bottleneck'):
                tagged[b['bottleneck']] = tagged.get(b['bottleneck'], 0) + (b.get('incremental_wall_ms') or 0)
        row = dict(tokens=tokens, gpu_wall_ms=wall, ms_per_token=wall / tokens if tokens else None,
                   phase='decode' if tokens <= DECODE_TOKENS else 'prefill', bottleneck_ms=tagged)
        if model and wall:
            floor = model.floor_ms(tokens)
            row.update(bandwidth_floor_ms=floor, bandwidth_utilization_pct=min(100.0, 100 * floor / wall),
                       regime=label(min(100.0, 100 * floor / wall)))
            if tokens > DECODE_TOKENS and per_token is None:
                per_token = max(1e-9, (wall - min(floor, .9 * wall)) / 1000 / tokens)
        evidence['trace'] = row
    # Boundary between the bandwidth-bound and compute-bound regime, and the chunk size that follows from it.
    if model and per_token:
        boundary = crossing(lambda m: per_token * m - model.bytes(m) / BW)
        minimum = crossing(lambda m: CHUNK_FLOOR_PCT / 100 * (per_token * m + model.bytes(m) / BW) - model.bytes(m) / BW)
        evidence['boundary'] = dict(compute_s_per_token=per_token, regime_boundary_tokens=boundary, min_chunk_tokens=minimum,
                                    chunk_floor_pct=CHUNK_FLOOR_PCT, observed_chunk_p50=chunk, observed_chunk_max_le=chunks.get('max_le'),
                                    note='Below the boundary a pass is dominated by re-reading the touched expert weights; '
                                         'above it compute dominates.')
        if boundary and minimum:
            recs.append(f'Prefill turns compute-bound above about {boundary:.0f} tokens per pass. Keep chunks at or above '
                        f'{minimum:.0f} tokens so weight re-reads stay under {CHUNK_FLOOR_PCT:.0f}% of chunk time.')
            if chunk and chunk < minimum:
                now = model.bytes(chunk) / BW / chunk
                then = model.bytes(minimum) / BW / minimum
                saved = 100 * (now - then) / (now + per_token)
                signals.append(f'median prefill chunk is {chunk:.0f} tokens, below the {minimum:.0f}-token floor')
                gains.append(saved)
    # The overhead-bound decode signal has no separable gain: it never ranks below the medium severity default.
    gain = max(gains + ([SEVERITY_GAIN['medium']] if overhead else [])) if gains else None
    status = FOUND if signals else INFO
    summary = '; '.join(signals) if signals else 'Regime classified; no lever outside the expected regime for this workload.'
    parts = []
    for name, row in (('decode', evidence.get('decode')), (f"{dig(evidence, 'trace', 'phase')} trace", evidence.get('trace'))):
        if row and row.get('regime'):
            parts.append(f"{name} {row['regime']} ({row['bandwidth_utilization_pct']:.0f}% of the time is weight bandwidth)")
    parts += [f"prefill {r['segment']} {r['regime']}" for r in rows if r.get('regime')]
    text = signals[0] if signals else '; '.join(parts) or 'timings recorded; the bandwidth floor needs the weight ledger'
    if not model:
        recs.append('Add --model-dir so the 273 GB/s bandwidth floor and the regime boundary can be computed.')
    return [finding('decode_prefill_regime', 'regime_crossover', 'Regime', 'Decode vs prefill regime', status,
                    'medium', ctx.telemetry_confidence('medium' if model else 'low'), summary, evidence,
                    dict(kind='estimate', text=text, gain_pct=gain if status == FOUND else None, metric='prefill_time', unit='%'),
                    recs or ['Regime is as expected for this workload.'], effort='medium', sources=sorted(set(sources)))]


def linear_fit(points):
    """Least-squares ``ms = a + b * tokens``. Returns (a, b) or None without two distinct token counts."""
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    if len(set(xs)) < 2:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - mx) * (y - my) for x, y in points) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def fitted_crossovers(points):
    """Per-format linear fits and pairwise crossovers from ``[{format, tokens, ms}]`` calibration points."""
    by_format = {}
    for p in points or ():
        if isinstance(p, dict) and finite(p.get('tokens')) and finite(p.get('ms')) and p.get('format'):
            by_format.setdefault(str(p['format']), []).append((float(p['tokens']), float(p['ms'])))
    fits = {k: linear_fit(v) for k, v in by_format.items()}
    fits = {k: dict(fixed_ms=v[0], ms_per_token=v[1], points=len(by_format[k]), max_tokens=max(x for x, _ in by_format[k]))
            for k, v in fits.items() if v}
    pairs = []
    names = sorted(fits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            fa, fb = fits[a], fits[b]
            slope = fa['ms_per_token'] - fb['ms_per_token']
            if not slope:
                continue
            m = (fb['fixed_ms'] - fa['fixed_ms']) / slope
            if m > 0:
                low, high = (a, b) if fa['fixed_ms'] < fb['fixed_ms'] else (b, a)
                pairs.append(dict(below=low, above=high, crossover_tokens=m,
                                  observed=m <= max(fa['max_tokens'], fb['max_tokens'])))
    return fits, pairs


def ab_points(a, b):
    """Measured A against B by regime: decode round, then prefill (or TTFT) per prompt segment."""
    out = []
    da, db = dig(a, 'phases', 'decode', 'round_ms') or dig(a, 'tpot', 'overall', 'p50_ms'), \
        dig(b, 'phases', 'decode', 'round_ms') or dig(b, 'tpot', 'overall', 'p50_ms')
    if da and db:
        out.append(dict(regime='decode', tokens=1, a_ms=da, b_ms=db, basis='decode round / TPOT'))
    nominal = dict(zip(SEGMENTS, (512, 4096, 16384)))
    for key in SEGMENTS:
        pa, pb = dig(a, 'phases', 'prefill', 'segments', key) or {}, dig(b, 'phases', 'prefill', 'segments', key) or {}
        if pa.get('ms_per_ktok') and pb.get('ms_per_ktok'):
            tokens = (pa.get('mean_tokens') or nominal[key]) / 2 + (pb.get('mean_tokens') or nominal[key]) / 2
            out.append(dict(regime=key, tokens=tokens, a_ms=pa['ms_per_ktok'], b_ms=pb['ms_per_ktok'], basis='prefill ms per 1K tokens'))
            continue
        ta, tb = dig(a, 'ttft', 'segments', key, 'p50_ms'), dig(b, 'ttft', 'segments', key, 'p50_ms')
        if ta and tb:
            out.append(dict(regime=key, tokens=nominal[key], a_ms=ta, b_ms=tb, basis='TTFT p50'))
    for p in out:
        p['a_advantage_pct'] = 100 * (p['b_ms'] - p['a_ms']) / p['b_ms']
    return out


def crossover(ctx):
    """Quantized MoE format crossover by tokens per pass: bandwidth saved per expert against dequant compute."""
    node, model, trace = ctx.node or {}, ctx.model, ctx.trace
    running, basis = ctx.moe_format()
    evidence = dict(running_format=running, format_basis=basis, formats={k: dict(v) for k, v in FORMATS.items()})
    status, severity, confidence, kind, gain = INFO, 'medium', 'low', 'estimate', None
    signals, recs, sources = [], [], []
    # Measured: A against B across regimes.
    if ctx.ab:
        a, b = ctx.ab.get('a') or {}, ctx.ab.get('b') or {}
        fa, fb = Context(dict(monitoring=dict(node=a))).moe_format()[0], Context(dict(monitoring=dict(node=b))).moe_format()[0]
        points = ab_points(a, b)
        if points:
            sources.append('telemetry')
            measured = dict(a=dict(label=a.get('label'), format=fa), b=dict(label=b.get('label'), format=fb), points=points)
            for lo, hi in zip(points, points[1:]):
                if (lo['a_advantage_pct'] > 0) != (hi['a_advantage_pct'] > 0):
                    # Log-linear interpolation of the token count where the advantage changes sign.
                    t = lo['a_advantage_pct'] / (lo['a_advantage_pct'] - hi['a_advantage_pct'])
                    measured['crossover_tokens'] = math.exp(math.log(lo['tokens']) + t * (math.log(hi['tokens']) - math.log(lo['tokens'])))
                    first = lo['a_advantage_pct'] > 0
                    measured.update(wins_below='a' if first else 'b', wins_above='b' if first else 'a',
                                    last_regime_below=lo['regime'], first_regime_above=hi['regime'])
                    break
            evidence['measured_ab'] = measured
            swing = max(abs(p['a_advantage_pct']) for p in points)
            if measured.get('crossover_tokens') and swing >= MIN_GAIN_PCT:
                status, kind, confidence = FOUND, 'measured', ctx.telemetry_confidence('medium')
                names = dict(a=(a.get('label'), fa), b=(b.get('label'), fb))
                below, above = names[measured['wins_below']], names[measured['wins_above']]
                loss = max(abs(p['a_advantage_pct']) for p in points[points.index(hi):])
                gain = loss
                signals.append(f"{below[0]} is faster through {measured['last_regime_below']}, {above[0]} from {measured['first_regime_above']} "
                               f"(up to {loss:.1f}%): measured crossover near {measured['crossover_tokens']:.0f} tokens")
                recs.append(f"Dispatch by tokens per pass: {below[1] or below[0]} below about {measured['crossover_tokens']:.0f} tokens, "
                            f"{above[1] or above[0]} or cached dense tiles above.")
    # Calibration points: per-format linear fits.
    fits, pairs = fitted_crossovers(ctx.options.get('regime_points'))
    if fits:
        sources.append('regime_points')
        evidence['fits'] = dict(formats=fits, crossovers=pairs)
        seen = [p for p in pairs if p['observed']]
        if seen and status != FOUND:
            best = min(seen, key=lambda p: p['crossover_tokens'])
            status, kind, confidence = FOUND, 'measured', 'medium'
            signals.append(f"fitted crossover: {best['below']} is faster below {best['crossover_tokens']:.0f} tokens, {best['above']} above")
            recs.append(f"Hybrid dispatch at about {best['crossover_tokens']:.0f} tokens per pass: {best['below']} below, {best['above']} above.")
    # Model: bytes saved per expert touch against per-token dequant compute.
    if model and model.experts and model.per_expert and running in FORMATS:
        sources.append('weights')
        k, n, layers = model.active_k, model.experts, model.layers or 1
        tau, tau_basis = None, None
        gemm = next((b for b in (trace or {}).get('buckets') or [] if b.get('name') == 'MoE / expert GEMM'), None)
        dequant = next((b for b in (trace or {}).get('buckets') or [] if b.get('name') == 'MoE / dequant'), None)
        if gemm and trace.get('token_count'):
            sources.append('trace')
            tau = gemm['summed_ms'] / 1000 / (trace['token_count'] * (dig(ctx.weights, 'topk') or NOMINAL_K) * layers)
            tau_basis = 'trace MoE expert GEMM time per routed (token, expert) pair'
        else:
            per_token = dig(ctx.regime_evidence, 'boundary', 'compute_s_per_token')
            if per_token:
                tau, tau_basis = per_token * MOE_GEMM_SHARE / (k * layers), \
                    f'prefill compute per token x {MOE_GEMM_SHARE:.3f} expert-GEMM share (reference 8K trace)'
        omega, omega_basis = DEFAULT_OMEGA, 'assumed'
        if gemm and dequant and gemm.get('summed_ms'):
            omega, omega_basis = dequant['summed_ms'] / gemm['summed_ms'], 'trace dequant kernel time over expert GEMM time'
        elif finite(ctx.options.get('dequant_overhead')):
            omega, omega_basis = ctx.options['dequant_overhead'], 'option'
        low = [key for key, f in FORMATS.items() if f['low_bit']]
        pair = (running, 'MXFP4') if FORMATS[running]['low_bit'] else (min(low, key=lambda key: FORMATS[key]['bpw']), running)
        delta_bpw = FORMATS[pair[1]]['bpw'] - FORMATS[pair[0]]['bpw']
        saving = model.per_expert * delta_bpw / 8 / BW          # seconds of bandwidth saved per expert touched
        step_bytes = layers * k * model.per_expert * delta_bpw / 8
        modeled = dict(low_bit=pair[0], fp4=pair[1], delta_bpw=delta_bpw, saving_us_per_expert_touch=saving * 1e6,
                       decode_bytes_saved_per_step=step_bytes, decode_ms_saved_per_step=1000 * step_bytes / BW,
                       compute_us_per_pair=tau * 1e6 if tau else None, compute_basis=tau_basis,
                       dequant_overhead=omega, dequant_overhead_basis=omega_basis,
                       formula='crossover M solves N x touched(M) x saving = M x k x tau x overhead per MoE layer')
        if tau:
            def solve(w):
                return crossing(lambda m: m * k * tau * w - n * model.touched(m) * saving)
            star = solve(omega)
            modeled.update(crossover_tokens=star, crossover_tokens_per_expert=star * k / n if star else None,
                           low_bit_wins_decode=k * tau * omega < n * model.touched(1) * saving,
                           sensitivity=[dict(dequant_overhead=w, crossover_tokens=solve(w)) for w in OMEGA_SWEEP])
            chunk = dig(node, 'phases', 'iteration_tokens', 'prefill_chunk_p50')
            rows = dig(ctx.regime_evidence, 'prefill', 'segments') or []
            exposed = [r for r in rows if star and min(r['mean_tokens'], chunk or r['mean_tokens']) > star]
            tokens_all = sum(r['mean_tokens'] * r['requests'] for r in rows)
            if exposed and tokens_all:
                per_pass = min(max(r['mean_tokens'] for r in exposed), chunk or math.inf)
                net = per_pass * k * tau * omega - n * model.touched(per_pass) * saving       # seconds per layer per pass
                share = 100 * net * layers / (per_pass * (dig(ctx.regime_evidence, 'boundary', 'compute_s_per_token') or tau * k * layers))
                modeled.update(exposed_token_share_pct=100 * sum(r['mean_tokens'] * r['requests'] for r in exposed) / tokens_all,
                               pass_tokens=per_pass, net_overhead_ms_per_pass=1000 * net * layers, net_overhead_pct_of_pass=share)
                if FORMATS[running]['low_bit'] and share >= MIN_GAIN_PCT and status != FOUND:
                    status, gain = FOUND, share
                    confidence = 'medium' if omega_basis != 'assumed' else 'low'
                    signals.append(f'{running} prefill passes of {per_pass:.0f} tokens sit above the modeled {star:.0f}-token crossover '
                                   f'(net dequant overhead {share:.1f}% of pass time)')
            if star and star > 1:
                recs.append(f"Hybrid dispatch: {pair[0]} below about {star:.0f} tokens per pass ({star * k / n:.0f} tokens per expert), "
                            f"{pair[1]} or cached dense tiles above. Reuse each decoded expert tile across the tokens routed to it.")
            elif star:
                recs.append(f'{pair[1]} is cheaper at every pass size under this model: the dequant overhead exceeds the bytes saved even in decode.')
            else:
                recs.append(f'{pair[0]} keeps its bandwidth advantage at every pass size under this model; no dispatch split needed.')
        else:
            recs.append('Supply a prefill trace or prefill telemetry so the per-pair compute time and the crossover can be solved.')
        if not FORMATS[running]['low_bit']:
            recs.append(f"{running} is running: {pair[0]} would save {size(step_bytes)} per decode step "
                        f"({1000 * step_bytes / BW:.2f} ms at 273 GB/s) while decode stays bandwidth-bound.")
        if omega_basis == 'assumed':
            recs.append('Calibrate the dequant overhead: trace a low-bit prefill (kernels named wht / dequant are split out) '
                        'or pass --regime-points with measured (format, tokens, ms) rows.')
        evidence['modeled'] = modeled
    if not sources:
        why = 'MoE format unknown' if running is None else 'no weight ledger, A/B telemetry or calibration points'
        return [unavailable('moe_format_crossover', 'regime_crossover', 'Regime', 'Quantized MoE format crossover',
                            f'Crossover not computable: {why}',
                            ['Pass --moe-format and --model-dir, compare two nodes with different formats, or supply --regime-points.'],
                            evidence)]
    star = dig(evidence, 'measured_ab', 'crossover_tokens') or dig(evidence, 'modeled', 'crossover_tokens')
    text = signals[0] if signals else (f'crossover near {star:.0f} tokens per pass; observed passes stay on the cheaper side'
                                       if star else 'no crossover inside the modeled range')
    return [finding('moe_format_crossover', 'regime_crossover', 'Regime', 'Quantized MoE format crossover', status, severity,
                    confidence, '; '.join(signals) or 'Format crossover located; current traffic does not justify a dispatch split.',
                    evidence, dict(kind=kind, text=text, gain_pct=gain, metric='prefill_time', unit='%'),
                    recs or ['No dispatch change indicated.'], effort='high', flags=['MOE_FORMAT_DISPATCH'], sources=sorted(set(sources)))]


# ---------------------------------------------------------------- 2. weight bandwidth attribution

def group_of(component):
    if component == 'MoE experts':
        return 'routed_experts'
    if component.startswith('mtp'):
        return 'mtp_draft'
    if component in ('lm_head', 'Q2'):
        return 'lm_head'
    if component.endswith(' shared'):
        return 'shared_experts'
    return {'MoE': 'moe_router_proj', 'GDP': 'gdp_trunk', 'DSA': 'smqa_attention', 'dense': 'dense'}.get(component.split()[0], 'other')


def kv_step_bytes(weights, tokens):
    """KV bytes read per decode step at a context length: index scan over the context plus top-k K/V rows."""
    kv = weights.get('kv') or {}
    if kv.get('layers'):
        rows = min(tokens, kv['topk']) if kv.get('topk') else tokens
        return kv['layers'] * (tokens * (kv.get('index_bytes_per_token') or 0) + rows * (kv.get('kv_bytes_per_token') or 0))
    return (weights.get('kv_bytes_per_token') or 0) * tokens


def attribution(ctx):
    w, model, node = ctx.weights, ctx.model, ctx.node or {}
    if not w:
        return [unavailable('weight_bandwidth_attribution', 'bandwidth_attribution', 'Bandwidth', 'Weight-bandwidth attribution',
                            'No weight ledger in this report',
                            ['Add --model-dir (header-only, no weights are read) to attribute bytes per decode step.'])]
    detail = w.get('active_formats') or {c: {'modeled': b} for c, b in w['active_bytes'].items()}
    passes = model.draft_passes
    groups = {}
    for component, formats in detail.items():
        key = group_of(component)
        times = passes if key == 'mtp_draft' else 1
        g = groups.setdefault(key, dict(bytes=0.0, formats={}, components=[]))
        g['components'].append(component)
        for fmt, b in formats.items():
            if b:
                g['formats'][fmt] = g['formats'].get(fmt, 0) + b * times
                g['bytes'] += b * times
    context, context_basis = ctx.options.get('context_tokens'), 'option'
    if not finite(context):
        context, context_basis = dig(node, 'phases', 'mean_prompt_tokens'), 'telemetry mean prompt tokens'
    if not finite(context):
        context, context_basis = (ctx.trace or {}).get('token_count') or 8192, 'trace token count' if (ctx.trace or {}).get('token_count') else 'default'
    kv = kv_step_bytes(w, context)
    groups['kv_cache'] = dict(bytes=kv, formats={'KV': kv}, components=['KV cache'])
    total = sum(g['bytes'] for g in groups.values())
    rate = lambda b: BW / b if b else None
    rows = sorted((dict(key=k, label=GROUPS[k], bytes=g['bytes'], share_pct=100 * g['bytes'] / total, formats=g['formats'],
                        components=sorted(g['components']), ceiling_without_per_s=rate(total - g['bytes']),
                        gain_if_removed_pct=100 * g['bytes'] / (total - g['bytes']) if total > g['bytes'] else None)
                   for k, g in groups.items() if g['bytes'] > 0), key=lambda r: -r['bytes'])
    per_round = dig(ctx.spec, 'tokens_per_round')
    step_ms, step_source, batch = ctx.decode_step()
    util = min(1.0, model.floor_ms(batch) / step_ms) if step_ms else None
    # Where the next bytes can come from: each (group, format) cell moved to the next denser tier.
    candidates = []
    for r in rows:
        if r['key'] in ('other', 'kv_cache', 'lm_head'):
            continue
        for fmt, b in r['formats'].items():
            tier = NEXT_TIER.get(fmt)
            if not tier:
                continue
            saved = b * (1 - tier[1])
            ceiling = 100 * saved / (total - saved)
            # Only the bandwidth-bound share of the measured step shrinks with the bytes.
            realized = 100 * saved * util / (total - saved * util) if util is not None else None
            candidates.append(dict(group=r['key'], label=r['label'], format=fmt, to_format=tier[0], bytes=b, bytes_saved=saved,
                                   share_of_step_pct=100 * saved / total, new_ceiling_per_s=rate(total - saved),
                                   ceiling_gain_pct=ceiling, effort=tier[2], realized_gain_pct=realized,
                                   gain_per_effort=(realized if realized is not None else ceiling) / EFFORT_WEIGHT[tier[2]]))
    candidates.sort(key=lambda c: -c['bytes_saved'])
    by = {r['key']: r for r in rows}
    trunk = sum(by[k]['bytes'] for k in TRUNK if k in by)
    routed = by.get('routed_experts', {}).get('bytes', 0)
    evidence = dict(bandwidth_gbs=HARDWARE['bandwidth_gbs'], bytes_per_step=total, weight_bytes_per_step=total - kv, kv_bytes_per_step=kv,
                    context_tokens=context, context_basis=context_basis, draft_passes=passes,
                    step_ceiling_per_s=rate(total), tok_s_ceiling=rate(total) * per_round if per_round else None,
                    tokens_per_round=per_round, groups=rows,
                    routed_experts=dict(bytes=routed, share_pct=100 * routed / total),
                    non_moe_trunk=dict(bytes=trunk, share_pct=100 * trunk / total, groups=[k for k in TRUNK if k in by]),
                    lm_head=dict(bytes=by.get('lm_head', {}).get('bytes', 0), share_pct=by.get('lm_head', {}).get('share_pct', 0)),
                    kv_cache=dict(bytes=kv, share_pct=100 * kv / total),
                    kv_sweep=[dict(context_tokens=t, kv_bytes=kv_step_bytes(w, t),
                                   share_pct=100 * kv_step_bytes(w, t) / (total - kv + kv_step_bytes(w, t))) for t in (1024, 8192, 65536, 262144)],
                    next_savings=candidates[:8],
                    measured=dict(round_ms=step_ms, source=step_source, bandwidth_utilization_pct=100 * util) if util is not None else None,
                    note='Weight bytes follow the ledger: one pass per step, uniform routing, pruned top-k. KV is an estimate at the '
                         'stated context length. Activations are not counted.')
    if ctx.target is not w:
        goal = sum(ctx.target['active_bytes'].values())
        evidence['target_profile'] = dict(profile=ctx.target.get('profile'), weight_bytes_per_step=goal, step_ceiling_per_s=rate(goal))
    if not candidates:
        return [finding('weight_bandwidth_attribution', 'bandwidth_attribution', 'Bandwidth', 'Weight-bandwidth attribution', DONE,
                        'low', 'medium', 'Every decode-path weight group is already at its densest modeled tier.', evidence,
                        dict(kind='estimate', text=f'{size(total)} per step, ceiling {rate(total):.1f} steps/s'),
                        ['No denser tier modeled for the remaining bytes.'], sources=['weights'])]
    # Headline lever: best gain per unit of effort. evidence.next_savings stays ordered by bytes saved.
    ordered = sorted(candidates, key=lambda c: -c['gain_per_effort'])
    best = ordered[0]
    gain = best['realized_gain_pct'] if best['realized_gain_pct'] is not None else best['ceiling_gain_pct']
    status = FOUND if best['ceiling_gain_pct'] >= MIN_GAIN_PCT else INFO
    where = 'outside the routed experts' if best['group'] != 'routed_experts' else 'in the routed experts'
    recs = [f"{c['label']}: {c['format']} → {c['to_format']} saves {size(c['bytes_saved'])} per step "
            f"(ceiling {rate(total):.1f} → {c['new_ceiling_per_s']:.1f} steps/s, +{c['ceiling_gain_pct']:.1f}%). "
            + ('Existing INT4 path; gate on KL / NMSE because these tensors were kept at higher precision.' if c['effort'] == 'medium'
               else 'Needs a sub-4-bit kernel for this tensor family; validate quality per layer.')
            for c in ordered[:3]]
    if evidence['kv_cache']['share_pct'] >= 10:
        recs.append(f"KV reads are {evidence['kv_cache']['share_pct']:.0f}% of the step at {context:.0f} context tokens: "
                    'review DSA top-k and index width before shrinking weights further.')
    return [finding('weight_bandwidth_attribution', 'bandwidth_attribution', 'Bandwidth',
                    f"Next bandwidth savings live {where}", status,
                    'high' if best['ceiling_gain_pct'] >= 15 else 'medium', 'medium' if util is not None else 'low',
                    f"Routed experts are {100 * routed / total:.0f}% of {size(total)} per decode step; the non-MoE trunk is "
                    f"{100 * trunk / total:.0f}%, LM head {evidence['lm_head']['share_pct']:.0f}%, KV {evidence['kv_cache']['share_pct']:.1f}%. "
                    f"Best lever per unit of effort: {best['label']} {best['format']} → {best['to_format']}.",
                    evidence,
                    dict(kind='estimate', text=f"−{size(best['bytes_saved'])}/step from {best['label']} ({best['format']} → {best['to_format']}): "
                                               f"ceiling {rate(total):.1f} → {best['new_ceiling_per_s']:.1f} steps/s (+{best['ceiling_gain_pct']:.1f}%)"
                                               + (f", about +{gain:.1f}% realized at {100 * util:.0f}% bandwidth utilization" if util is not None else ''),
                         gain_pct=gain, metric='bytes_per_step', value=best['bytes_saved'], unit='bytes'),
                    recs, effort=best['effort'], flags=['ONLINE_INT4', 'KEEP_ATTN', 'KEEP_LATENT'] if best['format'] == 'BF16' else [],
                    sources=['weights'] + (['telemetry'] if util is not None else []))]


# ---------------------------------------------------------------- 3. MTP / speculative decoding

def draft_cost(ctx):
    option = ctx.options.get('draft_cost')
    if finite(option) and option >= 0:
        return option, 'option'
    model = ctx.model
    if model and model.draft and model.weights_total > model.draft:
        return model.draft / (model.weights_total - model.draft), 'weight ledger: MTP block bytes over one target pass'
    return DEFAULT_DRAFT_COST, 'default assumption'


def draft_depth(ctx):
    spec = ctx.spec
    if not spec or not spec.get('tokens_per_round'):
        reason = ('MTP acceptance is reported without decode rounds or draft depth, so tokens per round are unknown' if spec else
                  dig(ctx.node, 'speculative', 'reason') or dig(ctx.node, 'mtp', 'reason') or 'No speculative decoding telemetry')
        return [unavailable('mtp_draft_depth', 'mtp_efficiency', 'Decode', 'MTP draft depth', reason,
                            ['Expose spec_decode_num_drafts_total and spec_decode_num_accepted_tokens_per_pos_total, '
                             'or record rounds and accepted_per_pos in local telemetry.'])]
    cost, cost_basis = draft_cost(ctx)
    current = max(1, round(spec.get('draft_tokens_per_round') or 1))
    rates = [p['acceptance_pct'] / 100 for p in spec.get('positions') or [] if finite(p.get('acceptance_pct'))]
    measured = len(rates)
    if not rates:
        # Without per-position counters only the mean depth is known: spread it geometrically.
        mean = (spec['tokens_per_round'] - 1) / current
        rates, measured = [mean] * current, 0
    cond = rates[-1] / rates[-2] if len(rates) > 1 and rates[-2] > 0 else rates[-1]
    while len(rates) < current + 2:
        rates.append(rates[-1] * min(1.0, cond))
    table = [dict(k=0, tokens_per_round=1.0, speedup=1.0, projected=False, marginal_acceptance_pct=None)]
    for k in range(1, len(rates) + 1):
        tokens = 1 + sum(rates[:k])
        table.append(dict(k=k, tokens_per_round=tokens, speedup=tokens / (1 + k * cost), projected=k > max(measured, 0) or measured == 0,
                          marginal_acceptance_pct=100 * rates[k - 1]))
    now = table[min(current, len(table) - 1)]
    best = max(table, key=lambda r: r['speedup'])
    gain = 100 * (best['speedup'] / now['speedup'] - 1)
    wasted = 100 * (current - sum(rates[:current])) * cost / (1 + current * cost)
    evidence = dict(source=spec.get('source'), rounds=spec.get('rounds'), rounds_basis=spec.get('rounds_basis'), current_k=current,
                    acceptance_pct=spec.get('acceptance_pct'), tokens_per_round=spec['tokens_per_round'],
                    speculative_efficiency=dict(accepted_per_drafted_pct=spec.get('acceptance_pct'),
                                                speedup_vs_no_mtp=now['speedup'], wasted_step_pct=wasted),
                    positions=spec.get('positions'), per_position_measured=bool(measured),
                    draft_cost_fraction=cost, draft_cost_basis=cost_basis, speedup_by_k=table, best_k=best['k'],
                    gain_vs_current_pct=gain,
                    model='speedup(k) = (1 + sum of acceptance at positions < k) / (1 + k x draft cost fraction)')
    if best['k'] == current or gain < MIN_GAIN_PCT:
        return [finding('mtp_draft_depth', 'mtp_efficiency', 'Decode', f'MTP={current} is at the modeled optimum', DONE, 'low',
                        ctx.telemetry_confidence('medium'),
                        f"{spec['tokens_per_round']:.2f} tokens per round at MTP={current}; no other depth gains {MIN_GAIN_PCT:.0f}% or more.",
                        evidence, dict(kind='measured', text=f"{spec['tokens_per_round']:.3f} tokens per decode round, "
                                                             f"×{now['speedup']:.2f} over no speculation", metric='tokens_per_round',
                                       value=spec['tokens_per_round'], unit='tok'),
                        ['Keep the current draft depth; recheck when acceptance per position shifts.'], effort='low',
                        flags=['MTP_TOKENS'], sources=['telemetry'] + (['weights'] if ctx.model else []))]
    deeper = best['k'] > current
    steps = ', '.join(f"MTP={r['k']} {100 * (r['speedup'] / now['speedup'] - 1):+.1f}%" for r in table[current + 1:best['k'] + 1])
    recs = [(f"Benchmark deeper drafting ({steps} modeled): draft token {best['k']} is projected to be accepted "
             f"{table[best['k']]['marginal_acceptance_pct']:.0f}% of the time against a {100 * cost:.1f}% step cost per draft token."
             if deeper else
             f"Drop to MTP={best['k']}: draft token {current} is accepted only {table[current]['marginal_acceptance_pct']:.0f}% of the time, "
             f"less than its {100 * cost:.1f}% step cost repays."),
            'Confirm with an A/B run at fixed prompts: acceptance beyond the measured positions is a geometric projection.'
            if deeper else 'The saved draft pass also frees its launch overhead at high concurrency.']
    return [finding('mtp_draft_depth', 'mtp_efficiency', 'Decode', f"MTP={best['k']} models faster than MTP={current}", FOUND, 'medium',
                    ctx.telemetry_confidence('low' if deeper or not measured else 'medium'),
                    f"MTP={current} yields {now['tokens_per_round']:.2f} tokens per round (×{now['speedup']:.2f}); "
                    f"MTP={best['k']} models ×{best['speedup']:.2f}.",
                    evidence, dict(kind='estimate', text=f"MTP={best['k']} +{gain:.1f}% decode tok/s over MTP={current} "
                                                         f"(draft cost {100 * cost:.1f}% of a step per draft token)", gain_pct=gain,
                                   metric='decode_tok_s', unit='%'),
                    recs, effort='low', flags=['MTP_TOKENS'], sources=['telemetry'] + (['weights'] if ctx.model else []))]


def concurrency_attribution(ctx):
    spec = ctx.spec
    if not spec:
        reason = dig(ctx.node, 'speculative', 'reason') or dig(ctx.node, 'mtp', 'reason') or 'No speculative decoding telemetry'
        return [unavailable('mtp_concurrency_attribution', 'mtp_efficiency', 'Decode', 'Kernel slowdown vs MTP acceptance by concurrency',
                            reason, ['Expose MTP accepted / drafted counters and num_requests_running, or local samples with running.'])]
    rows = [dict(r) for r in spec.get('decomposition') or []]
    model = ctx.model
    table = spec.get('buckets') or {}
    for r in rows:
        if model and model.experts:
            ref = max(1.0, dig(table, r['reference'], 'running_mean') or 1.0)
            here = max(1.0, dig(table, r['bucket'], 'running_mean') or 1.0)
            base, low, high = dig(table, r['reference'], 'round_ms'), model.floor_ms(ref), model.floor_ms(here)
            # A larger batch touches more experts. The extra weight reads are added to the reference step; when the
            # reference step is below its own floor the model is off, so only the byte ratio is used.
            expected = (base + high - low) / base if base and base >= low else high / low
            r.update(expected_step_ratio=expected, excess_step_ratio=r['step_time_ratio'] / expected,
                     expected_basis='reference step + extra weight reads at 273 GB/s' if base and base >= low else 'weight bytes ratio')
    evidence = dict(source=spec.get('source'), buckets=table, decomposition=rows,
                    acceptance_spread_pp=dig(ctx.node, 'mtp', 'spread_pp'), legacy_variance_flag=dig(ctx.node, 'mtp', 'variance_flag'),
                    note=spec.get('note'))
    if not rows:
        mtp = dig(ctx.node, 'mtp') or {}
        rated = {k: v['acceptance_pct'] for k, v in (mtp.get('buckets') or {}).items()
                 if finite(v.get('acceptance_pct')) and v.get('samples', 0) >= MIN_BUCKET_SAMPLES}
        spread = mtp.get('spread_pp')
        if len(rated) >= 2 and finite(spread) and spread >= VARIANCE_PP:
            # Acceptance by bucket without step timing: the dip is visible, the kernel share is not separable.
            low, high = min(rated, key=rated.get), max(rated, key=rated.get)
            k = ctx.draft_passes()
            gain = 100 * ((1 + k * rated[high] / 100) / (1 + k * rated[low] / 100) - 1)
            evidence.update(acceptance_pct_by_bucket=rated, lowest_bucket=low, draft_tokens_per_round=k, step_time_measured=False)
            return [finding('mtp_concurrency_attribution', 'mtp_efficiency', 'Decode',
                            f'MTP acceptance drops {spread:.0f} pp at {low}', FOUND, 'medium', ctx.telemetry_confidence('medium'),
                            f'Acceptance is {rated[low]:.1f}% at {low} against {rated[high]:.1f}% at {high}. Step time per bucket is not in '
                            'this telemetry, so a kernel slowdown is neither confirmed nor excluded.', evidence,
                            dict(kind='measured', text=f'{spread:.1f} pp acceptance spread; about {gain:.1f}% tokens per round lost at {low}',
                                 gain_pct=gain, metric='acceptance_pct', value=spread, unit='pp',
                                 basis='tokens per round at the best bucket over the lowest bucket'),
                            [f'Check draft-head inputs under batching at {low} (shortlist rows, slicing) before touching kernels.',
                             'Record decode rounds or inter-token latency per sample so step time can be split from acceptance.'],
                            effort='medium', flags=['MTP_SLICE_ROWS'], sources=['telemetry'])]
        return [finding('mtp_concurrency_attribution', 'mtp_efficiency', 'Decode', 'Kernel slowdown vs MTP acceptance by concurrency',
                        INFO, 'low', 'low', f'Need at least {MIN_BUCKET_SAMPLES} timed samples in two concurrency buckets to split step time from acceptance.',
                        evidence, dict(kind='measured', text='fewer than two timed concurrency buckets; no split possible'),
                        ['Run a c1 / c4 / c8+ sweep inside the telemetry window.'], effort='low', sources=['telemetry'])]
    mtp = [r for r in rows if r['cause'] in ('mtp_acceptance', 'mixed') and r['stream_drop_pct'] >= 10]
    kernel = [r for r in rows if r['cause'] == 'step_time' and
              (r['excess_step_ratio'] >= 1.25 if r.get('excess_step_ratio') else (r.get('batch_efficiency_pct') or 100) < 50)]
    worst = max(mtp + kernel, key=lambda r: r['stream_drop_pct'], default=None)
    describe = lambda r: (f"{r['bucket']}: per-stream tok/s {-r['stream_drop_pct']:+.1f}% vs {r['reference']} "
                          f"(step time ×{r['step_time_ratio']:.2f}, tokens per round ×{r['acceptance_ratio']:.2f})")
    if not worst:
        return [finding('mtp_concurrency_attribution', 'mtp_efficiency', 'Decode', 'Throughput tracks concurrency as modeled', INFO,
                        'low', ctx.telemetry_confidence('medium'), '; '.join(describe(r) for r in rows), evidence,
                        dict(kind='measured', text=describe(rows[-1])),
                        ['No kernel regression or acceptance collapse across concurrency buckets.'], effort='low', sources=['telemetry'])]
    recs, gain = [], None
    if worst in kernel:
        title = f"{worst['bucket']} slowdown is step time, not MTP acceptance"
        if worst.get('excess_step_ratio'):
            gain = 100 * (worst['excess_step_ratio'] - 1)
            recs.append(f"Step time at {worst['bucket']} is ×{worst['step_time_ratio']:.2f} of {worst['reference']} where the weight-bandwidth "
                        f"model expects ×{worst['expected_step_ratio']:.2f}: trace a {worst['bucket']} decode step for per-request "
                        'launches, graph breaks and KV scans that scale with batch.')
        else:
            recs.append(f"Aggregate tok/s at {worst['bucket']} reaches only {worst['batch_efficiency_pct']:.0f}% of linear scaling: "
                        'trace a decode step at that concurrency and add --model-dir to compare with the bandwidth model.')
        recs.append('Acceptance is not the cause here: leave MTP settings alone and look at kernels and scheduling.')
    else:
        title = f"{worst['bucket']} dip is MTP acceptance, not a kernel regression"
        gain = worst['stream_drop_pct'] * (worst['mtp_share_pct'] or 0) / 100
        recs.append(f"Tokens per round fall to ×{worst['acceptance_ratio']:.2f} at {worst['bucket']}: check draft-head inputs under batching "
                    '(shortlist rows, slicing) before touching kernels.')
        recs.append('Compare acceptance per position at that concurrency; a lower MTP depth may pay there.')
    return [finding('mtp_concurrency_attribution', 'mtp_efficiency', 'Decode', title, FOUND,
                    'high' if worst in kernel and (worst.get('excess_step_ratio') or 0) >= 1.5 else 'medium',
                    ctx.telemetry_confidence('medium'), '; '.join(describe(r) for r in rows), evidence,
                    dict(kind='measured', text=describe(worst) + (f"; {worst['mtp_share_pct']:.0f}% of the drop is acceptance"
                                                                  if worst['mtp_share_pct'] is not None else ''),
                         gain_pct=min(gain, 100) if gain is not None else None, metric='stream_tok_s', unit='%'),
                    recs, effort='medium', flags=['MTP_SLICE_ROWS'], sources=['telemetry'] + (['weights'] if model else []))]


# ---------------------------------------------------------------- 4. CUDA graph coverage and launch overhead

def graphs(ctx):
    trace, logged = ctx.trace or {}, ctx.startup.get('cuda_graphs') or {}
    launch = trace.get('launch')
    if not launch and not logged.get('mentioned'):
        return [unavailable('cuda_graph_launch_overhead', 'cuda_graph_launch', 'Launch', 'CUDA graph coverage and launch overhead',
                            'No CUDA trace and no graph capture lines in a startup log',
                            ['Capture a decode step with nsys --cuda-graph-trace=node or pass --startup-log.'])]
    signals, recs, sources = [], [], []
    evidence = dict(startup=logged if logged.get('mentioned') else None)
    removable = span = None
    if launch:
        sources.append('trace')
        cpu = trace.get('cpu') or {}
        causes = cpu.get('cause_ms') or {}
        span = (trace.get('gpu_wall_ms') or 0) + (trace.get('idle_ms') or 0)
        tokens = trace.get('token_count')
        decode = bool(tokens) and tokens <= DECODE_TOKENS
        gaps = dict(launch_ms=causes.get('launch_overhead', 0) + causes.get('host_dispatch', 0), sync_ms=causes.get('sync_stall', 0),
                    allocator_ms=causes.get('allocator', 0), unattributed_ms=causes.get('unattributed', 0))
        removable = gaps['launch_ms'] + gaps['sync_ms'] + gaps['allocator_ms']
        share = lambda ms: 100 * ms / span if span else 0.0
        evidence.update(launch=launch, gaps=gaps, gap_percentiles_us=cpu.get('percentiles_us'), span_ms=span, idle_ms=trace.get('idle_ms'),
                        launch_gap_pct=share(gaps['launch_ms']), sync_gap_pct=share(gaps['sync_ms']), removable_ms=removable,
                        removable_pct=share(removable), phase='decode' if decode else 'prefill' if tokens else 'unknown')
        coverage = launch.get('graph_coverage_pct')
        if launch['graph_launches'] and (coverage is not None and coverage < GRAPH_COVERAGE_PCT or launch['eager_inside_graph_span']):
            names = ', '.join(x['name'] for x in (launch['top_uncaptured'] or launch.get('top_eager') or [])[:3])
            signals.append(f"graph breaks: {launch['eager_kernels']} kernels launched outside CUDA graphs ({coverage or 0:.0f}% coverage)")
            recs.append(f"Capture the eager kernels around the graph replays ({names or 'see launch.top_eager'}): each one costs a "
                        'host round trip the graph would remove.')
        elif not launch['graph_launches'] and launch['eager_kernels'] and (decode or share(gaps['launch_ms']) >= LAUNCH_GAP_PCT):
            signals.append(f"no CUDA graph replay: all {launch['eager_kernels']} kernels launched individually"
                           + (' in a decode step' if decode else ''))
            recs.append('Enable CUDA graph capture for this shape (check enforce_eager and the capture size list).')
        if share(gaps['launch_ms']) >= LAUNCH_GAP_PCT:
            signals.append(f"launch overhead: GPU idle {gaps['launch_ms']:.2f} ms ({share(gaps['launch_ms']):.1f}% of span) waiting on kernel launches")
            small = launch['small_kernels']
            recs.append(f"{small['count']} kernels ({small['pct']:.0f}%) run under {small['threshold_us']} µs: fuse them or fold them "
                        'into a captured graph so launch latency stops gating the GPU.')
        if share(gaps['sync_ms']) >= SYNC_GAP_PCT:
            signals.append(f"host/device sync stalls: {gaps['sync_ms']:.2f} ms ({share(gaps['sync_ms']):.1f}% of span) in "
                           f"{launch['sync_calls']} synchronizing calls")
            recs.append('Remove .item() / .cpu() / synchronize calls from the step loop, or move them behind the last kernel.')
    if logged.get('mentioned'):
        sources.append('startup')
        if logged.get('enforce_eager'):
            signals.append('server started with enforce_eager=True: decode runs without CUDA graphs')
            recs.append('Drop enforce_eager for serving; it is only needed for calibration and profiling runs.')
        if logged.get('warnings'):
            signals.append(f"{len(logged['warnings'])} graph capture warning(s) in the startup log")
            recs.append(f"Resolve the capture warnings first: {logged['warnings'][0]}")
        peak, limit = dig(ctx.node, 'concurrency', 'running', 'max'), logged.get('max_capture_size')
        if finite(peak) and limit and peak > limit:
            signals.append(f'uncaptured shapes: concurrency reached {peak:.0f} with graphs captured up to batch {limit}')
            recs.append(f'Extend cudagraph_capture_sizes to cover batch {math.ceil(peak)} or cap max-num-seqs at {limit}.')
            evidence['uncaptured'] = dict(peak_concurrency=peak, max_capture_size=limit)
    if not signals:
        covered = dig(launch, 'graph_coverage_pct')
        status = DONE if (covered or 0) >= GRAPH_COVERAGE_PCT or (not launch and logged.get('captured')) else INFO
        text = (f"{covered:.0f}% of kernels replayed from CUDA graphs, {evidence.get('removable_pct', 0):.1f}% of span in launch/sync gaps"
                if launch else f"graphs captured for {', '.join(logged.get('modes') or ['unknown modes'])}")
        return [finding('cuda_graph_launch_overhead', 'cuda_graph_launch', 'Launch', 'CUDA graph coverage and launch overhead', status,
                        'low', 'medium', 'No graph break, launch stall or sync stall above threshold.', evidence,
                        dict(kind='measured', text=text), ['No action: launch path is within thresholds.'], effort='low', sources=sources)]
    gain = 100 * removable / span if span and removable else None
    return [finding('cuda_graph_launch_overhead', 'cuda_graph_launch', 'Launch', 'CUDA graph coverage and launch overhead', FOUND,
                    'high' if (gain or 0) >= 10 or logged.get('enforce_eager') else 'medium', 'high' if launch else 'medium',
                    '; '.join(signals), evidence,
                    dict(kind='measured', text=(f'{removable:.2f} ms of GPU idle time in launch, sync and allocator gaps ({gain:.1f}% of span)'
                                                if gain is not None else signals[0]), gain_pct=gain, metric='gpu_idle_ms',
                         value=removable, unit='ms'),
                    recs, effort='medium', flags=['CUDAGRAPH_CAPTURE_SIZES', 'ENFORCE_EAGER'], sources=sources)]


# ---------------------------------------------------------------- 5. memory headroom and KV-cache opportunity

def memory(ctx):
    node, budget = ctx.node or {}, ctx.memory
    ram = node.get('host_ram') or {}
    gib = lambda v: v / 2**30 if finite(v) else None
    total = ram.get('mem_total_gib') if finite(ram.get('mem_total_gib')) else gib(budget.get('total'))
    available = ram.get('mem_available_gib') if finite(ram.get('mem_available_gib')) else gib(budget.get('available'))
    low = ram.get('min_available_gib') if finite(ram.get('min_available_gib')) else available
    if not finite(available):
        return [unavailable('memory_headroom_kv', 'memory_headroom', 'Memory', 'Memory headroom and KV-cache opportunity',
                            'No host RAM in this report (MemAvailable / MemTotal)',
                            ['Scrape node_memory_MemAvailable_bytes, or run analyze so /proc/meminfo is read.'])]
    cache, system, kv = node.get('cache') or {}, node.get('system') or {}, node.get('kv_cache') or {}
    pool = cache.get('kv_pool_gib') if finite(cache.get('kv_pool_gib')) else gib(budget.get('kv_virtual'))
    per_token = cache.get('kv_bytes_per_token') or dig(ctx.weights, 'kv_bytes_per_token') or budget.get('kv_bytes_per_token')
    plan = memory_budget.kv_headroom(total, low, pool, per_token)
    now = memory_budget.kv_headroom(total, available, pool, per_token)
    peak, waiting = kv.get('max_pct'), dig(node, 'concurrency', 'waiting', 'max')
    running, preempt = dig(node, 'concurrency', 'running', 'max'), cache.get('preemptions')
    hit, config = dig(cache, 'prefix', 'hit_rate_pct'), cache.get('kv_config') or {}
    ooms = (system.get('oom_kills') or 0) + (system.get('container_oom_killed') or 0)
    binding = (peak or 0) >= 80 or (preempt or 0) > 0 or (waiting or 0) > 0
    evidence = dict(mem_total_gib=total, mem_available_gib=available, min_available_gib=low, usable_ram_gib=HARDWARE['usable_ram_gib'],
                    source=ram.get('source') or 'meminfo', breakdown=ram.get('breakdown'), weights_gib=gib(dig(ctx.weights, 'runtime_bytes')),
                    thresholds=dict(tight_gib=memory_budget.TIGHT_GIB, opportunity_gib=memory_budget.OPPORTUNITY_GIB),
                    headroom=plan, headroom_now=now, kv=dict(pool_gib=pool, bytes_per_token=per_token, usage_max_pct=peak,
                                                             usage_mean_pct=kv.get('mean_pct'), size_tokens=config.get('kv_cache_size_tokens'),
                                                             max_concurrency=config.get('kv_cache_max_concurrency'), binding=binding),
                    prefix_cache=cache.get('prefix'), concurrency=dict(running_max=running, waiting_max=waiting, preemptions=preempt),
                    system=system or None, counter_resets=ctx.resets,
                    scratch_peak_gib=gib(max((budget.get('scratch') or {}).values(), default=None)) if isinstance(budget.get('scratch'), dict) else None)
    sources = ['telemetry'] if ram.get('mem_available_gib') is not None else ['memory']
    if ooms or plan['state'] == 'tight':
        recs = [f"Keep at least {memory_budget.TIGHT_GIB} GiB MemAvailable: shrink --kv-cache-memory-bytes"
                + (f" (now {pool:.0f} GiB)" if pool else '') + ', lower --max-num-seqs or --max-model-len, or move to a denser MoE format.',
                'Long prefill scratch and the cold-load repack both peak above steady state; size for the minimum, not the mean.']
        if ctx.resets and now['state'] != 'tight':
            recs.insert(0, f'The {low:.1f} GiB minimum falls inside a window with {ctx.resets} server restart(s): it is the reload '
                           f'transient (old and new weights plus page cache). Current MemAvailable is {available:.1f} GiB. '
                           'Stop the old server before the new one maps weights.')
        return [finding('memory_headroom_kv', 'memory_headroom', 'Memory', 'Tight host RAM: OOM risk', FOUND, 'high', 'high',
                        (f'{ooms:.0f} OOM kill(s) recorded. ' if ooms else '') + f'MemAvailable fell to {low:.1f} GiB of {total:.1f} GiB '
                        f'(threshold {memory_budget.TIGHT_GIB} GiB).', evidence,
                        dict(kind='measured', text=f'MemAvailable minimum {low:.1f} GiB, {memory_budget.TIGHT_GIB - low:.1f} GiB under the '
                                                   f'{memory_budget.TIGHT_GIB} GiB floor' + (f'; {ooms:.0f} OOM kill(s)' if ooms else ''),
                             metric='mem_available_gib', value=low, unit='GiB'),
                        recs, effort='low', flags=['KV_CACHE_MEMORY_BYTES', 'MAX_NUM_SEQS'], sources=sources)]
    if plan['state'] != 'opportunity':
        return [finding('memory_headroom_kv', 'memory_headroom', 'Memory', 'Host RAM headroom is balanced', INFO, 'low', 'high',
                        f'MemAvailable minimum {low:.1f} GiB: above the OOM floor, below the {memory_budget.OPPORTUNITY_GIB} GiB opportunity mark.',
                        evidence, dict(kind='measured', text=f'{low:.1f} GiB minimum MemAvailable', metric='mem_available_gib', value=low, unit='GiB'),
                        ['No change: headroom covers prefill scratch without stranding RAM.'], effort='low', sources=sources)]
    more = f"+{plan['extra_tokens'] / 1e6:.1f}M cacheable tokens" if plan.get('extra_tokens') else ''
    grow = (f"KV pool {plan['pool_gib']:.0f} → {plan['proposed_pool_gib']:.0f} GiB (×{plan['growth_x']:.1f}{', ' + more if more else ''})"
            if plan.get('proposed_pool_gib') else f"up to {plan['convertible_gib']:.0f} GiB more KV pool{' (' + more + ')' if more else ''}")
    recs = []
    if binding:
        recs.append(f"KV is the binding constraint (peak usage {peak or 0:.0f}%, {preempt or 0:.0f} preemptions, {waiting or 0:.0f} waiting): "
                    f"raise --kv-cache-memory-bytes: {grow}.")
    else:
        recs.append((f'KV pool peaks at {peak:.1f}% so it is not binding at this load. ' if finite(peak) else
                     'KV usage is not reported, so it is unknown whether the pool binds. ')
                    + 'Spend the headroom on concurrency first: raise --max-num-seqs'
                    + (f" (peak running {f'{running:.1f}'.rstrip('0').rstrip('.')})" if finite(running) else '') + ' and re-measure TTFT.')
        recs.append(f"For long-context or multi-tenant traffic, pre-size the pool: {grow}, leaving {plan['reserve_gib']:.0f} GiB reserve.")
    if config.get('enable_prefix_caching') is False:
        recs.append('Prefix caching is off: enable it, the headroom covers the retained blocks.')
    elif finite(hit):
        recs.append(f"Prefix cache hit rate is {hit:.0f}%: a larger pool keeps more prefixes resident; watch hit rate as the pool grows.")
    if finite(config.get('kv_cache_max_concurrency')):
        recs.append(f"The pool holds {config['kv_cache_max_concurrency']:.1f} full-length sequences; grow it or lower --max-model-len "
                    'before admitting more long contexts.')
    return [finding('memory_headroom_kv', 'memory_headroom', 'Memory', f'{low:.0f} GiB host RAM idle: KV-cache and concurrency headroom',
                    FOUND, 'high' if binding else 'medium', ctx.telemetry_confidence('high' if binding else 'medium'),
                    f'MemAvailable never dropped below {low:.1f} GiB of {total:.1f} GiB. After a {plan["reserve_gib"]:.0f} GiB reserve, '
                    f'{plan["convertible_gib"]:.1f} GiB can back KV, concurrency or prefix retention.', evidence,
                    dict(kind='estimate', text=f"{plan['convertible_gib']:.1f} GiB idle beyond the reserve: {grow}",
                         gain_pct=min(100.0, 100 * (plan['growth_x'] - 1)) if binding and plan.get('growth_x') else None,
                         metric='kv_pool_gib', value=plan.get('proposed_pool_gib'), unit='GiB'),
                    recs, effort='low', flags=['KV_CACHE_MEMORY_BYTES', 'MAX_NUM_SEQS', 'ENABLE_PREFIX_CACHING'], sources=sources)]


# ---------------------------------------------------------------- 6. adaptive MoE router and expert load balance

def router(ctx):
    moe, model, w = dig(ctx.node, 'moe') or {}, ctx.model, ctx.weights
    modeled = dict(prune_fraction=w.get('prune'), active_k=model.active_k, nominal_k=w.get('topk')) if w else None
    out = []
    expose = ['Export moe_active_k and moe_distinct_experts_per_step (gauges or _sum/_count) from the router, '
              'or log active_k records to local telemetry.']
    if not moe.get('available'):
        reason = moe.get('reason') or 'MoE router metrics not exposed on this node'
        out.append(unavailable('moe_router_pruning', 'moe_router', 'MoE', 'Adaptive router pruning headroom', reason,
                               expose + (['The roofline uses the modeled pruning fraction until the router reports active_k.'] if w else []),
                               dict(modeled=modeled, trace_slot_grids=dig(ctx.trace, 'slot_grids') or None)))
    else:
        nominal, mean, rate = moe.get('nominal_k') or NOMINAL_K, moe['active_k']['mean'], moe.get('pruning_rate_pct') or 0
        slot = model.routed_all / model.experts if model and model.experts else None      # bytes per active expert slot per step
        evidence = dict(source=moe.get('source'), nominal_k=nominal, active_k=moe['active_k'], pruning_rate_pct=rate,
                        distinct_experts_per_step=moe.get('distinct_experts_per_step'), steps=moe.get('steps'), modeled=modeled,
                        bytes_per_active_slot=slot,
                        ceiling_gain_per_slot_pct=100 * slot / (model.bytes(1) - slot) if slot else None)
        sources = ['telemetry'] + (['weights'] if w else [])
        target = modeled['active_k'] if modeled and modeled['active_k'] < nominal else nominal * .65
        gap = mean - target
        saved = slot * gap if slot and gap > 0 else None
        gain = 100 * saved / (model.bytes(1) - saved) if saved else None
        if rate < PRUNE_ACTIVE_PCT:
            out.append(finding('moe_router_pruning', 'moe_router', 'MoE', 'Adaptive top-k is not pruning', FOUND, 'high',
                               ctx.telemetry_confidence('medium'),
                               f'active_k averages {mean:.2f} of nominal {nominal:g} ({rate:.1f}% pruned).', evidence,
                               dict(kind='estimate', text=(f'{size(saved)} per step at active_k {target:.1f} (+{gain:.1f}% ceiling)' if saved else
                                                           f'{mean - target:.1f} expert slots per token above the {target:.1f} target'),
                                    gain_pct=gain, metric='active_k', value=mean, unit='experts'),
                               ['Enable MOE_ADAPTIVE_TOPK (routing-mass threshold) and confirm active_k drops below nominal.',
                                'Gate on quality: compare logits KL at the pruned top-k before serving.'],
                               effort='low', flags=['MOE_ADAPTIVE_TOPK'], sources=sources))
        elif modeled and gap > .5:
            out.append(finding('moe_router_pruning', 'moe_router', 'MoE', 'Router prunes less than the roofline assumes', FOUND, 'medium',
                               ctx.telemetry_confidence('medium'),
                               f'Measured active_k {mean:.2f} against modeled {target:.2f}: the tok/s ceiling is overstated.', evidence,
                               dict(kind='estimate', text=(f'{size(saved)} per step unclaimed versus the modeled pruning (+{gain:.1f}% ceiling)'
                                                           if saved else f'active_k {gap:.2f} above the model'),
                                    gain_pct=gain, metric='active_k', value=mean, unit='experts'),
                               [f'Re-base the roofline with --prune {1 - mean / nominal:.2f}, or tighten the routing-mass threshold toward '
                                f'active_k {target:.1f}.', 'p95 active_k shows the tail: prune by cumulative mass, not a fixed count.'],
                               effort='low', flags=['MOE_ADAPTIVE_TOPK'], sources=sources))
        else:
            out.append(finding('moe_router_pruning', 'moe_router', 'MoE', 'Adaptive top-k is active', DONE, 'low',
                               ctx.telemetry_confidence('medium'),
                               f'active_k averages {mean:.2f} of {nominal:g} ({rate:.1f}% pruned, p95 {moe["active_k"].get("p95")}).', evidence,
                               dict(kind='measured', text=f'{rate:.1f}% of expert slots pruned'
                                                          + (f'; each further slot is worth {size(slot)} per step' if slot else ''),
                                    metric='pruning_rate_pct', value=rate, unit='%'),
                               ['Further pruning is quality-gated: sweep the routing-mass threshold against KL before lowering active_k.'],
                               effort='medium', flags=['MOE_ADAPTIVE_TOPK'], sources=sources))
    load = moe.get('expert_load')
    if not load:
        out.append(unavailable('moe_expert_balance', 'moe_router', 'MoE', 'Expert load balance',
                               'No per-expert routing counters on this node',
                               ['Export moe_expert_tokens_total{layer,expert} (or expert_counts in local telemetry) to see skew and hot experts.']))
        return out
    skewed = [f'normalized entropy {load["normalized_entropy"]:.3f}'] if load['normalized_entropy'] < SKEW['normalized_entropy'] else []
    if load['max_over_uniform'] >= SKEW['max_over_uniform']:
        skewed.append(f"hottest expert at ×{load['max_over_uniform']:.1f} uniform load")
    if load['top5pct_share_pct'] >= SKEW['top5pct_share_pct']:
        skewed.append(f"top 5% of experts carry {load['top5pct_share_pct']:.0f}% of routed tokens")
    hot = max(1, math.ceil(.05 * load['experts']))
    dense = hot * model.per_expert * 2 if model and model.per_expert else None       # BF16: two bytes per weight
    cache = dict(experts=hot, coverage_pct=load['top5pct_share_pct'], dense_bf16_bytes=dense,
                 dense_bf16_gib=dense / 2**30 if dense else None)
    evidence = dict(load=load, thresholds=SKEW, hot_tile_cache=cache)
    if not skewed:
        out.append(finding('moe_expert_balance', 'moe_router', 'MoE', 'Expert load is balanced', INFO, 'low', 'medium',
                           f"{load['effective_experts']:.0f} effective experts of {load['experts']}; no hotspot above threshold.", evidence,
                           dict(kind='measured', text=f"normalized entropy {load['normalized_entropy']:.3f}, hottest expert ×{load['max_over_uniform']:.1f} uniform",
                                metric='normalized_entropy', value=load['normalized_entropy']),
                           ['Uniform-routing roofline assumptions hold.'], effort='low', sources=['telemetry']))
        return out
    recs = [f"Keep the {hot} hottest experts as decoded tiles: they serve {load['top5pct_share_pct']:.0f}% of routed tokens"
            + (f" for about {size(dense)} in BF16." if dense else '.'),
            'Assign precision by load: protect hot experts, pack cold ones tighter.']
    if load['cold_experts']:
        recs.append(f"{load['cold_experts']} experts received no tokens: check the router load-balancing bias and whether they can be evicted.")
    out.append(finding('moe_expert_balance', 'moe_router', 'MoE', 'Expert routing is skewed', FOUND, 'medium', 'medium',
                       '; '.join(skewed), evidence,
                       dict(kind='measured', text=f"top 5% of experts carry {load['top5pct_share_pct']:.0f}% of routed tokens "
                                                  f"({load['effective_experts']:.0f} effective of {load['experts']})",
                            metric='top5pct_share_pct', value=load['top5pct_share_pct'], unit='%'),
                       recs, effort='high', flags=['MOE_HOT_TILE_CACHE'], sources=['telemetry']))
    return out


# ---------------------------------------------------------------- ranking

def from_legacy(d, weights=None, trace=None):
    """Lift a legacy detectors.detect() row into the ranked schema, with a gain for the ROI score where its evidence allows."""
    confidence, kind, effort = LEGACY.get(d['id'], ('medium', 'estimate', 'medium'))
    e, gain, basis = d.get('evidence') if isinstance(d.get('evidence'), dict) else {}, None, None
    step = sum(weights['active_bytes'].values()) if weights else None
    kernels = (trace or {}).get('summed_kernel_ms')
    if d['id'] == 'weight_bw_waste' and finite(e.get('ceiling_tok_s')) and finite(e.get('production_ceiling_tok_s')) and e['ceiling_tok_s']:
        gain, basis = 100 * (e['production_ceiling_tok_s'] / e['ceiling_tok_s'] - 1), 'modeled tok/s ceiling against the production profile'
    elif d['id'] == 'lm_head_mtp_bw':
        gain, basis = pct(e.get('decode_saved_bytes_per_token'), step), 'modeled bytes saved over bytes per decode step'
    elif d['id'] == 'moe_routing_sparse_w2':
        gain, basis = pct(e.get('pruning_saved_bytes_per_token'), step), 'modeled bytes saved over bytes per decode step'
    elif d['id'] == 'gdp_microkernels_copies' and isinstance(e.get('bucket_ms'), dict):
        ms = sum(v for k, v in e['bucket_ms'].items() if k in ('GDP / conv + pack', 'GDP / norm + gate') and finite(v))
        gain, basis = pct(ms, kernels), 'kernel-time share of the targeted buckets (upper bound)'
    elif d['id'] == 'sm121_tiling_act_math':
        gain, basis = pct(e.get('clamped_relu2_ms'), kernels), 'kernel-time share of the activation kernels (upper bound)'
    elif d['id'] in GUARDS:
        gain, basis = SEVERITY_GAIN['low'], 'measurement guard, not a speedup'
    return finding(d['id'], 'legacy', d.get('category', 'Legacy'), d.get('title', d['id']), d.get('status', INFO),
                   d.get('severity', 'medium'), confidence, d.get('summary', ''), d.get('evidence'),
                   dict(kind=kind, text=d.get('estimated_impact') or d.get('summary') or 'see evidence', gain_pct=gain,
                        basis=basis if gain is not None else None),
                   [d['recommendation']] if d.get('recommendation') else [], effort=effort, flags=d.get('flags') or (),
                   sources=['legacy detectors'])


def score(f):
    if f['status'] != FOUND:
        return 0.0
    gain = f['impact'].get('gain_pct')
    gain = SEVERITY_GAIN.get(f['severity'], 3.0) if gain is None else min(max(gain, 0.0), 100.0)
    bonus = MEASURED_BONUS if f['impact']['kind'] == 'measured' else 1.0
    return round(gain * CONFIDENCE_WEIGHT.get(f['confidence'], .4) * bonus / EFFORT_WEIGHT.get(f['effort'], 2.0), 2)


def rank(findings):
    """Sort by status, ROI, severity; assign ``roi_score`` and ``priority_rank``."""
    for f in findings:
        f['roi_score'] = score(f)
    findings.sort(key=lambda f: (STATUS_ORDER.get(f['status'], 9), -f['roi_score'], SEVERITY_ORDER.get(f['severity'], 9), f['id']))
    for i, f in enumerate(findings, 1):
        f['priority_rank'] = i
    return findings


DETECTORS = ((regime, 'decode_prefill_regime', 'regime_crossover'), (crossover, 'moe_format_crossover', 'regime_crossover'),
             (attribution, 'weight_bandwidth_attribution', 'bandwidth_attribution'), (draft_depth, 'mtp_draft_depth', 'mtp_efficiency'),
             (concurrency_attribution, 'mtp_concurrency_attribution', 'mtp_efficiency'),
             (graphs, 'cuda_graph_launch_overhead', 'cuda_graph_launch'), (memory, 'memory_headroom_kv', 'memory_headroom'),
             (router, 'moe_router_pruning', 'moe_router'))


def detect(report, target=None):
    """Run every detector family. A detector that raises is reported as UNAVAILABLE instead of aborting the report."""
    ctx = Context(report, target)
    out = []
    for fn, key, family in DETECTORS:
        try:
            rows = fn(ctx)
        except Exception as e:  # noqa: BLE001 - partial or foreign reports must not break the ranking
            rows = [unavailable(key, family, 'Internal', f"{key.replace('_', ' ')} (detector failed)",
                                f'{type(e).__name__}: {e}', ['Malformed input for this detector; the other detectors still ran.'])]
        if fn is regime:
            ctx.regime_evidence = rows[0]['evidence']
        out += rows
    return out


def optimize(report, target=None):
    """Ranked optimization list for a report: new detector families plus the legacy detectors."""
    rows = detect(report, target)
    weights = report.get('weights') if isinstance(report.get('weights'), dict) and report['weights'].get('active_bytes') else None
    trace = report.get('trace') if isinstance(report.get('trace'), dict) else None
    legacy = {d['id']: d for d in report.get('detectors') or [] if isinstance(d, dict) and d.get('id')}
    dropped = set()
    for f in rows:
        old, strong = SUPERSEDES.get(f['id'], (None, False))
        # The new family replaces its legacy row unless that row is DETECTED and the new one says less.
        if old in legacy and f['status'] != MISSING and (legacy[old].get('status') != FOUND or (strong and f['status'] == FOUND)):
            dropped.add(old)
    rows += [from_legacy(d, weights, trace) for key, d in legacy.items() if key not in dropped]
    rank(rows)
    count = lambda status: sum(f['status'] == status for f in rows)
    mon = report.get('monitoring') if isinstance(report.get('monitoring'), dict) else {}
    out = dict(schema=SCHEMA, hardware=HARDWARE, node=dig(mon, 'node', 'label'),
               inputs={k: bool(report.get(k)) for k in ('weights', 'trace', 'startup', 'memory', 'monitoring')},
               findings=rows,
               summary=dict(total=len(rows), detected=count(FOUND), mitigated=count(DONE), info=count(INFO), unavailable=count(MISSING),
                            measured=sum(f['impact']['kind'] == 'measured' for f in rows if f['status'] == FOUND),
                            estimated=sum(f['impact']['kind'] == 'estimate' for f in rows if f['status'] == FOUND),
                            top=[f['id'] for f in rows if f['status'] == FOUND][:3], superseded_legacy=sorted(dropped)),
               ranking=dict(formula='roi_score = min(gain %, 100) x confidence x measured bonus / effort; findings without a '
                                    'quantified gain use the severity default',
                            confidence=CONFIDENCE_WEIGHT, effort=EFFORT_WEIGHT, severity_gain=SEVERITY_GAIN, measured_bonus=MEASURED_BONUS))
    if mon.get('ab') and isinstance(mon['ab'].get('b'), dict):
        peer = optimize(dict(monitoring=dict(node=mon['ab']['b'])))
        out['peer'] = dict(node=peer['node'], findings=peer['findings'], summary=peer['summary'])
    return out


def annotate(detectors, optimizations):
    """Copy rank, ROI and confidence onto the legacy detector rows (additive keys only)."""
    ranked = {f['id']: f for f in optimizations['findings']}
    for d in detectors:
        f = ranked.get(d.get('id'))
        if f:
            d.update(detector=f['detector'], confidence=f['confidence'], roi_score=f['roi_score'], priority_rank=f['priority_rank'],
                     impact_basis=f['impact']['kind'], recommendations=f['recommendations'])
    return detectors


def measured_only(optimizations):
    """Measured-only view: drop findings whose impact is a model estimate and re-rank."""
    rows = [f for f in optimizations['findings'] if f['impact']['kind'] == 'measured']
    dropped = [f['id'] for f in optimizations['findings'] if f['impact']['kind'] != 'measured']
    rank(rows)
    count = lambda status: sum(f['status'] == status for f in rows)
    optimizations.update(findings=rows, measured_only=True, dropped_estimates=dropped,
                         summary=dict(optimizations['summary'], total=len(rows), detected=count(FOUND), mitigated=count(DONE),
                                      info=count(INFO), unavailable=count(MISSING), estimated=0,
                                      measured=count(FOUND), top=[f['id'] for f in rows if f['status'] == FOUND][:3]))
    return optimizations


def table(optimizations, limit=None, recommendations=1):
    """Plain-text ranked list for CLI output."""
    rows = optimizations['findings'][:limit] if limit else optimizations['findings']
    s = optimizations['summary']
    lines = [f"Ranked optimizations{' · ' + optimizations['node'] if optimizations.get('node') else ''} · "
             f"{s['detected']} detected ({s['measured']} measured, {s['estimated']} estimated), {s['mitigated']} mitigated, "
             f"{s['info']} info, {s['unavailable']} unavailable",
             f"{'#':>2} {'ROI':>6} {'Status':11} {'Sev':6} {'Conf':6} {'Effort':6} Finding"]
    for f in rows:
        lines.append(f"{f['priority_rank']:>2} {f['roi_score']:>6.2f} {f['status']:11} {f['severity']:6} {f['confidence']:6} "
                     f"{f['effort']:6} {f['title']}")
        lines.append(f"{'':9} {f['estimated_impact']}")
        if f['status'] == FOUND:
            lines += [f"{'':9} → {r}" for r in f['recommendations'][:recommendations]]
    return lines
