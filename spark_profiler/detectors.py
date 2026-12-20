"""Offline scenario estimates and independent observations from the supplied capture."""
import re

FOUND, DONE, INFO = "DETECTED", "MITIGATED", "INFO"


def rank_layers(layers, scores):
    rates = {}
    for layer in layers:
        i = layer['layer_idx']
        score = scores.get(str(i), scores.get(f'L{i:02d}'))
        if isinstance(score, dict):
            score = score.get('delta_kl', score.get('kl',score.get('nmse')))
        if isinstance(score, (float, int)) and layer['delta_mib'] > 0:
            rates[i] = score / (layer['delta_mib'] * 2**20 / 1e9)
    return sorted(rates, key=rates.get, reverse=True)


def detect(report, target=None):
    w, t = report['weights'], report['trace']
    target = target or w
    s, m = report.get('startup', {}), report.get('memory', {})
    rows = t['rows']
    names = '\n'.join(r['name'] for r in rows)
    names = re.sub(r'\(unsigned int\)(\d+)',r'\1u',names).replace('(bool)0','false')
    times = {b['name']: b['summed_ms'] for b in t['buckets']}
    results = []

    def add(key, category, title, status, severity, flags, evidence, summary, impact, advice):
        results.append(dict(id=key, category=category, title=title, status=status,
                            severity=severity, flags=flags.split(), evidence=evidence,
                            summary=summary, estimated_impact=impact, recommendation=advice))

    formats = w['formats']
    fp3 = 'FloatingPointType<3u, 0u, 2u>' in names
    int4 = 'IntegerType<false, 4u>' in names
    w25 = bool(re.search(r'wht|w25|ldlq', names, re.I))
    low_bit = next((f for f in ('fp3-H64', 'W25-WHT64') if f in formats), None)
    packed = bool(low_bit) and 'INT4' in formats
    confirmed = int4 and (fp3 or w25 or s.get('fp3'))
    saved = w['on_disk_bytes'] - target['runtime_bytes']
    speedup = target['ceiling'] / w['ceiling']
    add('weight_bw_waste', 'Weights', 'Weight bandwidth', FOUND if not packed else DONE if confirmed else INFO, 'high',
        'ONLINE_INT4 MOE_3BIT_MODE=fp3 MOE_3BIT_HADAMARD=64',
        dict(checkpoint_bytes=w['on_disk_bytes'], runtime_bytes=w['runtime_bytes'],
             production_saved_bytes=saved, formats=list(formats),
             bytes_per_token=sum(w['active_bytes'].values()), production_bytes_per_token=sum(target['active_bytes'].values()),
             ceiling_tok_s=w['ceiling'], production_ceiling_tok_s=target['ceiling'],
             trace_fp3=fp3,
             trace_int4=int4, startup_fp3_markers=len(s.get('fp3', []))),
        f"Modeled {'W25' if low_bit == 'W25-WHT64' else 'fp3'} experts and INT4 projections." if packed else 'Higher precision weights increase decode traffic.',
        f'{saved/1e9:.6f} GB below checkpoint' if packed else f'{speedup:.3f}× production ceiling vs stock',
        'Validate quantization quality. The 273 GB/s estimate includes routing and head settings.')

    lab = w['comparison']
    moe = [l for l in w['layers'] if 'ordinal' in l]
    scores = lab['local_scores'] or {}
    ranked = rank_layers(moe, scores)
    metric = 'NMSE' if any(isinstance(v,dict) and 'nmse' in v for v in scores.values()) else 'KL'
    current = lab['current_global']
    if not ranked:
        audit_status = FOUND
    elif set(ranked[:len(current)]) != set(current):
        audit_status = FOUND if len(ranked) >= len(current) else INFO
    else:
        audit_status = DONE if len(ranked) == len(moe) else INFO
    add('layer_quant_sensitivity', 'Quality', 'Layer protection', audit_status,
        'medium', 'MOE_3BIT_PROTECT_LAYERS',
        dict(**lab, **{'ranked_by_'+metric.lower()+'_per_gb':ranked},
             precision={l['layer_idx']: 'MXFP4' if l['layer_idx'] in current else 'fp3' for l in moe}, promotion_mib={l['layer_idx']:l['delta_mib'] for l in moe}),
        f'Compare protected global indices with local {metric} ranking.' if ranked else 'No local KL ranking. Reference indices may include non-MoE layers.',
        f"{lab['delta_mib']:+g} MiB for candidate set",
        'Audit Hessian, NMSE and delta KL before changing the protection budget.')

    head = w['tensors']['output.weight']
    vocab, dim = head['shape']
    base = 2*vocab*dim
    full = target['components']['lm_head']['runtime_bytes']
    decode = target['active_bytes']['lm_head'] + target['active_bytes'].get('Q2', 0)
    optimized = head['format']=='INT4' and w['shortlist']<vocab and 'Q2' in formats
    add('lm_head_mtp_bw', 'Decode', 'LM head and MTP', DONE if optimized else FOUND, 'high',
        'INT4_LM_HEAD MTP_HEAD_SHORTLIST Q2_HEAD MTP_SLICE_ROWS',
        dict(vocab=vocab, dim=dim, bf16_bytes=base, profile_head_bytes=head['runtime_bytes'],
             production_int4_with_scales=full, production_shortlist_rows=target['shortlist'],
             production_shortlist_bytes=target['active_bytes']['lm_head'], production_q2_bytes=decode-target['active_bytes']['lm_head'],
             prefill_saved_bytes_per_pass=base-full, decode_saved_bytes_per_token=base-decode,
             trace_full_shape=f'Shape<0u, {vocab}u, {dim}u>' in names,
             trace_head_ms=times.get('LM head / Q2 / MTP')),
        'Production model uses one full INT4 prefill pass and shortlist plus auxiliary Q2 in decode.',
        f'{(base-decode)/1e6:.3f} MB/token vs BF16', 'Check shortlist recall and draft acceptance.')

    k, prune = w['topk'], w['prune']
    grids = t.get('slot_grids', {})
    slots = k * (t.get('token_count') or 0)
    dense = any('process_input_kernel' in g and g.endswith(f'[{slots}, 1, 1]') for g in grids)
    delta = sum(target['unpruned_bytes'].values())-sum(target['active_bytes'].values())
    add('moe_routing_sparse_w2', 'MoE', 'Expert routing and W2 slots', FOUND if dense or not prune else INFO,
        'high', 'MOE_ADAPTIVE_TOPK SPARSE_W2',
        dict(active_slots=k*(1-prune), pruned_slots=k*prune, routing_mass=report.get('profile',{}).get('routing_mass'),
             trace_grids=grids, full_slot_prep_grid=dense, production_unpruned_tok_s=target['unpruned_ceiling'],
             production_pruned_tok_s=target['ceiling'], pruning_saved_bytes_per_token=delta),
        'Full slot grid observed. Grid size cannot prove whether masked slots exit early.' if dense else 'Slot counts use the modeled pruning fraction.',
        f'{delta/1e6:.3f} MB/token from production pruning',
        'Measure routing mass and check for topk_ids == -1 skips in W2 prep and activation.')

    gdp = {key:v for key,v in times.items() if key.startswith('GDP')}
    count = sum(t['bucket_counts'][key] for key in gdp)
    copies = [r for r in rows if re.search('copy|transpose|memcpy', r['name'], re.I)]
    pack = gdp.get('GDP / conv + pack',0)+gdp.get('GDP / norm + gate',0)
    add('gdp_microkernels_copies','GDP','GDP fusion and copies',FOUND if pack or copies else INFO,'medium',
        'FAST_GDP_DECODE GDP_DECODE_FUSE_GATES GDP_PREFILL_PACK_QK GDP_FLA_PREFILL_CHECKPOINT GDP_PREFILL_FUSE GDP_PREFILL_ZERO_COPY GDP_PREFILL_CONV_PACK',
        dict(kernel_count=count, mean_us=sum(gdp.values())*1000/count if count else None,
             bucket_ms=gdp, trace_gaps_over_5us=t['cpu']['gap_count'], trace_copy_candidates_ms={r['name']:r['summed_ms'] for r in copies}),
        'Copy and gap counts cover the entire trace. Verify redundancy before removing copies.',
        f'{pack:.3f} ms conv/pack and norm/gate', 'Benchmark fusion and zero-copy layouts against GPU wall time.')

    rates = [r['effective_gbs_summed'] for r in rows if 'humming' in r['name'] and r.get('effective_gbs_summed') is not None]
    act = sum(r['summed_ms'] for r in rows if '_clamped_relu2' in r['name'])
    slow = sum(rate<273*.5 for rate in rates)
    add('sm121_tiling_act_math','MoE','SM121 tiling and activation',FOUND if slow or act>.05*t['summed_kernel_ms'] else INFO,
        'medium','HUMMING_MOE_TUNE=sm121_v2 HUMMING_MXFP8_TILE_FIX FAST_MOE_ACT',
        dict(humming_activation_GB_s=rates, below_half_peak=slow, clamped_relu2_ms=act),
        'Screen for <50% peak estimated activation bandwidth or >5% activation time. GEMMs may be compute bound.',
        f'{act:.3f} ms activation (summed)', 'Benchmark tile choices and fast math with numerical checks.')

    overlap = t['total_overlap_ms']
    add('pdl_overlap_guard','Concurrency','Concurrent kernel overlap',FOUND if t['overlap_ratio']>.02 else INFO,
        'high','',dict(overlap_ms=overlap, summed_ms=t['summed_kernel_ms'], gpu_wall_ms=t['gpu_wall_ms'], top_pairs=t['pairs'][:5]),
        'Concurrent work can hide kernel savings. Intervals alone do not establish PDL.',
        f"{overlap:.3f} ms overlap ({t['overlap_ratio']:.2%})", 'Prioritize exclusive time and remeasure interval union.')

    available = m.get('available')
    cold = s.get('total_s')
    pressure = available is not None and available<20e9
    add('unified_mem_cold_load','System','Unified memory and cold load',
        FOUND if pressure or (cold or 0)>30 or (s.get('repack_window_s') or 0)>10 else INFO,
        'high' if pressure else 'medium','',
        dict(memory={key:m.get(key) for key in ('available','cached','kv_virtual','kv_committed','kv_used_estimate','scratch')}, startup=s),
        'Check available memory below 20 GB, startup over 30 s or repack window over 10 s.',
        f'{cold:g} s cold load' if cold is not None else 'Cold load unavailable',
        'Review KV commitment and cache packed weights. Marker intervals include other setup.')
    node = (report.get('monitoring') or {}).get('node')
    if node:
        serving(node, add)
    return results


def serving(node, add):
    """Detectors over live serving telemetry. Emitted only when the report carries monitoring data."""
    mtp = node.get('mtp') or {}
    buckets = mtp.get('buckets') or {}
    add('mtp_concurrency_variance','Decode','MTP acceptance by concurrency',
        FOUND if mtp.get('variance_flag') else INFO,'medium','MTP_SLICE_ROWS',
        dict(source=mtp.get('source'),overall=mtp.get('overall'),spread_pp=mtp.get('spread_pp'),
             lowest_bucket=mtp.get('lowest_bucket'),buckets={k:v.get('acceptance_pct') for k,v in buckets.items()}),
        mtp.get('interpretation') or mtp.get('reason','No MTP telemetry'),
        f"{mtp['spread_pp']:.1f} pp spread across c1/c4/c8+" if mtp.get('spread_pp') is not None else 'Spread unavailable',
        'Compare tok/s dips against bucket acceptance before attributing them to kernels.')
    ttft, ram = node.get('ttft') or {}, node.get('host_ram') or {}
    segs = ttft.get('segments') or {}
    short, long = (segs.get('<1K') or {}).get('p95_ms'), (segs.get('>8K') or {}).get('p95_ms')
    slow = short and long and long > 4*short
    tight = (ram.get('min_available_gib') or ram.get('mem_available_gib') or 1e9) < 20
    add('long_prefill_ram','System','Long-context prefill vs host RAM',
        FOUND if slow or tight else INFO,'high' if tight else 'medium','',
        dict(source=ttft.get('source'),segments=segs,host_ram=ram),
        'Screen for >8K p95 TTFT above 4× the <1K p95, or less than 20 GiB MemAvailable.',
        f'>8K p95 {long:.0f} ms vs <1K {short:.0f} ms' if short and long else 'Segmented TTFT unavailable',
        'Weigh weight format bytes against KV and scratch headroom for long prompts.')
