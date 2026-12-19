"""Measured-only views for node-level GB10 captures."""
from math import fsum


def protection(scores, startup):
    pattern = scores['provenance']['pattern']
    rows = []
    block = -1
    fp3 = {r['log_layer'] for r in startup['fp3']}
    for g,c in enumerate(pattern):
        if c in 'M*':
            block += 1
        if c == 'E':
            r = scores[str(g)]
            assert r['ordinal']==len(rows) and r['checkpoint_layer']==g-1
            rows.append(dict(ordinal=len(rows),pattern=g,block=block,
                             production='fp3' if block in fp3 else 'MXFP4',
                             **{k+'_'+m:v for k in ('w13','w2','output') for m,v in r[k].items()},
                             per_GB=r['nmse_per_GB'],per_GiB=r['nmse_per_GiB']))
    assert len({scores[str(r['pattern'])]['delta_bytes'] for r in rows})==1
    cost = scores[str(rows[0]['pattern'])]['delta_bytes']
    ranked = sorted(rows,key=lambda r:-r['per_GB'])
    sets = []
    def add(name,selected,excluded=()):
        selected=sorted(selected,key=lambda r:r['ordinal'])
        sets.append(dict(name=name,ordinals=[r['ordinal'] for r in selected],
                         global_E=[r['pattern'] for r in selected],blocks=[r['block'] for r in selected],
                         excluded_global=list(excluded),GiB=len(selected)*cost/2**30,
                         recovered_NMSE=fsum(r['output_nmse'] for r in selected)))
    locked=[r for r in rows if r['block']>=28]
    eligible=[r for r in ranked if r not in locked]
    add('Production observed',[r for r in rows if r['production']=='MXFP4'])
    add('Literal ordinals 0,1,26,27',[rows[i] for i in (0,1,26,27)])
    add('Ordinals 2–8',rows[2:9])
    for name,indices in [('Global L2–8',range(2,9)),('Reference global',[3,4,5,7,10,12,32,33])]:
        add(name,[r for r in rows if r['pattern'] in indices],[i for i in indices if pattern[i]!='E'])
    for n in (4,6,7,8,9,10):
        add(f'Best unrestricted {n}',ranked[:n])
        if n>=len(locked):
            add(f'Best deployable {n}',locked+eligible[:n-len(locked)])
    for s in sets:
        s['vs_prod_NMSE']=s['recovered_NMSE']-sets[0]['recovered_NMSE']
        s['vs_prod_GiB']=s['GiB']-sets[0]['GiB']
    return dict(ranking=ranked,sets=sets,delta_bytes=cost,
                note='Sum of local routed-output NMSE removed versus all FP3, with fixed calibration inputs. This does not measure end-to-end KL. Cost is packed tensor payload. The reference runtime reads decoder blocks. Blocks >=28 stay MXFP4. For deployable sets pass only blocks below 28, or none for an empty list.')


def measured(report,request):
    w,t,s,m=(report[k] for k in ('weights','trace','startup','memory'))
    scores=w['comparison']['local_scores']
    lab=protection(scores,s) if scores else {}
    report['weights']=dict(profile=w['profile'],comparison=lab,layers=lab.get('ranking',[]))
    report['memory']={k:m[k] for k in ('total','available','cached','free','other_including_model')}
    report['live']=request
    for row in t['rows']+t['buckets']:
        for k in list(row):
            if k.startswith(('estimated','effective_gbs')) or k.endswith('_peak_pct') or k=='bottleneck':
                del row[k]
    t['traffic_note']='Nsight CUDA node timing has no DRAM byte counters. Nsight reported insufficient privilege for GB10 GPU metrics. GB/s and utilization of the 273 GB/s reference are unavailable. Kernel concurrency alone cannot prove PDL.'
    for d in report['detectors']:
        key=d['id']
        e=d['evidence']
        if key=='weight_bw_waste':
            d.update(summary='Kernel signatures and startup records',estimated_impact='',
                     recommendation='Validate quantization quality on calibration prompts.',
                     evidence={k:e[k] for k in ('trace_fp3','trace_int4','startup_fp3_markers')})
        elif key=='layer_quant_sensitivity':
            d.update(summary=lab.get('note','No local measurements'),estimated_impact='',
                     evidence=lab.get('sets',[]),recommendation='Compare deployable block sets in Protection Lab.')
        elif key=='lm_head_mtp_bw':
            d.update(summary='Manifest enables INT4, Q2 and MTP shortlist.',estimated_impact='',
                     evidence={k:e[k] for k in ('vocab','dim','production_shortlist_rows')})
        elif key=='moe_routing_sparse_w2':
            d.update(summary='Launch grids alone cannot establish masked slot work.',estimated_impact='',
                     evidence=dict(grids=t['slot_grids']))
        elif key=='sm121_tiling_act_math':
            d.update(summary='Activation timing only. DRAM counters unavailable.',
                     evidence=dict(clamped_relu2_ms=e['clamped_relu2_ms']))
        elif key=='unified_mem_cold_load':
            d['evidence']=dict(memory=report['memory'],startup=s)
