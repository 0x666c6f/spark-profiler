"""Header-only inventory and explicit packed payload model."""
import json
import math
import re
import struct
from collections import Counter
from pathlib import Path

MIB = 2**20
REFERENCE = (3,4,5,7,10,12,32,33)
# Routed-expert repack relative to the MXFP4 checkpoint payload (4-bit elements, one scale byte per 32).
# name -> (format label, weight bytes numerator, denominator, scale bytes multiplier)
MOE_FORMATS = dict(fp3=('fp3-H64',3,4,1),      # 3-bit FP3 + Hadamard 64, checkpoint scales kept
                   W25=('W25-WHT64',9,16,0),   # 2.25 bpw WHT64 + LDLQ, scales folded into the budget
                   MXFP4=('MXFP4',1,1,1),      # Humming MXFP4 as stored
                   NVFP4=('NVFP4',1,1,2))      # E2M1 with one FP8 scale per 16


def headers(root):
    index = json.loads((root/'consolidated.safetensors.index.json').read_text())
    remaining = index['weight_map']
    total = 0
    for file in sorted(root.glob('consolidated-*.safetensors')):
        with file.open('rb', buffering=0) as stream:
            size, = struct.unpack('<Q', stream.read(8))
            if size > 100_000_000:
                raise ValueError('Invalid header size')
            data = json.loads(stream.read(size))
        data.pop('__metadata__', None)
        offset = 0
        for name, item in sorted(data.items(), key=lambda x:x[1]['data_offsets']):
            start, end = item['data_offsets']
            if remaining.pop(name) != file.name or start != offset or end < start:
                raise ValueError(name)
            offset = end
            total += end-start
            yield name, item['shape'], item['dtype'], end-start
        if offset+8+size != file.stat().st_size:
            raise ValueError(file)
    if remaining or total != index['metadata']['total_size']:
        raise ValueError('Index and shard sizes disagree')


def ledger(root, protect=(0,1,26,27), prune=.35, scores=None, candidate=REFERENCE,
           shortlist=40704, mtp=True, q2=True, profile="prod", moe_format=None):
    root = Path(root)
    moe_format = moe_format or 'fp3'
    if moe_format not in MOE_FORMATS:
        raise ValueError(f'Unknown MoE format {moe_format!r} (use one of {", ".join(MOE_FORMATS)})')
    label,num,den,scale = MOE_FORMATS[moe_format]
    p = json.loads((root/'params.json').read_text())
    pattern = p['hybrid_layer_pattern']
    experts = [i for i,c in enumerate(pattern) if c=='E']
    if profile == "stock":
        protect, prune, shortlist, q2 = tuple(range(len(experts))), 0, p["vocab_size"], False
    if not set(protect)<=set(range(len(experts))) or not 0<=prune<=1 or not 0<shortlist<=p['vocab_size']:
        raise ValueError('Invalid ordinal, pruning fraction or shortlist')
    ratio = p['moe']['num_experts_per_tok']/p['moe']['num_experts']
    layers = [dict(layer_idx=i,layer_kind=dict(M='GDP',E='MoE').get(c,'DSA' if c=='*' else 'dense'),
                   on_disk_bytes=0,runtime_bytes=0,formats=Counter()) for i,c in enumerate(pattern)]
    tensors, formats, components = {}, {}, {}
    active, full = Counter(), Counter()
    detail = {}
    elements = 0
    for name, shape, dtype, disk in headers(root):
        match = re.match(r'layers\.(\d+)\.(.*)',name)
        source = idx = None
        if match:
            source = idx = int(match[1])
            # Fused checkpoint blocks house both attention and the following E.
            if pattern[idx:idx+2].endswith('E') and pattern[idx]!='E' and not match[2].startswith('attention'):
                idx += 1
            kind = layers[idx]['layer_kind']
        elif name.startswith('mtp'):
            kind = 'mtp'
        elif name.startswith(('vision','patch','pre_mm')):
            kind = 'vision'
        else:
            kind = {'output.weight':'lm_head','tok_embeddings.weight':'embed'}.get(name,'final')
        routed = '.experts.' in name
        comp = kind
        if routed:
            comp += ' experts'
        elif '.shared_experts.' in name:
            comp += ' shared'
        elif '.gate.' in name or 'router' in name:
            comp += ' router'
        elif 'indexer' in name:
            comp += ' indexer'
        n = math.prod(shape)
        fmt, size = 'BF16', 2*n
        if (kind=='mtp' and not mtp) or name.endswith('qscale_weight'):
            fmt,size = 'excluded',0
        elif routed:
            fmt,size = 'MXFP4',disk
            if kind=='MoE':
                ordinal = experts.index(idx)
                row = layers[idx]
                row['ordinal'] = ordinal
                row['mxfp4_mib'] = row.get('mxfp4_mib',0)+disk/MIB
                packed = n*num//den if name.endswith('.weight') else n*scale
                # Legacy key: packed size of the selected sub-4-bit format (fp3 by default).
                row['fp3_mib'] = row.get('fp3_mib',0)+packed/MIB
                row['packed_format'] = label
                if name.endswith('.weight'):
                    elements += 2*n if dtype=='U8' else n
                if ordinal not in protect and label!='MXFP4':
                    fmt,size = label,packed
        elif len(shape)==2 and 'router' not in comp and 'conv' not in name:
            if profile != "stock" and (kind in ("GDP","dense","lm_head") or "shared" in comp):
                fmt,size = 'INT4',math.ceil(n/2)+2*math.ceil(n/128)
            elif 'indexer' in name or '.wk.' in name or '.wv.' in name:
                fmt,size = 'FP8',n
        tensors[name] = dict(shape=shape,on_disk_dtype=dtype,on_disk_bytes=disk,
                             checkpoint_idx=source,layer_idx=idx,layer_kind=kind,
                             component=comp,format=fmt,runtime_bytes=size)
        if idx is not None:
            row = layers[idx]
            row['runtime_bytes'] += size
            row['on_disk_bytes'] += disk
            row['formats'][fmt] += size
        for group,key in ((formats,fmt),(components,comp)):
            item = group.setdefault(key,Counter())
            item['runtime_bytes'] += size
            item['on_disk_bytes'] += disk
        read = size
        if routed:
            read *= ratio
        elif kind=='vision':
            read = 0
        elif kind=='embed':
            read /= p['vocab_size']
        elif kind=='lm_head':
            read *= shortlist/p['vocab_size']
        full[comp] += read
        read *= 1-prune if routed and kind=='MoE' else 1
        active[comp] += read
        cell = detail.setdefault(comp,Counter())
        cell[fmt] += read
    if q2:
        extra = math.ceil(p['dim']*p['vocab_size']/4)
        formats['Q2'] = components['Q2'] = dict(runtime_bytes=extra,on_disk_bytes=0)
        full['Q2'] = active['Q2'] = extra
        detail['Q2'] = Counter(Q2=extra)
    for group in (formats,components):
        for item in group.values():
            for field in ('runtime','on_disk'):
                item[field+'_gb'] = item[field+'_bytes']/1e9
    absent = [i for i in experts if 'mxfp4_mib' not in layers[i]]
    if absent:
        raise ValueError(f'Checkpoint has no routed expert tensors for MoE pattern index {", ".join(map(str,absent[:8]))}'
                         +(' …' if len(absent)>8 else ''))
    for i in experts:
        row = layers[i]
        row['delta_mib'] = row['mxfp4_mib']-row['fp3_mib']
        row['delta_ms'] = row['delta_mib']*MIB*ratio*(1-prune)/273e6
    current = {experts[o] for o in protect}
    selected = set(candidate)&set(experts)
    local = Path(scores) if scores else root/'sensitivity_scores.json'
    audit = json.loads(local.read_text()) if scores or local.exists() else None
    diff = lambda key: sum(layers[i][key]*((i in selected)-(i in current)) for i in experts)
    comparison = dict(current_global=sorted(current),current_ordinals=sorted(set(protect)),
                      candidate_global=sorted(selected),non_moe=sorted(set(candidate)-selected),
                      delta_mib=diff('delta_mib'),delta_ms=diff('delta_ms'),
                      source='external_reference' if tuple(candidate)==REFERENCE else 'user_global',
                      local_scores=audit)
    dsa = p.get('dsa') or {}
    routed_runtime = components.get('MoE experts',{}).get('runtime_bytes',0)
    moe = dict(num_experts=p['moe']['num_experts'],topk=p['moe']['num_experts_per_tok'],layers=len(experts),
               active_k=p['moe']['num_experts_per_tok']*(1-prune),routed_runtime_bytes=routed_runtime,
               weights_per_expert=elements/(len(experts)*p['moe']['num_experts']) if experts else 0,
               format=label,protected_layers=len(set(protect)) if label!='MXFP4' else len(experts))
    kv = dict(layers=pattern.count('*')+int(mtp),kv_bytes_per_token=2*p['n_kv_heads']*p['head_dim'],
              index_bytes_per_token=dsa.get('head_dim',0),topk=dsa.get('topk'))
    return dict(profile=profile,moe_format=moe_format,topk=p["moe"]["num_experts_per_tok"],tensors=tensors,layers=layers,formats=formats,components=components,
                active_formats=detail,moe=moe,kv=kv,
                comparison=comparison,prune=prune,shortlist=shortlist,mtp=mtp,
                on_disk_bytes=sum(x['on_disk_bytes'] for x in formats.values()),
                runtime_bytes=sum(x['runtime_bytes'] for x in formats.values()),
                active_bytes=active,unpruned_bytes=full,ceiling=273e9/sum(active.values()),
                unpruned_ceiling=273e9/sum(full.values()),
                kv_bytes_per_token=(pattern.count('*')+int(mtp))*(2*p['n_kv_heads']*p['head_dim']+p['dsa']['head_dim']),
                assumptions='Estimated payload only. fp3 uses one BF16 scale/64, MXFP4 checkpoint scales, INT4 BF16 scale/128, Q2 packed auxiliary head. One weight pass incl draft, uniform routing, no KV reads. KV counts FP8 K,V and one index key per DSA incl enabled draft, excludes scales, padding and GDP state.')
