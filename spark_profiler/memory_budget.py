from pathlib import Path


def budget(weights,profile,path='/proc/meminfo',reserve=16*2**30,tokens=None):
    info = {line.split(':')[0]:int(line.split()[1])*1024
            for line in Path(path).read_text().splitlines() if line.endswith('kB')}
    total,available,cache = (info[k] for k in ('MemTotal','MemAvailable','Cached'))
    scratch = {k:v for k,v in profile.items() if k.endswith('peak_increment_bytes')}
    used = tokens*weights['kv_bytes_per_token'] if tokens is not None else None
    model = weights['runtime_bytes']
    peak = max(scratch.values(),default=0)
    return dict(total=total,available=available,cached=cache,free=info['MemFree'],
                other_including_model=total-cache-info['MemFree'],weights=model,
                formats={k:v['runtime_bytes'] for k,v in weights['formats'].items()},
                kv_virtual=reserve,kv_used_estimate=used,kv_committed=None,
                kv_bytes_per_token=weights['kv_bytes_per_token'],scratch=scratch,
                scenario_remaining=total-model-reserve-peak,
                note='System snapshot and modeled full reservation are separate views. Cached includes reclaimable pages, mmap ownership unknown. Available overlaps cache. Scratch uses largest reported increment. Physical KV backing and production RSS are unknown.')


def ram_breakdown(memory):
    """Weights / KV / scratch GiB from a budget() dict, or a dict already holding *_gib keys."""
    if not isinstance(memory,dict):
        return None
    gib = lambda v: round(v/2**30,3) if isinstance(v,(int,float)) and not isinstance(v,bool) else None
    if any(k.endswith('_gib') for k in memory):
        out = {k:memory.get(k) for k in ('weights_gib','kv_gib','scratch_gib')}
    else:
        scratch = memory.get('scratch')
        kv = memory.get('kv_used_estimate')
        out = dict(weights_gib=gib(memory.get('weights')),
                   kv_gib=gib(kv if kv is not None else memory.get('kv_virtual')),
                   scratch_gib=gib(max(scratch.values(),default=0) if isinstance(scratch,dict) else scratch))
        out['kv_basis'] = 'used_estimate' if kv is not None else 'reservation'
    out['label'] = memory.get('label')
    return out if any(isinstance(out.get(k),(int,float)) for k in ('weights_gib','kv_gib','scratch_gib')) else None
