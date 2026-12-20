"""Kineto timestamps in microseconds converted to integral ns before arithmetic."""
import json
import math
import re
import sqlite3
from contextlib import closing
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import combinations
from pathlib import Path


def sweep(intervals):
    """Intervals are (start_ns, end_ns, label). Count concurrent names once for pairs."""
    edges = defaultdict(Counter)
    summed, exclusive, pairs, live = Counter(), Counter(), Counter(), Counter()
    for a,b,key in intervals:
        if b<a:
            raise ValueError('Negative interval')
        edges[a][key] += 1
        edges[b][key] -= 1
        summed[key] += b-a
    if not edges:
        raise ValueError('No kernels')
    prev = min(edges)
    gaps = []
    wall = 0
    for t in sorted(edges):
        dt = t-prev
        if live:
            wall += dt
            if len(live)==1:
                exclusive[next(iter(live))] += dt
            for pair in combinations(sorted(live),2):
                pairs[pair] += dt
        elif dt:
            gaps.append((prev,t))
        live.update(edges[t])
        live = +live
        prev = t
    total = sum(summed.values())
    rows = [dict(name=k,summed_ms=v/1e6,exclusive_ms=exclusive[k]/1e6,
                 incremental_wall_ms=exclusive[k]/1e6,overlap_ms=(v-exclusive[k])/1e6)
            for k,v in summed.most_common()]
    return dict(summed_kernel_ms=total/1e6,gpu_wall_ms=wall/1e6,total_overlap_ms=(total-wall)/1e6,
                overlap_ratio=(total-wall)/total if total else 0,rows=rows,gaps=gaps,
                pairs=[dict(first=a,second=b,ms=v/1e6) for (a,b),v in pairs.most_common()])


DEQUANT = re.compile(r'(?<![a-z])f?wht(?![a-z])|hadamard|dequant|ldlq|(?<![a-z0-9])w25')
GRAPH_API = re.compile(r'GraphLaunch')
LAUNCH_API = re.compile(r'LaunchKernel')
SYNC_API = re.compile(r'StreamSynchronize|DeviceSynchronize|EventSynchronize|CtxSynchronize|MemcpyDtoH')
ALLOC_API = re.compile(r'cudaMalloc|cudaFree|cuMem|cudaHostAlloc|caching_allocator')
SMALL_KERNEL_US = 10


def bucket(name, group):
    n = re.sub(r'\(unsigned int\)(\d+)',r'\1u',name.lower())
    if DEQUANT.search(n):
        # Sub-4-bit weight decode (WHT64 / LDLQ / codebook unpack) is tracked apart from the GEMM it feeds.
        return 'MoE / dequant' if group in ('MoE','Other') or 'moe' in n or 'expert' in n else group+' / dequant'
    if 'humming<' in n and re.search(r'Shape<0u, (4096u, 768u|768u, 4096u)>',n,re.I):
        return 'MoE / expert GEMM'
    if 'wide_read' in n:
        return 'Wide read + RMSNorm'
    if re.search('lm_head|mtp|q2_|262144u',n):
        return 'LM head / Q2 / MTP'
    if 'process_input_kernel' in n:
        return 'MoE / input prep'
    if group=='MoE' or 'moe' in n or 'relu' in n:
        if re.search('relu|_act|activation',n):
            return 'MoE / activation'
        if re.search('humming|gemm|cutlass|nvjet',n):
            return 'MoE / expert GEMM' if '768u' in n and '4096u' in n or 'expert' in n else 'MoE / other GEMM'
        if 'norm' in n:
            return 'MoE / other'
        return 'MoE / routing + reduction'
    if group=='GDP' or re.search('chunk_|conv_pack|gated_delta|_gdp_|causal_conv1d',n):
        for pattern,label in [('conv|pack','conv + pack'),('norm|gate_kernel','norm + gate'),
                              ('humming|gemm|nvjet|cutlass','projection')]:
            if re.search(pattern,n):
                return 'GDP / '+label
        return 'GDP / FLA' if re.search('chunk|recompute|inverse|delta',n) else 'GDP / other'
    if group=='Attention' or re.search('mqa|mla_|attn|indexer',n):
        return 'Attention'
    return 'Dense' if group=='Dense' else 'Other'


def cpu_report(events, gaps):
    threads = defaultdict(list)
    totals, own = Counter(), Counter()
    for a,b,n,tid,cat in events:
        threads[tid].append((a,b,n))
        totals[n] += b-a
    # Assign each slice to the innermost active scope on its thread.
    for thread in threads.values():
        edges = defaultdict(list)
        for i,(a,b,n) in enumerate(sorted(thread,key=lambda r:(r[0],-r[1]))):
            edges[a].append((i,n))
            edges[b].append((i,None))
        live = {}
        last = min(edges)
        for t in sorted(edges):
            if live:
                own[live[max(live)]] += t-last
            for i,n in edges[t]:
                if n is None:
                    live.pop(i,None)
                else:
                    live[i] = n
            last = t
    causes = Counter()
    stalls = []
    rules = [('sync_stall','StreamSynchronize|DeviceSynchronize|MemcpyDtoH'),
             ('allocator','cudaMalloc|cuMem|caching_allocator'),
             ('launch_overhead','cudaLaunchKernel|cudaGraphLaunch')]
    pending = iter(sorted(events, key=lambda event:event[0]))
    event = next(pending,None)
    active = []
    for start,end in gaps:
        if end-start<=5000:
            continue
        while event and event[0]<end:
            active.append(event)
            event = next(pending,None)
        active = [e for e in active if e[1]>start]
        hits = [(n,c) for a,b,n,_,c in active]
        cause,op = next(((label,n) for label,pat in rules for n,c in hits if re.search(pat,n)),
                        ('unattributed',''))
        if not op and not any(c=='cuda_runtime' for n,c in hits):
            for n,c in hits:
                if c in ('cpu_op','python_function'):
                    cause,op = 'host_dispatch',n
                    break
        causes[cause] += end-start
        stalls.append(dict(start_ns=start,us=(end-start)/1000,cause=cause,op=op))
    stalls.sort(key=lambda x:x['us'])
    return dict(gap_count=len(stalls),gap_us=[s['us'] for s in stalls],
                percentiles_us={k:stalls[math.ceil(q*len(stalls))-1]['us'] if stalls else None
                                for k,q in [('p50',.5),('p95',.95),('max',1)]},
                worst=stalls[::-1][:15],cause_ms={k:v/1e6 for k,v in causes.items()},
                ops=[dict(name=n,self_ms=v/1e6,total_ms=totals[n]/1e6) for n,v in own.most_common()])


def bandwidth(rows, traffic):
    for row in rows:
        size = traffic.get(row['name'])
        row.update(estimated=True,estimated_bytes=size)
        for key,field in [('summed','summed_ms'),('wall','incremental_wall_ms')]:
            rate = size/row[field]/1e6 if size and row[field] else None
            row['effective_gbs_'+key] = rate
            row[key+'_peak_pct'] = rate*100/273 if rate else None
        row['bottleneck'] = ('overlap-hidden' if row['overlap_ms']>.5*row['summed_ms'] else
                             'memory-bound' if (row['wall_peak_pct'] or 0)>=60 else
                             'latency/gap-bound' if row['summed_ms']<.1 else
                             'compute-bound' if size else 'unknown')


def launch_report(gpu, api, launch_names):
    """CUDA graph coverage and launch overhead. ``api`` rows are (start_ns, end_ns, name) host API calls."""
    stats = {key:[0,0] for key in ('graph','launch','sync','alloc')}
    graph_starts = []
    for a,b,n in api:
        for key,pattern in (('graph',GRAPH_API),('launch',LAUNCH_API),('sync',SYNC_API),('alloc',ALLOC_API)):
            if pattern.search(n):
                stats[key][0] += 1
                stats[key][1] += b-a
                if key=='graph':
                    graph_starts.append(a)
                break
    graph = eager = unlinked = 0
    first, last = (min(graph_starts),max(graph_starts)) if graph_starts else (None,None)
    breaks, loose = Counter(), Counter()
    durations = sorted(b-a for a,b,_,_,_ in gpu)
    for a,b,n,_,corr in gpu:
        api_name = launch_names.get(corr)
        if api_name is None:
            unlinked += 1
        elif GRAPH_API.search(api_name):
            graph += 1
        else:
            eager += 1
            loose[n.split('(')[0][:120]] += 1
            # Individually launched kernels between graph replays mark uncaptured regions.
            if first is not None and first<=a<=last:
                breaks[n.split('(')[0][:120]] += 1
    small = [d for d in durations if d<SMALL_KERNEL_US*1000]
    linked = graph+eager
    ms = lambda key: stats[key][1]/1e6
    return dict(kernel_events=len(gpu),graph_launches=stats['graph'][0],graph_launch_ms=ms('graph'),
                kernel_launches=stats['launch'][0],launch_api_ms=ms('launch'),
                mean_launch_us=stats['launch'][1]/stats['launch'][0]/1000 if stats['launch'][0] else None,
                graph_kernels=graph,eager_kernels=eager,unlinked_kernels=unlinked,
                graph_coverage_pct=100*graph/linked if linked else None,
                kernels_per_graph_launch=graph/stats['graph'][0] if stats['graph'][0] else None,
                eager_inside_graph_span=sum(breaks.values()),
                top_uncaptured=[dict(name=n,count=c) for n,c in breaks.most_common(8)],
                top_eager=[dict(name=n,count=c) for n,c in loose.most_common(8)],
                sync_calls=stats['sync'][0],sync_ms=ms('sync'),alloc_calls=stats['alloc'][0],alloc_ms=ms('alloc'),
                small_kernels=dict(threshold_us=SMALL_KERNEL_US,count=len(small),
                                   pct=100*len(small)/len(durations) if durations else None,summed_ms=sum(small)/1e6),
                kernel_us=dict(p50=durations[len(durations)//2]/1000,mean=sum(durations)/len(durations)/1000) if durations else None,
                note='Graph coverage counts kernels whose correlation id resolves to a cudaGraphLaunch call. '
                     'Launch API time is host time inside cudaLaunchKernel / cuLaunchKernel and can include first-use JIT.')


def read_events(path):
    """Support Kineto JSON and standard Nsight Systems CUPTI SQLite exports."""
    path = Path(path)
    if path.suffix not in ('.sqlite', '.db'):
        data = json.loads(path.read_text(),parse_float=Decimal)
        if isinstance(data,dict):
            data = data.get('traceEvents')
        if not isinstance(data,list):
            raise ValueError(f'{path.name}: no traceEvents array')
        yield from data
        return
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for cat,table,column,thread in (
            ('kernel','CUPTI_ACTIVITY_KIND_KERNEL','demangledName','streamId'),
            ('cuda_runtime','CUPTI_ACTIVITY_KIND_RUNTIME','nameId','globalTid')
        ):
            if table not in tables:
                continue
            cols = {r[1] for r in db.execute(f'PRAGMA table_info({table})')}
            grid = ',gridX,gridY,gridZ' if {'gridX','gridY','gridZ'} <= cols else ''
            query = f"""SELECT start,end,value,{thread},correlationId{grid} FROM {table}
                        JOIN StringIds ON {table}.{column}=StringIds.id"""
            for a,b,name,tid,corr,*dims in db.execute(query):
                yield dict(ph='X',cat=cat,ts=Decimal(a)/1000,dur=Decimal(b-a)/1000,
                           name=name,tid=tid,args={'correlation':corr,'grid':dims})


def estimate_bytes(label, name, m, params):
    """Logical traffic proxies. Leave unknown shapes unset."""
    d = params['dim']
    moe = params['moe']
    routed = m*moe['num_experts_per_tok']
    # Nsight demangles template integers as "(unsigned int)4096"; Kineto prints "4096u". bucket() accepts both.
    name = re.sub(r'\(unsigned int\)(\d+)',r'\1u',name)
    shape = re.search(r'Shape<0u, (\d+)u, (\d+)u>',name)
    if shape:
        if label=='LM head / Q2 / MTP':
            return math.prod(map(int,shape.groups()))//2
        rows = routed if label=='MoE / expert GEMM' else m
        return 2*rows*sum(map(int,shape.groups()))
    if label=='MoE / activation':
        return 4*(routed if 'bf16' in name else m)*moe['expert_hidden_dim']
    if label=='MoE / input prep' or 'mul_sum' in name:
        return 2*(m+routed)*moe['expert_latent_dim']
    if 'sparse_mqa' in name:
        return 4*m*params['n_heads']*params['head_dim']
    if 'wide_read' in name:
        return 2*m*d*(1+params['residual']['wide_residual']['num_residuals'])
    if 'rms_norm' in name or 'layer_norm' in name:
        return 4*m*d
    if label.startswith('GDP'):
        g = params['gdp']
        q = g['n_qk_heads']*g['qk_head_dim']
        v = g['n_v_heads']*g['v_head_dim']
        if 'conv_pack' in name:
            return 4*m*(q+g['num_householder']*(q+v))
        if 'recompute_w_u' in name:
            return 4*m*(q+v)
        if 'chunk_fwd_kernel_o' in name:
            return 2*m*(q+2*v)
        if 'chunk_gated_delta' in name:
            return 2*m*(2*q+v)
        if 'scaled_dot_kkt' in name:
            return 2*m*q
    return 0


def analyze(path, profile, kernels, params, token_count=None):
    events = read_events(path)
    sections, gpu, cpu = [], [], []
    launches, scopes = {}, []
    launch_names, api = {}, []
    grids, counts = Counter(), Counter()
    for e in events:
        if not isinstance(e,dict) or e.get('ph')!='X' or (e.get('dur') or 0)<=0 or e.get('ts') is None or not e.get('name'):
            continue
        a = int(e['ts']*1000)
        b = a+int(e['dur']*1000)
        n,c = e['name'],e.get('cat')
        tid = (e.get('pid'),e.get('tid'))
        correlation = (e.get('args') or {}).get('correlation')
        if c in ('cuda_runtime','cuda_driver'):
            api.append((a,b,n))
            if correlation is not None:
                launches[correlation] = (a,tid)
                # A graph replay wins over nested per-kernel driver calls that share its correlation id.
                if not GRAPH_API.search(launch_names.get(correlation,'')):
                    launch_names[correlation] = n
        if c=='user_annotation' and n.startswith('section:'):
            scopes.append((a,b,n[8:],tid))
        if c=='gpu_user_annotation':
            sections.append((a,b,n.removeprefix('section:'),tid))
        elif c=='kernel':
            grid = (e.get("args") or {}).get("grid")
            if grid and ("process_input_kernel" in n or "_clamped_relu2" in n):
                grids[n.split("(")[0] + " " + str(grid)] += 1
            gpu.append((a,b,n,tid,correlation))
        elif c in ('cuda_runtime','cpu_op','user_annotation','python_function'):
            cpu.append((a,b,n,tid,c))
    hints = defaultdict(set)
    for group,name,ns in kernels:
        hints[name].add(group)
    if not gpu:
        raise ValueError('No kernel events in trace (expected cat="kernel" complete events with ts and dur)')
    raw = sweep((a,b,n) for a,b,n,_,_ in gpu)
    grouped = []
    traffic, by_name = Counter(), Counter()
    tokens = re.search(r'(\d+) execute',profile.get('scope',''))
    if token_count is None and tokens:
        token_count = int(tokens[1])
    groups = Counter()
    for a,b,n,tid,corr in gpu:
        group = next((g for x,y,g,t in sections if x<=a<y and t==tid),'Other')
        if scopes and corr in launches:
            ts,thread = launches[corr]
            group = next((g for x,y,g,t in scopes if x<=ts<y and thread==t),'Other')
        elif not sections and len(hints[n])==1:
            group = next(iter(hints[n]))
        groups[group] += b-a
        label = bucket(n,group)
        if group=='Attention':
            label = 'Attention'
        elif group=='Dense':
            label = 'Dense'
        elif group=='Other' and label.startswith('MoE') and scopes:
            label = 'Other'
        elif group=='Other' and label=='Attention' and scopes:
            label = 'Attention outside module' if 'sparse_mqa' in n else 'Other'
        counts[label] += 1
        grouped.append((a,b,label))
        if token_count:
            size = estimate_bytes(label,n,token_count,params)
            if size:
                traffic[label] += size
                by_name[n] += size
    modules = sweep(grouped)
    raw.update(slot_grids=grids, bucket_counts=counts)
    bandwidth(raw['rows'],by_name)
    bandwidth(modules['rows'],traffic)
    gaps = raw.pop('gaps')
    idle = sum(b-a for a,b in gaps)/1e6
    raw.update(token_count=token_count,kernel_events=len(gpu),first_gpu_ns=min(r[0] for r in gpu),last_gpu_ns=max(r[1] for r in gpu),
               kernels_delta_ns=sum(b-a for a,b,_,_,_ in gpu)-sum(r[2] for r in kernels) if kernels else None,
               buckets=modules['rows'],bucket_pairs=modules['pairs'],idle_ms=idle,
               busy_pct=100*raw['gpu_wall_ms']/(idle+raw['gpu_wall_ms']),
               cpu=cpu_report(cpu,gaps),section_ns=groups,launch=launch_report(gpu,api,launch_names),
               reconciliation_ns=sum(b-a for a,b,_,_,_ in gpu)-profile['total_ns'] if 'total_ns' in profile else None,
               traffic_note='Estimated BF16 activation reads/writes for recognized shapes, full batch per launch, top-k expansion for routed ops. Partial coverage, excludes weights except single INT4 head scan. MQA counts query and output only. Wall denominator is removable time. Tags heuristic, not hardware counters.')
    return raw
