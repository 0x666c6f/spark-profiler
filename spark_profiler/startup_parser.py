import re
from datetime import datetime
from pathlib import Path


GRAPH_WARNING = re.compile(r'(cuda ?graphs?|cudagraph).*(skip|fall(ing)? ?back|not captur|uncaptur|disabl|fail|unsupported|re-?captur)'
                           r'|fall(ing)? back to eager',re.I)


def graph_info(lines):
    """CUDA graph capture facts from a vLLM-style server log. Every field is None/empty when the log is silent."""
    modes, sizes, warnings = [], [], []
    seconds = memory = limit = eager = None
    for line in lines:
        mode = re.search(r'Capturing CUDA graphs? \(([^)]*)\)',line)
        if mode and mode[1] not in modes:
            modes.append(mode[1])
        done = re.search(r'Graph capturing finished in ([\d.]+) secs?(?:, took (-?[\d.]+) GiB)?',line)
        if done:
            seconds = (seconds or 0)+float(done[1])
            if done[2] is not None:
                memory = (memory or 0)+float(done[2])
        found = re.search(r'cudagraph_capture_sizes[\'"]?\s*[:=]\s*[\[(]([\d,\s]*)[\])]',line)
        if found:
            sizes = sorted({int(x) for x in found[1].split(',') if x.strip()})
        top = re.search(r'max_(?:cudagraph_)?capture_size[\'"]?\s*[:=]\s*(\d+)',line)
        if top:
            limit = int(top[1])
        flag = re.search(r'enforce_eager[\'"]?\s*[:=]\s*(True|False|true|false)',line)
        if flag:
            eager = flag[1].lower()=='true'
        if GRAPH_WARNING.search(line) and len(warnings)<10:
            warnings.append(line.strip()[:200])
    captured = bool(modes or seconds is not None)
    return dict(captured=captured,modes=modes,capture_sizes=sizes,max_capture_size=limit or (max(sizes) if sizes else None),
                capture_s=seconds,memory_gib=memory,enforce_eager=eager,warnings=warnings,
                mentioned=captured or bool(sizes or warnings) or eager is not None)


def parse(path):
    markers, layers, loads = {}, [], []
    patterns = [('Load weights','Loading model from scratch|Starting to load model'),
                ('Online repack window','Loading weights took'),
                ('Draft load',"Serving the draft"),
                ('KV profiling and allocation','Model loading took'),
                ('Warmup','Warming up|Capturing CUDA graphs'),
                ('HTTP and routes','init engine .* took')]
    lines = Path(path).read_text(errors='replace').splitlines()
    for line in lines:
        if 'Application startup complete' in line:
            break
        match = re.search(r'\d\d-\d\d \d\d:\d\d:\d\d',line)
        if not match:
            continue
        stamp = match[0]
        now = datetime.strptime('2000-'+stamp,'%Y-%m-%d %H:%M:%S')
        start = markers.setdefault('Frontend and config',now)
        for label,pat in patterns:
            if re.search(pat,line):
                markers.setdefault(label,now)
        fp = re.search(r'ML5 3-bit mode fp3 in .*?layers\.(\d+)\.mlp.experts',line)
        if fp:
            layers.append(dict(log_layer=int(fp[1]),timestamp=stamp,offset_s=(now-start).total_seconds()))
        load = re.search(r'Loading weights took ([\d.]+)',line)
        if load:
            loads.append(float(load[1]))
    if not markers:
        raise ValueError('Missing startup timestamps')
    total = (now-start).total_seconds()
    phases = []
    items = sorted(markers.items(),key=lambda x:x[1])
    for (name,a),(_,b) in zip(items,items[1:]+[('ready',now)]):
        seconds = (b-a).total_seconds()
        phases.append(dict(name=name,offset_s=(a-start).total_seconds(),seconds=seconds,
                           percent=100*seconds/total if total else None))
    for row,nxt in zip(layers,layers[1:]):
        row['until_next_marker_s'] = nxt['offset_s']-row['offset_s']
    return dict(total_s=total,phases=phases,fp3=layers,load_seconds=loads,
                repack_window_s=next((x['seconds'] for x in phases if x['name']=='Online repack window'),None),
                marker_span_s=layers[-1]['offset_s']-layers[0]['offset_s'] if layers else None,
                cuda_graphs=graph_info(lines),
                note='Second-resolution boundaries through last timestamp before ready. Repack window includes other setup. Marker spacings are not individual kernel timings. Log layer IDs are runtime IDs.' )
