import re
from datetime import datetime
from pathlib import Path


def parse(path):
    markers, layers, loads = {}, [], []
    patterns = [('Load weights','Loading model from scratch|Starting to load model'),
                ('Online repack window','Loading weights took'),
                ('Draft load',"Serving the draft"),
                ('KV profiling and allocation','Model loading took'),
                ('Warmup','Warming up|Capturing CUDA graphs'),
                ('HTTP and routes','init engine .* took')]
    for line in Path(path).read_text(errors='replace').splitlines():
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
                note='Second-resolution boundaries through last timestamp before ready. Repack window includes other setup. Marker spacings are not individual kernel timings. Log layer IDs are runtime IDs.' )
