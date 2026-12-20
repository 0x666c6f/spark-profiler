"""Opt-in live collection. Never invoked by analysis."""
import json
import os
import subprocess
import time
from pathlib import Path
from http.client import HTTPConnection

from .monitoring import snapshot_record


def capture(out,port,duration,mode,command):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    def request(endpoint,method='GET'):
        conn = HTTPConnection('127.0.0.1',port,timeout=30)
        try:
            conn.request(method,'/'+endpoint)
            response = conn.getresponse()
            data = response.read()
            if response.status>=400:
                raise RuntimeError((endpoint,response.status))
            return data
        finally:
            conn.close()
    if mode in ('perf','nsys'):
        if not command:
            raise ValueError('Supply a workload command')
        prefix = (['perf','record','-g','-o',str(out/'perf.data'),'--'] if mode=='perf'
                  else ['nsys','profile','--cuda-graph-trace=node','-o',str(out/'profile')])
        subprocess.run(prefix+command,env=dict(os.environ,PYTHONPERFSUPPORT='1'),check=True)
        return
    if mode=='vllm':
        request('start_profile','POST')
    try:
        until = time.monotonic()+duration
        while time.monotonic()<until:
            ns = time.time_ns()
            prefix = out/str(ns)
            meminfo = Path('/proc/meminfo').read_bytes()
            metrics = request('metrics')
            prefix.with_suffix('.meminfo').write_bytes(meminfo)
            prefix.with_suffix('.metrics').write_bytes(metrics)
            # Compact serving telemetry for `analyze --telemetry` (MTP, MoE router, TTFT, RAM).
            with (out/'telemetry.jsonl').open('a') as stream:
                stream.write(json.dumps(snapshot_record(metrics.decode(errors='replace'),meminfo.decode(),ns/1e9))+'\n')
            time.sleep(min(1,max(0,until-time.monotonic())))
    finally:
        if mode=='vllm':
            request('stop_profile','POST')
