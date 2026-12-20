from pathlib import Path
import json


def render(report):
    data = dict(report,detectors=report.get('detectors',[]))
    if 'weights' in report:
        data['weights'] = {k:v for k,v in report['weights'].items() if k!='tensors'}
    return (Path(__file__).with_name('dashboard.html').read_text()
            .replace('__REPORT__',json.dumps(data,allow_nan=False).replace('<',r'\u003c')))
