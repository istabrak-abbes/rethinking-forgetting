"""Bounded scheduler/artifact monitoring; no automatic manuscript edits or retries."""
import argparse
import datetime
import json
import subprocess
import time
from pathlib import Path
from recoverable_forgetting.persistence_diagnostic import atomic_json


def snapshot(manifest_path):
    m=json.loads(manifest_path.read_text())
    jobs=json.loads((manifest_path.parent/'submission.json').read_text())['jobs']
    ids=','.join(j['job_id'] for j in jobs)
    q=subprocess.run(['sacct','-j',ids,'--format=JobID,State,ExitCode','-n','-P'],capture_output=True,text=True)
    rows=[]
    for e in m['runs']:
        p=Path(e['output']);r=json.loads(p.read_text()) if p.exists() else {}
        rows.append({'seed':e['config']['seed'],'role':e['role'],'status':r.get('status','not_started'),
            'stages':list(r.get('stages',{})), 'depths':list(r.get('depths',{})),
            'restudy':list(r.get('restudy',{}))})
    return {'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'runs':rows,
            'accounting':q.stdout.splitlines(),'accounting_error':q.stderr if q.returncode else None,
            'summary_exists':(manifest_path.parent/'summary.json').exists()}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--once',action='store_true');a=p.parse_args()
    deadline=time.monotonic()+72*3600
    while True:
        state=snapshot(a.manifest)
        atomic_json(a.manifest.parent/'monitor_status.json',state)
        print(json.dumps(state),flush=True)
        if a.once or state['summary_exists']:
            break
        failures=[s for s in state['accounting'] if any('|'+x in s for x in
                  ('FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL'))]
        if failures:
            raise SystemExit('Campaign needs inspection: '+str(failures))
        if time.monotonic()>=deadline:
            raise SystemExit('Bounded monitoring window ended; inspect pending jobs')
        time.sleep(60)
