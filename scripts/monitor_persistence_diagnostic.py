"""Monitor only the frozen grid; analyze only after every artifact completes."""
import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from recoverable_forgetting.persistence_diagnostic import atomic_json


def snapshot(manifest_path, job_id):
    m = json.loads(manifest_path.read_text())
    runs = []
    for entry in m['runs']:
        path = Path(entry['result'])
        item = {'seed':entry['config']['seed'],'model':entry['config']['model_name'],
                'status':'not_started','stages':[], 'depth_cells':0}
        if path.exists():
            try:
                d = json.loads(path.read_text())
                item.update(status=d['status'],stages=list(d['stages']),
                            depth_cells=sum(len(v) for v in d['depths'].values()))
            except (OSError, ValueError, KeyError) as exc:
                item.update(status='unreadable',error=str(exc))
        runs.append(item)
    state = {'utc':datetime.now(timezone.utc).isoformat(),'job_id':job_id,'runs':runs}
    try:
        command = ['sacct','-X','-j',job_id,'-n','-P','--format=JobID,State,ExitCode']
        p = subprocess.run(command,capture_output=True,text=True,timeout=20)
        state['accounting'] = p.stdout.splitlines()
        state['accounting_error'] = p.stderr.strip() if p.returncode else None
    except subprocess.TimeoutExpired:
        state['accounting_error'] = 'timeout'
    return state


def tracked_tasks_finished(accounting, job_id, indices):
    """Handle subset retries without waiting for twelve tasks in the new array."""
    rows = [line.split('|') for line in accounting]
    tasks = {r[0]:r[1] for r in rows if len(r) >= 2}
    expected = {f'{job_id}_{i}' for i in indices}
    terminal = ('COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED')
    return bool(expected) and expected.issubset(tasks) and all(
        any(tasks[k].startswith(t) for t in terminal) for k in expected)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--job-id',required=True)
    p.add_argument('--watch',action='store_true')
    args = p.parse_args()
    root = args.manifest.parent
    tracked = None
    while True:
        state = snapshot(args.manifest,args.job_id)
        if tracked is None:
            tracked = [i for i,r in enumerate(state['runs']) if r['status'] != 'complete']
        atomic_json(root/'monitor.json',state)
        print(json.dumps(state),flush=True)
        if all(r['status']=='complete' for r in state['runs']):
            from recoverable_forgetting.analysis.persistence_diagnostic import analyze
            report = analyze(args.manifest)
            atomic_json(root/'prediction_summary.json',report)
            print('All 12 runs complete; locked held-out analysis saved.',flush=True)
            return
        if not state.get('accounting_error'):
            if tracked_tasks_finished(state.get('accounting',[]), args.job_id, tracked):
                raise RuntimeError('Grid ended with incomplete artifacts; no partial analysis published')
        if not args.watch:
            return
        time.sleep(60)


if __name__=='__main__':
    main()
