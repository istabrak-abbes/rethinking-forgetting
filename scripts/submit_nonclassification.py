"""Submit a prepared, bounded development/confirmation campaign once."""
import argparse
import json
import subprocess
from pathlib import Path
from recoverable_forgetting.persistence_diagnostic import atomic_json, digest


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True)
    args=p.parse_args();path=args.manifest.resolve();m=json.loads(path.read_text())
    output=path.parent/'submission.json'
    if output.exists():
        raise FileExistsError('Inspect existing submission; refusing duplicates')
    for source,expected in m['code_sha256'].items():
        if digest(source)!=expected:
            raise ValueError(f'Frozen code changed: {source}')
    jobs=[]
    def submit(name,arguments,script):
        cmd=['sbatch','--parsable',*arguments,f'--export=ALL,MANIFEST={path}',script]
        job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
        jobs.append({'role':name,'job_id':job,'command':cmd})
        atomic_json(output,{'manifest_sha256':digest(path),'jobs':jobs})
        print(name,job,flush=True)
        return job
    development=submit('development',['--array=0-1%2','--exclude=cn-j001,cn-d001'],
                       'scripts/_nonclassification_job.sh')
    confirmation=submit('confirmation',['--array=2-6%2','--exclude=cn-j001,cn-d001',
        f'--dependency=afterok:{development}'],'scripts/_nonclassification_job.sh')
    submit('summary',[f'--dependency=afterany:{confirmation}'],'scripts/_nonclassification_summary_job.sh')
