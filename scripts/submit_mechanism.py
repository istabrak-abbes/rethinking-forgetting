import argparse,json,subprocess
from pathlib import Path
from recoverable_forgetting.persistence_diagnostic import atomic_json,digest
p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--submit',action='store_true');a=p.parse_args();m=json.loads(a.manifest.read_text());
if a.submit:
 out=a.manifest.parent/'submission.json'
 if out.exists(): raise FileExistsError('existing mechanism submission')
 j=subprocess.check_output(['sbatch','--parsable','--array=0-4%2','--exclude=cn-j001,cn-d001','--export=ALL,MANIFEST='+str(a.manifest.resolve()),'scripts/_mechanism_job.sh'],text=True).strip()
 s=subprocess.check_output(['sbatch','--parsable','--dependency=afterok:'+j,'--export=ALL,MANIFEST='+str(a.manifest.resolve()),'scripts/_mechanism_summary_job.sh'],text=True).strip()
 atomic_json(out,{'manifest_sha256':digest(a.manifest),'experiment_job':j,'summary_job':s}); print(j,s)
