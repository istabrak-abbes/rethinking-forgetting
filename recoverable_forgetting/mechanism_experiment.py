"""Frozen four-arm mechanism probe: direct, disjoint factual, unrelated QA, unrelated summaries."""
from __future__ import annotations
import argparse, hashlib, json, logging
from pathlib import Path
from .persistence_diagnostic import atomic_json, digest

ROOT=Path(__file__).resolve().parents[1]; SEEDS=(90,91,92,93,94); ARMS=('direct','disjoint','unrelated_qa','unrelated_summary')

def prepare(root, corpus):
    from .config import ExperimentConfig
    root=Path(root).resolve(); corpus=Path(corpus).resolve()
    if root.exists(): raise FileExistsError('Inspect existing mechanism campaign before resubmission')
    rows=[json.loads(x) for x in corpus.read_text().splitlines()]
    rows=[r for r in rows if r.get('category')=='summarization' and r.get('context','').strip() and r.get('response','').strip()]
    rows=rows[:256]
    if len(rows)<256: raise ValueError('insufficient summary rows')
    data={'rows':rows}; atomic_json(root/'corpus.json',data)
    runs=[]
    for seed in SEEDS:
        cfg=ExperimentConfig(name='mechanism_four_arm',seed=seed,model_name='meta-llama/Llama-3.2-3B',task='dbpedia',n_train_examples=2048,seq_len=512,n_train_steps=800,lr=3e-4,batch_size=4,grad_accum=2,lora_r=64,lora_alpha=128,lora_target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],open_max_new_tokens=32,wandb_mode='disabled',output_dir=str(root/f'seed{seed}'))
        runs.append({'config':cfg.to_dict(),'output':str(root/f'seed{seed}/result.json')})
    tracked=['mechanism_experiment.py','facts_memory.py','review_followup.py','persistence_diagnostic.py','config.py','checkpoint.py','pipeline.py','data/tasks.py','data/synthfacts.py','data/classification.py','data/review_tasks.py','training/sft.py','training/base.py','training/_batching.py']
    m={'version':1,'seeds':list(SEEDS),'runs':runs,'acquisition_microbatches':600,'interference_microbatches':800,'restudy_microbatches':8,'arms':list(ARMS),'corpus':str(root/'corpus.json'),'source':str(corpus),'primary':'A recall and A log-likelihood after each matched recovery arm','human_validated':False,'code_sha256':{str(ROOT/'recoverable_forgetting'/p):digest(ROOT/'recoverable_forgetting'/p) for p in tracked}}
    m['corpus_sha256']=digest(root/'corpus.json'); atomic_json(root/'manifest.json',m); return m

def run(manifest_path,index):
    import torch
    from .config import ExperimentConfig
    from . import checkpoint as ckpt
    from .data.synthfacts import build_entity_splits,build_semantic_fact_task
    from .data.review_tasks import heldout_interference
    from .data.tasks import NewTask,load_task
    from .facts_memory import _train
    from .pipeline import build_models,_seed_everything
    from .review_followup import frozen_task,evaluate
    m=json.loads(Path(manifest_path).read_text()); e=m['runs'][index]; out=Path(e['output'])
    for p,h in m['code_sha256'].items():
        if digest(p)!=h: raise ValueError('frozen code changed')
    if digest(m['corpus'])!=m['corpus_sha256']: raise ValueError('frozen corpus changed')
    if out.exists(): raise FileExistsError('partial mechanism run requires inspection')
    cfg=ExperimentConfig.from_dict(e['config']); data=build_entity_splits(20260910,n_per_split=30)
    acquisition=build_semantic_fact_task('acq',data['acquired']+data['interference'],('acquisition','acquisition_alt'))
    evaltask=frozen_task(data['acquired'],'record'); disjoint=build_semantic_fact_task('disjoint',data['interference'],'restoration'); unrelatedqa=build_semantic_fact_task('unrelatedqa',data['novice'],'restoration')
    rows=json.loads(Path(m['corpus']).read_text())['rows']
    summaries=[(f"Summarize:\n{r['context']}\nResponse:", ' '+r['response']) for r in rows]
    summary=NewTask('unrelated_summary',summaries,[],lambda p,c:0.,[])
    _,ft,model,tok=build_models(cfg,separate_full_base=False); _seed_everything(cfg.seed)
    result={'status':'running','manifest_sha256':digest(manifest_path),'config':cfg.to_dict(),'seed':cfg.seed,'arms':{},'runtime':{'torch':torch.__version__,'gpu':torch.cuda.get_device_name()}}
    def measure(): return evaluate(ft,evaltask,cfg)
    result['base']=measure(); _train(model,tok,acquisition,cfg,600,cfg.seed); ap=str(out.parent/'checkpoints/acquisition'); ckpt.save(model,ap); result['acquisition']=measure();
    db=load_task('dbpedia',n=cfg.n_train_examples,seed=cfg.seed); _seed_everything(cfg.seed+10000); _train(model,tok,db,cfg,800,cfg.seed+10000); bp=str(out.parent/'checkpoints/postB'); ckpt.save(model,bp); result['post_interference']=measure(); atomic_json(out,result)
    tasks={'direct':build_semantic_fact_task('direct',data['acquired'],'restoration'),'disjoint':disjoint,'unrelated_qa':unrelatedqa,'unrelated_summary':summary}
    for arm,task in tasks.items():
        if not ckpt.load_into(model,bp): raise RuntimeError('post-B reload failed')
        _seed_everything(cfg.seed+30000); _train(model,tok,task,cfg,8,cfg.seed+30000)
        result['arms'][arm]=measure(); atomic_json(out,result)
    result['status']='complete'; atomic_json(out,result)

def summarize(manifest_path):
    m=json.loads(Path(manifest_path).read_text()); rows=[]
    for e in m['runs']:
        d=json.loads(Path(e['output']).read_text());
        for arm in m['arms']:
            a=d['arms'][arm]['means']; rows.append({'seed':d['seed'],'arm':arm,'recall':a['strict_first_line'],'legacy':a['legacy'],'gold_ll':a['primary_gold_mean_token_logprob'],'post_interference_recall':d['post_interference']['means']['strict_first_line']})
    atomic_json(Path(manifest_path).parent/'summary.json',{'status':'complete','manifest_sha256':digest(manifest_path),'rows':rows}); return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',type=Path);p.add_argument('--source',type=Path);p.add_argument('--manifest',type=Path);p.add_argument('--index',type=int);p.add_argument('--summarize',action='store_true');a=p.parse_args()
    if a.prepare: prepare(a.prepare,a.source)
    elif a.summarize: summarize(a.manifest)
    else: run(a.manifest,a.index)
