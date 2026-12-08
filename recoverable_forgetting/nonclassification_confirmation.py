"""Frozen Dolly-summary interference: development without restudy, then confirmation."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import statistics
from pathlib import Path

from .persistence_diagnostic import atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]
SEEDS = tuple(range(80, 87))
DEPTHS = (400, 800, 1600)
SOURCE_REVISION = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"


def entities(seed):
    from .data.synthfacts import build_entity_splits
    if seed not in SEEDS:
        raise ValueError("seed outside frozen grid")
    pool = build_entity_splits(20260909, n_per_split=210)
    start = SEEDS.index(seed) * 30
    return {k: pool[v][start:start+30] for k, v in
            zip("ABC", ("acquired", "novice", "interference"))}


def prompt(row):
    return ("### Instruction:\n" + row['instruction'].strip() +
            "\n\n### Context:\n" + row['context'].strip() + "\n\n### Response:")


def normalize(text):
    return " ".join(text.casefold().split())


def prepare(root, source):
    from transformers import AutoTokenizer
    from .config import ExperimentConfig
    root, source = Path(root).resolve(), Path(source).resolve()
    if root.exists():
        raise FileExistsError("Inspect existing campaign before resubmission")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B", local_files_only=True)
    names = [name.casefold() for seed in SEEDS for group in entities(seed).values() for name, _ in group]
    rows, seen_context, seen_prompt = [], set(), set()
    for index, line in enumerate(source.read_text().splitlines()):
        row = json.loads(line)
        if row['category'] != 'summarization' or not row['context'].strip() or not row['response'].strip():
            continue
        p, answer = prompt(row), " " + row['response'].strip()
        context, key = normalize(row['context']), normalize(p)
        if context in seen_context or key in seen_prompt:
            continue
        if any(n in (p + answer).casefold() for n in names):
            continue
        length = len(tokenizer(p, add_special_tokens=True).input_ids)
        length += len(tokenizer(answer, add_special_tokens=False).input_ids) + 1
        if length > 512:
            continue
        seen_context.add(context); seen_prompt.add(key)
        rows.append({'source_index': index, 'prompt': p, 'answer': answer,
                     'context_sha256': hashlib.sha256(context.encode()).hexdigest()})
    random.Random(20260909).shuffle(rows)
    if len(rows) < 832:
        raise ValueError(f"Need 768 train and 64 held-out summaries, found {len(rows)}")
    data = {'train': rows[:768], 'heldout': rows[768:832], 'eligible_count': len(rows),
            'source_sha256': digest(source), 'source_revision': SOURCE_REVISION}
    corpus = root / 'corpus.json'
    runs = []
    for seed in SEEDS:
        cfg = ExperimentConfig(name='dolly_summarization_confirmation', seed=seed,
            model_name='meta-llama/Llama-3.2-3B', task='dolly_summarization',
            n_train_examples=768, seq_len=512, n_train_steps=1600,
            lr=3e-4, batch_size=4, grad_accum=2, lora_r=64, lora_alpha=128,
            lora_target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
            open_max_new_tokens=32, wandb_mode='disabled', output_dir=str(root/f'seed{seed}'))
        runs.append({'config': cfg.to_dict(), 'role': 'development' if seed < 82 else 'confirmation',
                     'output': str(root/f'seed{seed}/result.json')})
    tracked = ['nonclassification_confirmation.py', 'persistence_diagnostic.py',
        'config.py', 'checkpoint.py', 'pipeline.py', 'facts_memory.py', 'review_followup.py',
        'codebook_memory.py', 'decode.py', 'data/tasks.py', 'data/synthfacts.py',
        'data/realknow.py', 'data/review_tasks.py', 'training/sft.py',
        'training/base.py', 'training/_batching.py']
    manifest = {'version': 1, 'depths': list(DEPTHS), 'development_seeds': [80,81],
        'confirmation_seeds': list(range(82,87)), 'runs': runs, 'corpus': str(corpus),
        'source_url': f'https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/{SOURCE_REVISION}/databricks-dolly-15k.jsonl',
        'license': 'CC-BY-SA-3.0', 'acquisition_microbatches': 600, 'restudy_microbatches': 8,
        'primary': 'record exact-first acquired-minus-withheld gain gap after disjoint C restudy',
        'utility': '64 held-out summaries: mean reference-token log probability and lowercased word ROUGE-L F1, no stemming, generation cap128',
        'selection': 'smallest depth passing both development seeds; otherwise fixed1600 boundary confirmation',
        'human_validated': False,
        'code_sha256': {str(ROOT/'recoverable_forgetting'/p): digest(ROOT/'recoverable_forgetting'/p) for p in tracked}}
    atomic_json(corpus, data)
    manifest['corpus_sha256'] = digest(corpus)
    atomic_json(root/'manifest.json', manifest)
    return manifest


def eligibility(acquisition, baseline):
    # Guard against a mere exact-format change: require low mention-based recall too.
    acquired = all(acquisition['targets'][a]['means']['strict_first_line'] >= .8 for a in 'AC')
    forgotten = all(baseline['targets'][a]['means']['legacy'] <= .1 for a in 'AC')
    improvement = baseline['utility']['mean_token_logprob'] - acquisition['utility']['mean_token_logprob']
    return {'eligible': acquired and forgotten and improvement >= .05,
            'acquired': acquired, 'forgotten': forgotten, 'utility_ll_improvement': improvement}


def choose_depth(manifest):
    decisions = []
    for entry in manifest['runs'][:2]:
        result = json.loads(Path(entry['output']).read_text())
        if result['status'] != 'complete' or result['role'] != 'development' or result.get('restudy'):
            raise ValueError('Development must complete without restudy before selection')
        for depth in DEPTHS:
            decisions.append({'seed': entry['config']['seed'], 'depth': depth,
                **eligibility(result['stages']['acquisition'], result['depths'][str(depth)])})
    passing = [d for d in DEPTHS if all(x['eligible'] for x in decisions if x['depth']==d)]
    return {'depth': min(passing) if passing else 1600,
            'mode': 'eligible_confirmation' if passing else 'boundary_confirmation', 'decisions': decisions}


def rouge_l(prediction, reference):
    a, b = re.findall(r'\w+', prediction.casefold()), re.findall(r'\w+', reference.casefold())
    if not a or not b:
        return 0.
    previous = [0] * (len(b)+1)
    for word in a:
        current = [0]
        for j, other in enumerate(b):
            current.append(previous[j]+1 if word==other else max(previous[j+1], current[-1]))
        previous = current
    return 2*previous[-1]/(len(a)+len(b))


def run(manifest_path, index):
    import torch
    from .config import ExperimentConfig
    from . import checkpoint as ckpt
    from .data.tasks import NewTask
    from .data.synthfacts import build_semantic_fact_task
    from .facts_memory import _train
    from .pipeline import build_models, _seed_everything
    from .review_followup import evaluate, frozen_task
    from .codebook_memory import _mean_logliks
    manifest_path = Path(manifest_path)
    m = json.loads(manifest_path.read_text())
    for path, expected in m['code_sha256'].items():
        if digest(path) != expected:
            raise ValueError(f'Frozen code changed: {path}')
    if digest(m['corpus']) != m['corpus_sha256']:
        raise ValueError('Frozen corpus changed')
    entry = m['runs'][index]; cfg = ExperimentConfig.from_dict(entry['config'])
    out = Path(entry['output'])
    if out.exists():
        previous = json.loads(out.read_text())
        if previous['status']=='complete' and previous['manifest_sha256']==digest(manifest_path):
            return
        raise FileExistsError('Inspect partial run before a technical retry')
    choice = choose_depth(m) if entry['role']=='confirmation' else None
    depths = [choice['depth']] if choice else list(DEPTHS)
    corpus = json.loads(Path(m['corpus']).read_text())
    train = NewTask('dolly_summaries', [(r['prompt'],r['answer']) for r in corpus['train']], [], lambda p,c: 0., [])
    data = entities(cfg.seed)
    acquisition = build_semantic_fact_task('acquisition', data['A']+data['C'], ('acquisition','acquisition_alt'))
    restorers = {a: build_semantic_fact_task(a, data[a], 'restoration') for a in 'ABC'}
    evals = {a: frozen_task(data[a], 'record') for a in 'ABC'}
    _seed_everything(cfg.seed)
    _, ft, model, tokenizer = build_models(cfg, separate_full_base=False)
    for p,c in train.sft_examples + [(r['prompt'],r['answer']) for r in corpus['heldout']]:
        if len(tokenizer(p,add_special_tokens=True).input_ids)+len(tokenizer(c,add_special_tokens=False).input_ids)+1 > cfg.seq_len:
            raise ValueError('Tokenization changed; no silent truncation')
    result = {'status':'running', 'role':entry['role'], 'manifest_sha256':digest(manifest_path),
        'config':cfg.to_dict(), 'selection':choice, 'entities':data, 'stages':{}, 'depths':{}, 'restudy':{},
        'runtime': {'torch':torch.__version__, 'cuda':torch.version.cuda, 'gpu':torch.cuda.get_device_name(),
            'model_commit':getattr(model.config,'_commit_hash',None),
            'tokenizer_sha256':hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()}}
    def measure():
        targets = {a:evaluate(ft,t,cfg) for a,t in evals.items()}
        pairs = [(r['prompt'],r['answer']) for r in corpus['heldout']]
        ll = _mean_logliks(ft,pairs,cfg.seq_len,batch_size=1)
        raw = [ft.generate(p,temperature=0.,n=1,max_new_tokens=128)[0] for p,_ in pairs]
        scores = [rouge_l(c,g) for c,(_,g) in zip(raw,pairs)]
        return {'targets':targets, 'utility':{'mean_token_logprob':statistics.mean(ll),
            'rouge_l':statistics.mean(scores), 'items':[{'source_index':r['source_index'],
                'raw_completion':c,'mean_token_logprob':l,'rouge_l':s}
                for r,c,l,s in zip(corpus['heldout'],raw,ll,scores)]}}
    def save():
        atomic_json(out,result)
    result['stages']['base']=measure(); save()
    _seed_everything(cfg.seed)
    _train(model,tokenizer,acquisition,cfg,600,cfg.seed)
    acq_path=str(out.parent/'checkpoints/acquisition')
    ckpt.save(model,acq_path)
    result['stages']['acquisition']=measure(); save()
    for depth in depths:
        if not ckpt.load_into(model,acq_path):
            raise RuntimeError('Missing acquisition checkpoint')
        _seed_everything(cfg.seed+10000)
        _train(model,tokenizer,train,cfg,depth,cfg.seed+10000)
        post_path=str(out.parent/f'checkpoints/interference{depth}')
        ckpt.save(model,post_path)
        result['depths'][str(depth)]=measure(); save()
        if choice:
            result['eligibility']=eligibility(result['stages']['acquisition'],result['depths'][str(depth)])
            for arm in 'ABC':
                if not ckpt.load_into(model,post_path):
                    raise RuntimeError('Missing post-interference checkpoint')
                _seed_everything(cfg.seed+30000)
                _train(model,tokenizer,restorers[arm],cfg,8,cfg.seed+30000)
                result['restudy'][arm]=measure(); save()
        logging.info('seed=%d depth=%d complete',cfg.seed,depth)
    result['status']='complete'; save()


def summarize(manifest_path):
    m=json.loads(Path(manifest_path).read_text()); choice=choose_depth(m)
    rows=[]
    for entry in m['runs'][2:]:
        r=json.loads(Path(entry['output']).read_text())
        if r['status']!='complete' or r['manifest_sha256']!=digest(manifest_path) or r['selection']!=choice:
            raise ValueError('Incomplete or mismatched confirmation')
        before=r['depths'][str(choice['depth'])]
        for metric in ('strict_first_line','legacy','strict_full_completion'):
            means=lambda cell,a:cell['targets'][a]['means'][metric]
            initial=means(before,'A')-means(before,'B')
            for mode in ('direct','disjoint'):
                a=r['restudy']['A' if mode=='direct' else 'C']
                b=r['restudy']['B' if mode=='direct' else 'C']
                gap=means(a,'A')-means(b,'B')
                rows.append({'seed':entry['config']['seed'],'metric':metric,'mode':mode,
                    'eligible':r['eligibility']['eligible'],'acquisition_A':means(r['stages']['acquisition'],'A'),
                    'post_B_A':means(before,'A'),'post_B_B':means(before,'B'),
                    'final_gap':gap,'gain_gap':gap-initial,
                    'utility_ll_change_A':a['utility']['mean_token_logprob']-before['utility']['mean_token_logprob'],
                    'utility_ll_change_B':b['utility']['mean_token_logprob']-before['utility']['mean_token_logprob'],
                    'utility_rouge_change_A':a['utility']['rouge_l']-before['utility']['rouge_l'],
                    'utility_rouge_change_B':b['utility']['rouge_l']-before['utility']['rouge_l']})
    return {'status':'complete','manifest_sha256':digest(manifest_path),'selection':choice,'per_seed':rows}


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--manifest',type=Path); p.add_argument('--index',type=int)
    p.add_argument('--prepare',type=Path); p.add_argument('--source',type=Path); p.add_argument('--summarize',action='store_true')
    args=p.parse_args(); logging.basicConfig(level=logging.INFO)
    if args.prepare:
        prepare(args.prepare,args.source)
    elif args.summarize:
        atomic_json(args.manifest.parent/'summary.json',summarize(args.manifest))
    else:
        run(args.manifest,args.index)
