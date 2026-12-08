"""Numerically robust replay of the locked diagnostic analysis.

The original frozen implementation is retained unchanged. The only fit change
is the analytic optimum for intercept-only regression (training prevalence).
"""
import argparse
import json
from pathlib import Path
import numpy as np
from recoverable_forgetting.persistence_diagnostic import atomic_json, digest


def fit_predict(x, y, test):
    """L2 logistic regression: sum logloss + .5 * ||nonintercept beta||^2."""
    x, test, y = np.asarray(x, float), np.asarray(test, float), np.asarray(y, float)
    if x.shape[1] == 0:
        return np.full(len(test), float(y.mean()))
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.)
    a = np.column_stack([np.ones(len(x)), (x-center)/scale])
    b = np.column_stack([np.ones(len(test)), (test-center)/scale])
    beta = np.zeros(a.shape[1]); penalty = np.ones(len(beta)); penalty[0] = 0
    def objective(w):
        z = a @ w
        return np.sum(np.logaddexp(0, z) - y*z) + .5*np.sum(penalty*w*w)
    for _ in range(100):
        z = a @ beta
        p = 1/(1+np.exp(-np.clip(z, -40, 40)))
        grad = a.T@(p-y)+penalty*beta
        if np.max(np.abs(grad)) < 1e-7:
            break
        h = a.T@((p*(1-p))[:, None]*a)+np.diag(penalty)+np.eye(len(beta))*1e-10
        step = np.linalg.solve(h, grad)
        old = objective(beta); fraction = 1.
        while fraction > 1e-8 and objective(beta-fraction*step) > old:
            fraction *= .5
        beta -= fraction*step
    else:
        raise RuntimeError("Logistic regression failed to converge")
    return 1/(1+np.exp(-np.clip(b@beta, -40, 40)))


def records(manifest_path, metric):
    m = json.loads(Path(manifest_path).read_text())
    rows = []
    for index, run in enumerate(m['runs']):
        path = Path(run['result'])
        if not path.exists():
            raise ValueError(f"Incomplete grid: missing {path}")
        d = json.loads(path.read_text())
        if d['status'] != 'complete' or d['spec']['manifest_sha256'] != digest(manifest_path):
            raise ValueError("Incomplete or mismatched grid")
        if d['spec']['config'] != run['config'] or d['spec']['index'] != index:
            raise ValueError("Result does not match its registered configuration")
        if set(d['depths']) != {'0','400','800'}:
            raise ValueError("Unexpected depth grid")
        for depth in m['depths']:
            stages = d['depths'][str(depth)]
            if set(stages) != {'baseline','probe','outcome'}:
                raise ValueError("Missing measurement cell")
            for arm in 'AB':
                columns = [stages[k]['targets'][arm]['items'] for k in ('baseline','probe','outcome')]
                if any(len(c) != 120 for c in columns):
                    raise ValueError("Unexpected target count")
                for base, probe, outcome in zip(*columns):
                    if len({i['prompt_sha256'] for i in (base,probe,outcome)}) != 1:
                        raise ValueError("Item misalignment")
                    values = [i[metric] for i in (base,probe,outcome)]
                    if any(v not in (0,1) for v in values):
                        raise ValueError("Nonbinary outcome")
                    ll, pll = [i['primary_gold_mean_token_logprob'] for i in (base,probe)]
                    if not np.isfinite([ll,pll]).all():
                        raise ValueError("Nonfinite likelihood")
                    rows.append({'model':run['config']['model_name'], 'seed':run['config']['seed'],
                        'depth':depth, 'arm':arm, 'y':outcome[metric],
                        'features':[base[metric], ll, probe[metric], pll-ll, float(arm=='A')]})
    return m, rows


def analyze(manifest_path):
    scores = []
    for metric in ('strict_first_line','legacy','strict_full_completion'):
        m, rows = records(manifest_path, metric)
        for model in sorted({r['model'] for r in rows}):
            train = [r for r in rows if r['model']==model and r['seed'] in m['fit_seeds']]
            test = [r for r in rows if r['model']==model and r['seed'] in m['test_seeds']]
            features = {'intercept':[], 'accuracy':[0], 'accuracy_likelihood':[0,1],
                        'plus_probe':[0,1,2,3], 'accuracy_likelihood_history':[0,1,4],
                        'plus_probe_history':[0,1,2,3,4]}
            predictions = {}
            for name, indices in features.items():
                predictions[name] = fit_predict(
                    [[r['features'][i] for i in indices] for r in train], [r['y'] for r in train],
                    [[r['features'][i] for i in indices] for r in test])
            for subset in ('all','positive_depth','acquired_only'):
                for seed in m['test_seeds']:
                    selected = [i for i,r in enumerate(test) if r['seed']==seed and
                        (subset!='positive_depth' or r['depth']>0) and
                        (subset!='acquired_only' or r['arm']=='A')]
                    gold = np.array([test[i]['y'] for i in selected])
                    brier = {k:float(np.mean((v[selected]-gold)**2)) for k,v in predictions.items()}
                    scores.append({'metric':metric,'model':model,'subset':subset,'seed':seed,
                        'n_items':len(selected),'brier':brier,
                        'probe_improvement':brier['accuracy_likelihood']-brier['plus_probe'],
                        'probe_improvement_given_history':brier['accuracy_likelihood_history']-
                            brier['plus_probe_history']})
    return {'status':'complete','manifest_sha256':digest(manifest_path),
            'analysis_sha256':digest(__file__), 'per_seed':scores,
            'interpretation':'Positive improvement favors probe; test seeds are the uncertainty unit. '
             'Prediction is not a causal mediation analysis. Synthetic automated scoring only.'}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    atomic_json(a.output, analyze(a.manifest))
