"""Diagnose the recovery-loop CUDA memory leak on a tiny model.

Runs repeated generate() calls (as _task_recovery does) and prints
torch.cuda.memory_allocated growth, then tests candidate fixes:
  (A) baseline (current generate)
  (B) + del model._cache / past_key_values after each call
  (C) + gc.collect()
"""
import gc, torch
from recoverable_forgetting.config import ExperimentConfig
from recoverable_forgetting.pipeline import build_models
from recoverable_forgetting.data.tasks import load_task

cfg = ExperimentConfig(model_name="Qwen/Qwen3-0.6B", finetune_mode="lora",
                       max_new_tokens=64, gen_batch_size=16)
base_w, ft_w, trainable, tok = build_models(cfg)
task = load_task("trace_fomc", n=64, seed=0)
ev = task.eval_examples[:60]

def mb():
    return torch.cuda.memory_allocated() / 1e9

def run(label, clear_cache=False, do_gc=False):
    torch.cuda.empty_cache(); gc.collect()
    start = mb()
    for i, (prompt, gold) in enumerate(ev):
        for T in (1.0, 1.5, 2.0):
            _ = ft_w.generate(prompt, temperature=T, n=32, max_new_tokens=64)
        if clear_cache:
            for attr in ("_cache", "cache"):
                if getattr(ft_w.model, attr, None) is not None:
                    setattr(ft_w.model, attr, None)
        if do_gc:
            gc.collect(); torch.cuda.empty_cache()
        if i % 15 == 0:
            print(f"  [{label}] probe {i:3d}  allocated={mb():.2f} GB  (+{mb()-start:.2f})", flush=True)
    print(f"  [{label}] END allocated={mb():.2f} GB  delta={mb()-start:.2f} GB", flush=True)

print("weights-only allocated:", f"{mb():.2f} GB", flush=True)
print(f"model has _cache attr: {hasattr(ft_w.model, '_cache')}", flush=True)
run("A-baseline")
run("B-clearcache", clear_cache=True)
run("C-clear+gc", clear_cache=True, do_gc=True)
print("DONE")
