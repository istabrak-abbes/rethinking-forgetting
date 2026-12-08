# Handoff: experiments to run

Thanks for running these. Each experiment is a short, independent GPU job that writes small result JSONs. Please send those JSONs back; the checkpoints stay with you.

There are two sets.

| Set | What it tests | Jobs | Time per job (A100) |
|---|---|---|---|
| **Crossed cell** | LoRA acquisition, then full fine-tuning interference, then an identical fresh-LoRA restudy. This is the last of four cells in a crossed design. | 5 (seeds 42 43 44 46 47) | about 0.5 h |
| **Dose sweep** | The same interference method at increasing doses. Alpaca with LoRA (lr 1e-3) at 100, 200, 400 and 1600 steps; DBpedia with full fine-tuning (lr 1e-4) at 100, 200, 800 and 1600 steps. Each job runs the full factorial and then the restorer sweep. | 40 (8 doses × 5 seeds) | about 1.5 h |

The total is about 60 GPU-hours.

## Hardware

- **GPU:** one per job. Use **80 GB** for the crossed cell and for every `dose_fdbp_*` job, since these do full fine-tuning of a 3B model. The `dose_alp_*` jobs fit in 40 GB.
- **CPU RAM:** 96 GB for the full-fine-tuning jobs, which save and reload a 6.4 GB state dict. 48 GB is enough otherwise.
- **Disk:** about 130 GB if you keep all the full-fine-tuning checkpoints (6.4 GB × 20). You can delete them after each job's restorer step finishes.

## Setup (once)

```bash
git clone <this repo> && cd rethink_forgetting
python -m venv .venv && source .venv/bin/activate      # Python 3.11
pip install -r requirements.txt                         # torch 2.7.1, transformers 4.53.0, peft 0.20.0

export HF_HOME=/path/with/space/huggingface              # model + dataset cache
huggingface-cli login                                   # needs access to meta-llama/Llama-3.2-3B (gated)
HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 python scripts/handoff_prefetch.py

bash scripts/handoff_run.sh setup                       # copies our question sets into place
```

`setup` copies `handoff/splits/*.json`, the exact facts in sets A, B and C for each seed, into the paths the code reads. Your runs then use the same facts as ours and are directly comparable. Please don't skip this step.

## Run

Get every command, one per line:

```bash
bash scripts/handoff_run.sh list
```

Each line is one GPU job, and the lines can run in any order and in parallel. The dose jobs run the factorial first and then the restorers for that same seed, inside one command. With Slurm, for example:

```bash
bash scripts/handoff_run.sh list | while read cmd; do
  sbatch --gres=gpu:1 --mem=96G --time=6:00:00 --wrap "source .venv/bin/activate; export HF_HOME=$HF_HOME; $cmd"
done
```

Each command skips any run whose result file already exists, so if a job dies, just resubmit the same line.

## Send back

```bash
bash scripts/handoff_collect.sh      # -> handoff_results.tar.gz (JSON only, a few MB)
```

This packs `results/recoverable_forgetting/resub_review/crossed/*.json` and the `resub_map/dose_*` result JSONs.

## Quick sanity checks

- **Crossed cell** (log line `[crossed lora/full SEED] post-A ... post-B ...`): access on A after acquisition is about 0.9, and after interference it is near 0.
- **`dose_fdbp_s1600` and `dose_alp_s1600`:** access on A after interference is near 0.
- **The smallest doses** (100 steps) can leave some access. That is expected; it is the point of the sweep.

## Code map

| Path | Contents |
|---|---|
| `recoverable_forgetting/resub_review.py` | `crossed` |
| `recoverable_forgetting/resub_map.py` | `full`, `rest`, and the dose cells |
| `recoverable_forgetting/realknow_memory.py` | the randomized factorial |
| `recoverable_forgetting/rebuttal_exps.py` | the restorer sweep (WikiText, NQ, true C, constant answer) |
