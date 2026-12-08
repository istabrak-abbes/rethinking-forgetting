> **Collaborators running experiments: start with [HANDOFF.md](HANDOFF.md).** The text below describes an earlier stage of the project.

# Most Catastrophic Forgetting Is Recoverable

Code for the flagship study **"Most Catastrophic Forgetting Is Recoverable:
Separating Permanent (Support) from Soft (Temperature) Forgetting, and Why
On-Policy RL Avoids the Permanent Part"** (`proposal-FLAGSHIP-recoverable-forgetting.pdf`).

The central claim: most reported catastrophic forgetting in LLM fine-tuning is
**soft** — a redistribution of probability mass that a single per-input
decode-time temperature undoes for free. The only irreducible damage is
**permanent** forgetting (an output evicted below a finite decoder's reach), and
it is exactly the part that distinguishes SFT (which evicts) from on-policy RL
(which does not).

```
(acc_base - acc_deploy)  =  (acc_base - acc_retemp)  +  (acc_retemp - acc_deploy)
   total forgetting      =    PERMANENT (the floor)  +    SOFT (recoverable)

rho = soft / total  ∈ [0,1]      PF = permanent-forgetting rate
```

## What this repo measures

1. **The decomposition** (`probe_eval.py`, `temperature.py`, `metrics.py`) —
   fine-tune a model, then split the old-ability accuracy drop into permanent
   vs soft using the per-input temperature recovery operator
   `T*(x') = argmax_T (1/|τ|) Σ_t log π_T(o_t | s_t)`. Computed analytically from
   one teacher-forced pass per probe (logits don't depend on T). Reports both an
   **oracle** per-input `T*(x')` (the recoverable upper bound) and an honest
   **global** `T*` fit on a calibration split and evaluated on a disjoint test
   split (the deployable number; addresses the "temperature overfit" threat).

2. **The SFT/RL split** (`training/`) — SFT, SFT+label-smoothing (the cure),
   GRPO, GRPO+KL-leash, and replay, behind one `FineTuner` interface.

3. **The mechanism** (`mechanism/`) — a tiny from-scratch transformer where the
   NTK is computable, validating the master equation term by term:
   SFT forgetting is a kernel **mean** (grows ~O(t)); GRPO's is a **covariance**
   (bounded ~O(1)); and cross-input alignment predicts which probes break (H5).

## Quick start

```bash
# 0. install (or reuse the cluster jet_fingerprinting env)
pip install -r requirements.txt

# 1. the controlled mechanism experiment (CPU, seconds) — validates H5
python -m recoverable_forgetting.cli mechanism --seed 0 --out results/mechanism/seed0.json
#   SFT slope/step=+0.0074  GRPO slope/step=+0.0002
#   master-eq one-step pearson  SFT=0.999  GRPO=1.000   H5 alignment=0.998

# 2. one real-model grid cell (GPU)
python -m recoverable_forgetting.cli run --config configs/mvp.yaml --set method=grpo seed=1

# 3. render the figures + headline table
python -m recoverable_forgetting.analysis.figures \
    --results results/recoverable_forgetting --mechanism results/mechanism --out figures/
```

## Real benchmarks

The probes and new tasks load real, cached HF datasets (offline-safe on the
cluster), falling back to synthetic only when a dataset is absent:

| Old-ability probe | Source | Scoring |
|---|---|---|
| `mmlu` / `mmlu_stem` | `cais/mmlu` | letter-answer MC (chat) |
| `arc_challenge` / `arc_easy` | `allenai/ai2_arc` | letter-answer MC (chat) |
| `winogrande` | `allenai/winogrande` | sentence-likelihood cloze (raw) |
| `arithmetic` | synthetic | generative + verifier |

| New task | Source | Verifier (for RL) |
|---|---|---|
| `gsm8k` | `openai/gsm8k` | final-answer exact match |
| `synthetic_math` | synthetic | final-answer exact match |

Two methodological knobs matter on real data:
`filter_base_correct: true` restricts the decomposition to probes the base
actually answered (forgetting is only defined on retained ability), and
`use_chat_template: true` evaluates instruct models in their native format
(thinking disabled). The end-to-end real run:

```bash
# GSM8K (new task) → forgetting of MMLU/ARC-Challenge/WinoGrande, Qwen3-1.7B
bash scripts/submit_real_gsm8k.sh 42 main      # SFT / SFT+smooth / GRPO / GRPO+KL
python -m recoverable_forgetting.analysis.figures   # PF/rho table + Figs 1–2
```

## Running on SLURM

Matches the smart-lora conventions (a100, `--partition=long`, HF cache, the
`jet_fingerprinting` Python). Submitters are **idempotent** — they skip cells
whose result JSON already exists.

```bash
# fan the (method × seed) grid out across jobs for the MVP config
bash scripts/submit_grid.sh configs/mvp.yaml

# real-data variant
bash scripts/submit_grid.sh configs/gsm8k_llama1b.yaml

# the mechanism experiment across seeds (cheap, CPU)
bash scripts/submit_mechanism.sh
```

Edit `METHODS`/`SEEDS` in `scripts/submit_grid.sh` to walk the scaling ladder
(proposal §9). Per-cell SLURM resources live in `scripts/submit_recoverable.sh`.

## Extending it (everything is a registry)

| Add a… | Where | How |
|---|---|---|
| probe set (old ability) | `data/probes.py` | `@PROBES.register("name")` returning `List[ProbeItem]` |
| new-task corpus | `data/tasks.py` | `@TASKS.register("name")` returning `NewTask` |
| fine-tuning method | `training/` | subclass `FineTuner`, `@METHODS.register("name")` |
| decoder / model backend | `decode.py` | provide `score` + `generate` |

For example, to use TRL's `GRPOTrainer` instead of the built-in one, register a
new method that wraps it — the pipeline and metrics are unchanged. Probes are
either **multiple-choice** (scored analytically, closed-set) or **generative**
(sampled + verified); both expose a `gold` continuation that `T*(x')` is fit to.

## Layout

```
recoverable_forgetting/
  config.py          ExperimentConfig — one grid cell (YAML/JSON/CLI)
  registry.py        the tiny registry used by every extension point
  temperature.py     the per-input recovery operator T*(x')   (the heart)
  metrics.py         decompose / aggregate / PF(N) / support-PF / spearman
  decode.py          ModelWrapper, ScoredSequence, closed-set MC probability
  probe_eval.py      EvalEngine: (base, ft, probes) -> decomposition + PF(N)
  data/              probes (old ability) + new-task corpora registries
  training/          SFT / SFT+smooth / GRPO / GRPO+KL / replay
  mechanism/         tiny transformer + NTK mean-vs-covariance validation
  analysis/figures.py  Fig 1 (split) / Fig 2 (PF(N)) / Fig 3 (mechanism) + table
configs/             mvp.yaml (offline), gsm8k_llama1b.yaml (real data)
scripts/             env.sh + idempotent SLURM submitters
tests/               pure-core, mechanism (scientific claims), CPU integration
```

## Tests

```bash
python -m pytest tests/ -q     # 18 tests: metrics identity, T* recovery,
                               # master equation (pearson>0.9), SFT/RL split,
                               # and full CPU pipeline wiring
```

The mechanism tests assert the proposal's predictions directly, so they double
as a falsification gate: if the master equation or the SFT/RL split breaks, CI
goes red.
