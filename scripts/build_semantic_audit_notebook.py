"""Build and execute the source-backed semantic replay audit companion."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "research-evaluations/semantic-audit-validation-2026-09-08.ipynb"


def build():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    notebook = nbf.v4.new_notebook(cells=[
        md("""# Semantic recovery: independent scoring and wording audit

## tl;dr
All seven prescribed semantic seeds are complete. Exact-scored disjoint
eight-microbatch final gaps are **0.35 ± 0.22** on record prompts and
**0.43 ± 0.23** on interview prompts (paired-seed mean ± sample SD).
Seed 42 has zero gain under both new views, so transfer is not uniform.

## Context & Methods
Companion validation for the ICLR manuscript, 2026-09-08. It reads the
21-cell audit of each saved checkpoint, checks prompt separation, and
independently recomputes every reported contrast from raw item scores.
No GPU execution, training, or source mutation occurs here.

### Key Assumptions
- Seven seeds (1,2,3,4,5,42,43), retained regardless of outcome.
- SD is over paired seed contrasts, using n−1; not item-level uncertainty.
- Exact equality tests scoring sensitivity, not semantic correctness.
- The development view helped choose the historical pilot recipe; the
  record/interview views were added later and never selected a training recipe.
- There is no acquisition-stage evaluation under these two new views.
  They test post-restudy transfer, not a measured full acquire–lose–recover
  trajectory under those exact prompts.
- Reproduction requires the local project artifacts, NumPy, nbformat,
  nbclient and ipykernel. Run the builder from the project environment.

## Data
### 1. Validate sources and freeze identities"""),
        code('''import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev
from recoverable_forgetting.analysis.review_followup import validate_complete
from recoverable_forgetting.data.synthfacts import build_entity_splits, build_semantic_fact_task
from recoverable_forgetting.review_followup import frozen_task

root = Path.cwd()
if not (root / "results/recoverable_forgetting").exists():
    root = root.parent
audit_root = root / "results/recoverable_forgetting/review_20260907"
seeds = (1, 2, 3, 4, 5, 42, 43)
audits, cells = {}, {}
for seed in seeds:
    path = audit_root / f"semantic_holdout_llama3b/seed{seed}.json"
    data = json.loads(path.read_text())
    assert data["status"] == "complete"
    validate_complete(data)
    source = Path(data["spec"]["source"])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == data["spec"]["source_sha256"]
    assert data["spec"]["config"]["seed"] == seed
    assert data["spec"]["budgets"] == [2, 4, 8, 16, 32]
    audits[seed] = data
    cells[seed] = {tuple(cell["key"]): cell for cell in data["cells"]}
    print(seed, "21 cells validated; audit SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
summary = json.loads((audit_root / "audit_summary.json").read_text())
rows = [row for row in summary["summary"] if row["family"] == "semantic_holdout_llama3b"]
assert rows and all(row["complete_family"] and row["n_seeds"] == 7 for row in rows)
'''),
        md("### 2. Verify new-view prompts and absence from training"),
        code('''for seed in seeds:
    config = audits[seed]["spec"]["config"]
    entity_sets = build_entity_splits(seed, n_per_split=config["method_kwargs"].get("sh_entities_per_set", 30))
    entities = dict(zip("ABC", (entity_sets[name] for name in ("acquired", "novice", "interference"))))
    training = {prompt for group in entities.values() for prompt, _ in
                build_semantic_fact_task("audit", group,
                    ("acquisition", "acquisition_alt", "restoration")).sft_examples}
    old_view = {prompt for group in entities.values() for prompt, _ in
                build_semantic_fact_task("audit", group, "acquisition").eval_examples}
    baseline = cells[seed]["baseline", 0, "none", 1.0]
    for view in ("record", "interview"):
        for target in "AB":
            observed = baseline["evaluation"][view][target]["items"]
            expected = frozen_task(entities[target], view).eval_examples
            assert [(item["prompt"], item["gold_variants"][0]) for item in observed] == expected
            assert not {item["prompt"] for item in observed} & (training | old_view)
print("All seven seeds: new-view targets match reconstructed facts; no old training/evaluation prompt overlap.")
'''),
        md("""## Results
### 3. Independently recompute all paired contrasts
This uses standard-library mean/stdev over raw item scores, then checks the
saved analyzer output. It does not calculate differences between rounded means."""),
        code('''def item_mean(cell, view, target, metric):
    return mean(item[metric] for item in cell["evaluation"][view][target]["items"])

for row in rows:
    final, gain = [], []
    for seed in seeds:
        arm = "A" if row["restudy"] == "direct" else "C"
        key = row["order"], row["k"], arm, row["lr_scale"]
        a = cells[seed][key]
        b = cells[seed][row["order"], row["k"], "B", row["lr_scale"]] if arm == "A" else a
        baseline = cells[seed]["baseline", 0, "none", 1.0]
        view, metric = row["view"], row["metric"]
        gap = item_mean(a, view, "A", metric) - item_mean(b, view, "B", metric)
        change = gap - item_mean(baseline, view, "A", metric) + item_mean(baseline, view, "B", metric)
        final.append(gap)
        gain.append(change)
        saved = next(value for value in row["per_seed"] if value["seed"] == seed)
        assert isclose(saved["final_gap"], gap, abs_tol=1e-12)
        assert isclose(saved["gain_gap"], change, abs_tol=1e-12)
    for field, values in (("final_gap", final), ("gain_gap", gain)):
        assert isclose(row[field]["mean"], mean(values), abs_tol=1e-12)
        assert isclose(row[field]["sd"], stdev(values), abs_tol=1e-12)
print("Validated", len(rows), "view/budget/order/scorer contrasts from raw item outcomes.")
'''),
        md("### 4. Eight-step exact scoring and the non-recovering seed"),
        code('''def formatted(stat):
    return f"{stat['mean']:.6f} ± {stat['sd']:.6f}"

for view in ("development", "record", "interview"):
    for restudy in ("direct", "disjoint"):
        row = next(r for r in rows if (r["view"], r["restudy"], r["k"], r["order"], r["metric"]) ==
                   (view, restudy, 8, "historical", "strict_first_line"))
        print(view, restudy, "final", formatted(row["final_gap"]), "gain", formatted(row["gain_gap"]))
        if restudy == "disjoint":
            print("nonpositive gains:", [(p["seed"], p["gain_gap"]) for p in row["per_seed"] if p["gain_gap"] <= 0])
'''),
        md("### 5. Every exact-scored budget, without peak selection"),
        code('''for view in ("development", "record", "interview"):
    print(view, "| budget | direct final/gain | disjoint final/gain")
    for budget in (2, 4, 8, 16, 32):
        selected = [next(r for r in rows if (r["view"], r["restudy"], r["k"], r["order"], r["metric"]) ==
                    (view, arm, budget, "historical", "strict_first_line")) for arm in ("direct", "disjoint")]
        print(budget, *[formatted(r[field]) for r in selected for field in ("final_gap", "gain_gap")], sep=" | ")
'''),
        md("### 6. Check paired utility changes and historical replay drift"),
        code('''baseline = [cells[s]["baseline", 0, "none", 1.0]["interference_task_accuracy"] for s in seeds]
print("Held-out utility before restudy:", mean(baseline), "±", stdev(baseline))
for arm in "ABC":
    after = [cells[s]["historical", 8, arm, 1.0]["interference_task_accuracy"] for s in seeds]
    change = [end-start for start,end in zip(baseline, after)]
    print(arm, "after", mean(after), "±", stdev(after), "paired change", mean(change), "±", stdev(change))
drift = [abs(value) for data in audits.values() for cell in data["cells"]
         for value in cell["legacy_replay_drift"].values()]
assert drift and max(drift) == 0
print("Maximum original-verifier replay drift:", max(drift))
'''),
        md("""## Takeaways
The exact eight-step disjoint gap survives on both newly introduced views,
but seed42 has zero record recovery and zero interview gain. Average transfer
is therefore not uniform recovery. The original verifier exactly reproduces
the historical development-view scores; stricter scoring makes little
difference at k8 here. New-task utility after disjoint restudy averages
0.901786 ± 0.080290 versus 0.891741 ± 0.067873 before restudy, but paired
changes vary (0.010045 ± 0.103026). No guarantee of retained utility follows.
These synthetic-view checks are not a human semantic audit, and no
pre-interference measurements were collected under the two new phrasings."""),
    ])
    notebook.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    NotebookClient(notebook, timeout=300, resources={"metadata": {"path": str(ROOT)}}).execute()
    nbf.validate(notebook)
    nbf.write(notebook, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()
