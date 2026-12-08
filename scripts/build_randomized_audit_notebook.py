"""Build and execute the bounded, source-backed randomized audit companion.

Requires nbformat, nbclient and ipykernel; writes only the named notebook.
Run from the repository root. Original experiment artifacts are read-only.
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "research-evaluations/randomized-audit-validation-2026-09-08.ipynb"


def build():
    markdown = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    notebook = nbf.v4.new_notebook(cells=[
        markdown("""# Randomized acquisition: scoring and utility audit

## tl;dr
All seven prescribed seeds are retained. At eight restudy microbatches,
the exact-first-answer final gap is **0.735238 ± 0.062386** and the gain gap
is **0.700952 ± 0.086789** (paired-seed mean ± sample SD). Both are positive
in every seed. Seed 47 has zero DBpedia accuracy in the original run and
the new held-out audit; the new audit did not introduce this failure.
Its cause remains unisolated. Recovery is not evidence that every run
successfully learned the new task.

## Context & Methods
Companion data-quality check for the ICLR manuscript, 2026-09-08.
Read only the frozen seven-seed family and its original source files.
Validate complete cell coverage and raw outcomes using the project validator,
then independently recompute gaps with Python's standard-library statistics.

### Key Assumptions
- Seeds, not items, are the uncertainty unit; SD uses n−1.
- Exact equality is a scoring-sensitivity test, not a semantic oracle.
- Historical DBpedia evaluation uses a training slice; the new audit uses
  a disjoint held-out slice. Their scores are not interchangeable.
- Zero scores in both sources locate the failure before the new audit;
  they do not identify its mechanism. No seed is removed post hoc.
- Raw local artifacts and the project environment are required to rerun.

## Data
### 1. Load and fingerprint the bounded sources"""),
        code('''import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from recoverable_forgetting.analysis.review_followup import validate_complete

root = Path.cwd()
if not (root / "results/recoverable_forgetting").exists():
    root = root.parent
results = root / "results/recoverable_forgetting"
seeds = (42, 43, 44, 46, 47, 48, 49)
family = results / "review_20260908_pairs/realknow_llama3b_randomized"
original = results / "realknow_llama3b_randomized/realknow_memory"
audits, sources = {}, {}
fingerprints = []
for seed in seeds:
    audit_path = family / f"seed{seed}.json"
    source_path = original / f"llama-3.2-3b__realknow_acquired_seed{seed}.json"
    audits[seed] = json.loads(audit_path.read_text())
    sources[seed] = json.loads(source_path.read_text())
    assert audits[seed]["status"] == "complete"
    validate_complete(audits[seed])
    for path in (audit_path, source_path):
        fingerprints.append((str(path.relative_to(root)),
                             hashlib.sha256(path.read_bytes()).hexdigest()))
print("Validated complete seeds:", seeds)
for path, digest in fingerprints:
    print(path, digest)
'''),
        markdown("""## Results
### 2. Recompute paired gaps directly from item scores"""),
        code('''def cells_for(seed):
    return {tuple(cell["key"]): cell for cell in audits[seed]["cells"]}

def score(cell, target, metric):
    return mean(item[metric] for item in cell["evaluation"]["canonical"][target]["items"])

def describe(values):
    return {"mean": mean(values), "sample_sd": stdev(values),
            "positive_seeds": sum(value > 0 for value in values)}

for metric in ("legacy", "strict_first_line", "strict_full_completion"):
    final, gain = [], []
    for seed in seeds:
        cells = cells_for(seed)
        baseline = cells["baseline", 0, "none", 1.0]
        a = cells["historical", 8, "A", 1.0]
        b = cells["historical", 8, "B", 1.0]
        gap = score(a, "A", metric) - score(b, "B", metric)
        final.append(gap)
        gain.append(gap - score(baseline, "A", metric) + score(baseline, "B", metric))
    print(metric, "final", describe(final), "gain", describe(gain))
    if metric == "strict_first_line":
        assert abs(mean(final) - .7352380952380952) < 1e-9
        assert all(value > 0 for value in final + gain)
'''),
        markdown("### 3. Reconcile new-task utility with original runs"),
        code('''utility_rows = []
for seed in seeds:
    cells = cells_for(seed)
    baseline = cells["baseline", 0, "none", 1.0]["interference_task_accuracy"]
    a = cells["historical", 8, "A", 1.0]["interference_task_accuracy"]
    b = cells["historical", 8, "B", 1.0]["interference_task_accuracy"]
    utility_rows.append({"seed": seed, "historical_training_slice": sources[seed]["b_task_acc"],
                         "heldout_baseline": baseline, "heldout_A8": a, "heldout_B8": b,
                         "paired_change_A": a - baseline, "paired_change_B": b - baseline})
for row in utility_rows:
    print(row)
for field in ("heldout_baseline", "heldout_A8", "heldout_B8", "paired_change_A", "paired_change_B"):
    print(field, describe([row[field] for row in utility_rows]))
assert sources[47]["b_task_acc"] == 0
assert all(cell["interference_task_accuracy"] == 0
           for cell in audits[47]["cells"] if cell["key"][0] != "acquisition")
print("Seed 47 original final losses:",
      {key: sources[47][key] for key in ("phase1_final_loss", "phase2_final_loss")})
'''),
        markdown("""### 4. Check the still-unannotated blinded exports
Only the two CSVs are inspected here, not their unblinding keys. The uniform
sample can support a response-occurrence error-rate estimate after labeling;
the disagreement-enriched sample cannot. These are not yet human judgments."""),
        code('''blinded = results / "review_20260908_pairs/blinded_review"
for name in ("uniform", "disagreements"):
    with (blinded / f"{name}.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({row["review_id"] for row in rows}) == 200
    assert set(rows[0]) == {"review_id", "prompt", "gold_variants", "raw_completion", "judgment", "reason"}
    labeled = sum(bool(row["judgment"].strip()) for row in rows)
    print(name, "rows:", len(rows), "labeled:", labeled)
'''),
        markdown("""## Takeaways
- The all-seed randomized behavioral gap survives both exact scorers.
- Seed 47's classification failure is present in the original source and
  in all post-interference replay cells. It stays in the analysis.
- Mean held-out utility is 0.745536 ± 0.350312 before restudy and
  0.690848 ± 0.353089 after acquired-item restudy: neither consistently
  successful interference learning nor reliably preserved utility follows.
- Human semantic validation remains outstanding. Do not interpret exact
  scoring or this computational audit as independent human annotation.
- No source artifacts were modified and no new training was performed by
  this notebook. The companion Markdown report records manuscript changes."""),
    ])
    notebook.metadata.kernelspec = {
        "display_name": "Python 3", "language": "python", "name": "python3"
    }
    NotebookClient(notebook, timeout=300, resources={"metadata": {"path": str(ROOT)}}).execute()
    nbf.validate(notebook)
    nbf.write(notebook, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()
