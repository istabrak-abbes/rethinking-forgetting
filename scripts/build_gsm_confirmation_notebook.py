"""Build a read-only validation notebook only after all five audits complete.

Requires nbformat, nbclient and ipykernel. No experiment source is modified.
"""
import json
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
FAMILY = ROOT / "results/recoverable_forgetting/review_20260908_gsm8k_confirmation"
OUTPUT = ROOT / "research-evaluations/gsm-confirmation-validation-2026-09-08.ipynb"
SEEDS = (60, 61, 62, 63, 64)


def require_complete():
    """Prevent an incomplete family from producing a final-looking notebook."""
    incomplete = []
    for seed in SEEDS:
        path = FAMILY / f"scoring_audit_seed{seed}.json"
        if not path.exists() or json.loads(path.read_text()).get("status") != "complete":
            incomplete.append(seed)
    if incomplete:
        raise RuntimeError(f"Confirmation incomplete; awaiting seeds {incomplete}")


def build():
    require_complete()
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    notebook = nbf.v4.new_notebook(cells=[
        md("""# GSM8K interference: frozen five-seed confirmation

## tl;dr
All five prescribed runs are complete. Original-verifier eight-step gain
gaps are **0.10 ± 0.07** (direct) and **0.18 ± 0.08** (disjoint), but most
factual recall remains after interference. GSM8K utility falls from
**0.20 ± 0.04** to **0.04 ± 0.01** after direct acquired-set restudy and
**0.05 ± 0.02** after disjoint restudy. Every seed loses utility.
No run is removed for weak acquisition, forgetting, or retained utility.

## Context & Methods
Read-only companion for the ICLR manuscript, 2026-09-08. Seed59 was used for
development. The original400-step pilot failed the frozen forgetting gate.
The800/1600-step calibration grid was completed before selecting800steps
using only acquisition, post-interference recall, and GSM8K utility. Restudy
outcomes played no part in that selection. Seeds60–64 confirm that fixed recipe.

### Key Assumptions
- The uncertainty unit is the seed; SD is sample SD (n−1) of paired contrasts.
- Historical budgets2,4,8,16,32 are all reported, without selecting a peak.
- Direct recovery contrasts independently restudied A and B branches;
  disjoint recovery contrasts A and B within the same C-restudied checkpoint.
- Exact scoring is a sensitivity test, not independent human semantic review.
- Historical acquisition and post-interference trajectories use the original
  verifier; the strict audit starts after interference, not before it.
- All local result artifacts and NumPy, nbformat, nbclient and ipykernel are
  required. Run scripts/build_gsm_confirmation_notebook.py from the project.

## Data
### 1. Validate complete inputs and frozen configuration"""),
        code('''import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev
from recoverable_forgetting.analysis.review_followup import validate_complete
from recoverable_forgetting.review_confirmation import confirmation_config

root = Path.cwd()
if not (root / "results/recoverable_forgetting").exists():
    root = root.parent
family = root / "results/recoverable_forgetting/review_20260908_gsm8k_confirmation"
manifest = json.loads((family / "manifest.json").read_text())
pilot_path = Path(manifest["pilot"])
assert hashlib.sha256(pilot_path.read_bytes()).hexdigest() == manifest["pilot_sha256"]
pilot = json.loads(pilot_path.read_text())
seeds = (60, 61, 62, 63, 64)
assert sorted(entry["seed"] for entry in manifest["runs"]) == list(seeds)
audits, cells, sources = {}, {}, {}
for seed in seeds:
    path = family / f"scoring_audit_seed{seed}.json"
    data = json.loads(path.read_text())
    assert data["status"] == "complete"
    validate_complete(data)
    entry = next(e for e in manifest["runs"] if e["seed"] == seed)
    assert data["spec"]["config"] == confirmation_config(pilot, seed, entry["output_dir"]).to_dict()
    assert data["spec"]["budgets"] == [2, 4, 8, 16, 32]
    source = Path(data["spec"]["source"])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == data["spec"]["source_sha256"]
    utility_examples = data["spec"]["new_task_examples"]
    assert len(utility_examples) == len({x[0] for x in utility_examples}) == 128
    assert data["spec"]["new_task_training_overlap"] == 0
    audits[seed] = data
    cells[seed] = {tuple(cell["key"]): cell for cell in data["cells"]}
    sources[seed] = json.loads(source.read_text())
    assert sources[seed]["config"] == data["spec"]["config"]
    assert [r["k"] for r in sources[seed]["restudy"]] == [2, 4, 8, 16, 32]
    for phase in ("post_A", "post_B"):
        for target in ("acquired_A", "acquired_C", "novice_B"):
            outcome = sources[seed][phase][target]
            assert len(outcome["per_item"]) == outcome["n"] == 150
            assert all(isinstance(value, bool) for value in outcome["per_item"])
            assert isclose(mean(outcome["per_item"]), outcome["greedy"], abs_tol=1e-12)
    print(seed, "validated; audit SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
summary = json.loads((family / "audit_summary.json").read_text())
rows = summary["summary"]
assert rows and all(r["complete_family"] and r["n_seeds"] == 5 for r in rows)
assert summary["completed"] == summary["expected"] == {family.name: 5}
'''),
        md("""## Results
### 2. Independently recompute all contrasts from raw items"""),
        code('''def score(cell, view, target, metric):
    return mean(item[metric] for item in cell["evaluation"][view][target]["items"])

def describe(values):
    return f"{mean(values):.6f} ± {stdev(values):.6f}"

for row in rows:
    final, gain = [], []
    for seed in seeds:
        arm = "A" if row["restudy"] == "direct" else "C"
        key = row["order"], row["k"], arm, row["lr_scale"]
        a = cells[seed][key]
        b = cells[seed][row["order"], row["k"], "B", row["lr_scale"]] if arm == "A" else a
        base = cells[seed]["baseline", 0, "none", 1.0]
        view, metric = row["view"], row["metric"]
        gap = score(a, view, "A", metric) - score(b, view, "B", metric)
        change = gap - score(base, view, "A", metric) + score(base, view, "B", metric)
        final.append(gap)
        gain.append(change)
        saved = next(p for p in row["per_seed"] if p["seed"] == seed)
        assert isclose(saved["final_gap"], gap, abs_tol=1e-12)
        assert isclose(saved["gain_gap"], change, abs_tol=1e-12)
    for field, values in (("final_gap", final), ("gain_gap", gain)):
        assert isclose(row[field]["mean"], mean(values), abs_tol=1e-12)
        assert isclose(row[field]["sd"], stdev(values), abs_tol=1e-12)
print("Raw-item recomputation verified", len(rows), "budget/order/scorer contrasts.")
'''),
        md("### 3. Acquisition, interference, and original-verifier forgetting"),
        code('''for target in ("A", "C"):
    before = [sources[s]["post_A"][f"acquired_{target}"]["greedy"] for s in seeds]
    after = [sources[s]["post_B"][f"acquired_{target}"]["greedy"] for s in seeds]
    drops = [a-b for a,b in zip(before, after)]
    print(target, "acquired", describe(before), "post-interference", describe(after),
          "paired drop", describe(drops))
    print("Every seed (seed, acquired, post-interference, drop):", list(zip(seeds, before, after, drops)))
print("Original GSM8K post-interference utility:", describe([sources[s]["b_task_acc"] for s in seeds]))
'''),
        md("### 4. Original-verifier results before the scoring replays"),
        code('''for budget in (2, 4, 8, 16, 32):
    for restudy in ("direct", "disjoint"):
        gaps, gains = [], []
        for seed in seeds:
            source = sources[seed]
            row = next(r for r in source["restudy"] if r["k"] == budget)
            gap = row[f"acquired_{restudy}"] - row[f"novice_{restudy}"]
            baseline_gap = source["post_B"]["acquired_A"]["greedy"] - source["post_B"]["novice_B"]["greedy"]
            gaps.append(gap)
            gains.append(gap - baseline_gap)
        print(budget, restudy, "original final", describe(gaps), "original gain", describe(gains),
              "positive gains", sum(x > 0 for x in gains))
print("These are the complete original-run summaries; later cells independently recompute replay outcomes.")
'''),
        md("### 5. All five audited budgets under each behavioral scorer"),
        code('''for metric in ("legacy", "strict_first_line", "strict_full_completion"):
    print(metric, "| budget | restudy | final mean ± SD | gain mean ± SD | positive final/gain seeds")
    for budget in (2, 4, 8, 16, 32):
        for restudy in ("direct", "disjoint"):
            row = next(r for r in rows if (r["metric"], r["k"], r["restudy"], r["order"]) ==
                       (metric, budget, restudy, "historical"))
            values = row["per_seed"]
            print(budget, restudy, describe([p["final_gap"] for p in values]),
                  describe([p["gain_gap"] for p in values]),
                  sum(p["final_gap"] > 0 for p in values), sum(p["gain_gap"] > 0 for p in values), sep=" | ")
'''),
        md("### 6. Baseline scoring sensitivity and paired utility costs"),
        code('''for metric in ("legacy", "strict_first_line", "strict_full_completion", "primary_gold_mean_token_logprob"):
    view = next(iter(cells[seeds[0]]["baseline", 0, "none", 1.0]["evaluation"]))
    baseline_gaps = [score(cells[s]["baseline", 0, "none", 1.0], view, "A", metric) -
                     score(cells[s]["baseline", 0, "none", 1.0], view, "B", metric) for s in seeds]
    print(metric, "baseline A−B", describe(baseline_gaps))
baseline = [cells[s]["baseline", 0, "none", 1.0]["interference_task_accuracy"] for s in seeds]
print("Held-out GSM8K before restudy:", describe(baseline))
for arm in "ABC":
    after = [cells[s]["historical", 8, arm, 1.0]["interference_task_accuracy"] for s in seeds]
    changes = [end-start for start,end in zip(baseline, after)]
    print(arm, "after k8", describe(after), "paired utility change", describe(changes))
    print("per-seed utility changes", list(zip(seeds, changes)))
'''),
        md("### 7. Fixed-prefix learning-rate sensitivity and replay drift"),
        code('''for row in rows:
    if row["order"] != "historical" and row["k"] == 8 and row["metric"] == "strict_first_line":
        print(row["order"], "LR multiplier", row["lr_scale"], "final",
              describe([p["final_gap"] for p in row["per_seed"]]), "gain",
              describe([p["gain_gap"] for p in row["per_seed"]]))
drift = [abs(value) for data in audits.values() for cell in data["cells"]
         for value in cell["legacy_replay_drift"].values()]
print("Maximum absolute original-verifier replay drift:", max(drift) if drift else "unavailable")
print("Replay contrasts differing by >.01:", sum(value > .01 for value in drift))
'''),
        md("""### 8. Separate exact-score transitions from previously credited answers
These counts pool matched item occurrences across five seeds. They do not
estimate human semantic correctness: the original verifier can accept an
incorrect response containing the answer, while exact scoring can reject a
correct sentence. They quantify disagreement about what was already accessible."""),
        code('''for arm in ("A", "C"):
    total = already_credited = 0
    for seed in seeds:
        baseline = cells[seed]["baseline", 0, "none", 1.0]["evaluation"]["canonical"]["A"]["items"]
        after = cells[seed]["historical", 8, arm, 1.0]["evaluation"]["canonical"]["A"]["items"]
        for start, end in zip(baseline, after):
            assert start["prompt_sha256"] == end["prompt_sha256"]
            if not start["strict_first_line"] and end["strict_first_line"]:
                total += 1
                already_credited += bool(start["legacy"])
    print("Restudy", arm, "A-target exact-first transitions:", total,
          "already credited at baseline by original verifier:", already_credited)
'''),
        md("""## Takeaways
The fixed GSM8K recipe mostly tests partial forgetting: original-verifier
A/C recall drops average 0.160000 / 0.197333, and only seed62 meets all of the
development criteria. Every seed remains in the analysis. At eight steps,
direct/disjoint final gaps are 0.785333 / 0.861333, but gain gaps are only
0.100000 / 0.176000 because the baseline A−B gap is already 0.685333.
At32steps the original direct gain is negative in all five seeds.

Strict scoring changes the baseline more than the final result. Exact-first
baseline A−B is0.324000 and whole-completion baseline A−B is0.069333.
Among422 direct-restudy exact-first A-target recovery events,257 were already
credited by the original verifier before restudy; the disjoint counts are
260 of416. Neither verifier is an independent semantic oracle.

Every seed loses held-out GSM8K utility at eight steps: paired changes are
−0.157812 ±0.041118 for direct A restudy and −0.150000 ±0.050146 for disjoint
restudy. The original-verifier audit reproduces every original cell exactly.
This is a boundary on task generality and useful recovery, not confirmation
of severe forgetting or recovery without a trade-off. These checks do not
establish unchanged representations or replace blinded human annotation."""),
    ])
    notebook.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    NotebookClient(notebook, timeout=300, resources={"metadata": {"path": str(ROOT)}}).execute()
    nbf.validate(notebook)
    nbf.write(notebook, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()
