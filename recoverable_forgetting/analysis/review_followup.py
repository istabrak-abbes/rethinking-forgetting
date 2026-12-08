"""Summarize completed review audits; missing jobs are never scored as zero."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def expected_keys(spec):
    keys = {("baseline", 0, "none", 1.0)}
    if spec.get("paired_checkpoints_identical"):
        keys.add(("acquisition", 0, "none", 1.0))
        arms = "AB"
    else:
        arms = "ABC"
        keys.update(("fixed_prefix", k, "C", 1.0) for k in (8, 16, 32))
        keys.update(("fixed_prefix", 8, "C", scale) for scale in (.5, 2.0))
    keys.update(("historical", k, arm, 1.0) for k in spec["budgets"] for arm in arms)
    return keys


def validate_complete(data):
    """A completion flag alone is not proof of complete, valid paired evidence."""
    keys = [tuple(row["key"]) for row in data["cells"]]
    if len(keys) != len(set(keys)) or set(keys) != expected_keys(data["spec"]):
        raise ValueError("duplicate or missing cells in a completed audit")
    frozen_views = data["spec"].get("frozen_views", {})
    views = {"development", *frozen_views} if frozen_views else {"canonical"}
    identities = {}
    required_metrics = {"legacy", "strict_first_line", "strict_full_completion",
                        "primary_gold_mean_token_logprob"}
    for cell in data["cells"]:
        utility = cell["interference_task_accuracy"]
        if not np.isfinite(utility) or not 0 <= utility <= 1:
            raise ValueError("invalid interference utility")
        if set(cell["evaluation"]) != views:
            raise ValueError("missing or unexpected evaluation view")
        for view, targets in cell["evaluation"].items():
            expected_targets = set("AB" if cell["key"][2] in ("none", "C") else cell["key"][2])
            if set(targets) != expected_targets:
                raise ValueError("missing paired target")
            for target, evaluation in targets.items():
                items = evaluation["items"]
                if len(items) != evaluation["n"] or not items:
                    raise ValueError("missing item outcomes")
                if set(evaluation["means"]) != required_metrics:
                    raise ValueError("missing scoring metric")
                if [item["item_index"] for item in items] != list(range(len(items))):
                    raise ValueError("duplicate, missing, or reordered item index")
                identity = [(item["prompt_sha256"], tuple(item["gold_variants"])) for item in items]
                for item in items:
                    if hashlib.sha256(item["prompt"].encode()).hexdigest() != item["prompt_sha256"]:
                        raise ValueError("prompt hash mismatch")
                if identities.setdefault((view, target), identity) != identity:
                    raise ValueError("evaluated items changed between restoration cells")
                for metric, mean in evaluation["means"].items():
                    values = np.asarray([item[metric] for item in items])
                    if not np.isfinite(values).all() or not np.isclose(values.mean(), mean):
                        raise ValueError("aggregate disagrees with item outcomes")
                    if metric != "primary_gold_mean_token_logprob" and not np.isin(values, [0, 1]).all():
                        raise ValueError("non-binary correctness score")


def summarize(manifest_path):
    manifest = json.loads(manifest_path.read_text())
    outputs = [str(Path(entry["output"]).resolve()) for entry in manifest]
    if len(outputs) != len(set(outputs)):
        raise ValueError("duplicate output in manifest")
    groups, stages, expected, completed = (defaultdict(list), defaultdict(list),
                                          defaultdict(int), defaultdict(int))
    pending, drift, disagreements = [], [], []
    seen_seeds = set()
    metrics = ["legacy", "strict_first_line", "strict_full_completion",
               "primary_gold_mean_token_logprob"]
    for entry in manifest:
        path = Path(entry["output"])
        family = path.parent.name
        expected[family] += 1
        data = json.loads(path.read_text()) if path.exists() else {}
        if data.get("status") != "complete":
            pending.append(str(path))
            continue
        validate_complete(data)
        completed[family] += 1
        seed = data["spec"]["config"]["seed"]
        if (family, seed) in seen_seeds:
            raise ValueError("duplicate seed within an audit family")
        seen_seeds.add((family, seed))
        cells = {tuple(c["key"]): c for c in data["cells"]}
        baseline = cells[("baseline", 0, "none", 1.0)]
        stages[(family, "shared", "baseline", "shared", "interference_task_accuracy")].append(
            {"seed": seed, "score": baseline["interference_task_accuracy"]})
        for view, targets in baseline["evaluation"].items():
            for metric in metrics:
                stages[(family, view, "baseline", "A_minus_B", metric)].append(
                    {"seed": seed, "score": targets["A"]["means"][metric] -
                     targets["B"]["means"][metric]})
        for key, cell in cells.items():
            for target, delta in cell["legacy_replay_drift"].items():
                if abs(delta) > 0.01:
                    drift.append({"family": family, "seed": seed, "key": key,
                                  "target": target, "difference": delta})
            for view, targets in cell["evaluation"].items():
                for target, evaluation in targets.items():
                    if key[0] in ("acquisition", "baseline"):
                        for metric in metrics:
                            stages[(family, view, key[0], target, metric)].append(
                                {"seed": seed, "score": evaluation["means"][metric]})
                    different = [r for r in evaluation["items"]
                                 if r["legacy"] != r["strict_first_line"]]
                    if different:
                        disagreements.append({"family": family, "seed": seed, "key": key,
                            "view": view, "target": target, "n": evaluation["n"],
                            "n_disagree": len(different), "examples": different[:3]})
            mode, k, arm, scale = key
            if arm not in ("A", "C"):
                continue
            bcell = cells[(mode, k, "B", scale)] if arm == "A" else cell
            for view in cell["evaluation"]:
                a = cell["evaluation"][view]["A"]["means"]
                b = bcell["evaluation"][view]["B"]["means"]
                a0 = baseline["evaluation"][view]["A"]["means"]
                b0 = baseline["evaluation"][view]["B"]["means"]
                for metric in metrics:
                    group = (family, view, mode, k, "direct" if arm == "A" else "disjoint", scale, metric)
                    groups[group].append({"seed": seed, "final_gap": a[metric] - b[metric],
                        "gain_gap": (a[metric] - a0[metric]) - (b[metric] - b0[metric]),
                        "utility_A": cell["interference_task_accuracy"],
                        "utility_B": bcell["interference_task_accuracy"],
                        "utility_change_A": cell["interference_task_accuracy"] - baseline["interference_task_accuracy"],
                        "utility_change_B": bcell["interference_task_accuracy"] - baseline["interference_task_accuracy"]})
    summaries = []
    for key, values in sorted(groups.items()):
        row = dict(zip(("family", "view", "order", "k", "restudy", "lr_scale", "metric"), key))
        row.update(n_seeds=len(values), expected_seeds=expected[key[0]], per_seed=values,
                   complete_family=completed[key[0]] == expected[key[0]])
        # Paired seed bootstrap: the checkpoint is the resampling unit. Use the
        # same draws for each metric; do not treat items as independent runs.
        rng = np.random.default_rng(20260907)
        indices = rng.integers(len(values), size=(10000, len(values)))
        for field in ("final_gap", "gain_gap", "utility_A", "utility_B",
                      "utility_change_A", "utility_change_B"):
            x = np.array([v[field] for v in values])
            ci = np.quantile(x[indices].mean(axis=1), [.025, .975]).tolist() if len(x) > 1 else None
            row[field] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else None,
                          "ci95": ci}
        summaries.append(row)
    stage_summary = []
    for key, values in sorted(stages.items()):
        x = np.array([value["score"] for value in values])
        row = dict(zip(("family", "view", "stage", "target", "metric"), key))
        row.update(n_seeds=len(values), expected_seeds=expected[key[0]],
                   complete_family=completed[key[0]] == expected[key[0]], per_seed=values,
                   mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else None)
        stage_summary.append(row)
    return {"manifest": str(manifest_path), "expected": dict(expected),
            "completed": dict(completed), "pending": pending,
            "bootstrap": {"unit": "paired seeds", "replicates": 10000, "seed": 20260907},
            "sd_definition": "sample SD across paired seed outcomes; ddof=1; unavailable for one seed",
            "interpretation": "Incomplete families are interim; all budget/view contrasts are descriptive, not multiplicity-adjusted. Likelihood is primary-answer mean token logprob, not probability of any valid answer.",
            "replay_drift_over_0p01": drift, "scoring_disagreements": disagreements,
            "stage_summary": stage_summary, "summary": summaries}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path(
        "results/recoverable_forgetting/review_20260907/manifest.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(summarize(args.manifest), indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n")
    else:
        print(result)
