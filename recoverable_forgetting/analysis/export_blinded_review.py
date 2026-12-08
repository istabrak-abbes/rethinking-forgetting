"""Export raw answers with acquisition condition and automatic scores hidden.

Produces an unannotated review worksheet, NOT a completed human correctness
audit. Uniform and disagreement-enriched samples must be analyzed separately.
"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from .review_followup import validate_complete


def collect(manifests):
    rows, seen = [], set()
    for manifest in manifests:
        for entry in json.loads(manifest.read_text()):
            path = Path(entry["output"]).resolve()
            if path in seen:
                raise ValueError("duplicate audit output")
            seen.add(path)
            data = json.loads(path.read_text())
            if data.get("status") != "complete":
                raise ValueError(f"incomplete audit: {path}")
            validate_complete(data)
            for cell in data["cells"]:
                mode, k, arm, scale = cell["key"]
                if not (mode in ("baseline", "acquisition") or
                        (mode == "historical" and k == 8)):
                    continue
                for view, targets in cell["evaluation"].items():
                    for target, evaluation in targets.items():
                        for item in evaluation["items"]:
                            identity = json.dumps([str(path), cell["key"], view, target,
                                                   item["item_index"]])
                            rows.append({"review_id": hashlib.sha256(identity.encode()).hexdigest()[:20],
                                "source": str(path), "key": cell["key"], "view": view,
                                "target": target, **item})
    return rows


def export(manifests, directory, n=200, seed=20260908):
    if directory.exists():
        raise FileExistsError("do not overwrite a possibly annotated review")
    rows = collect(manifests)
    rng = random.Random(seed)
    uniform = rng.sample(rows, min(n, len(rows)))
    disagree = [r for r in rows if r["legacy"] != r["strict_first_line"]]
    enriched = rng.sample(disagree, min(n, len(disagree)))
    directory.mkdir(parents=True)
    for name, selected in (("uniform", uniform), ("disagreements", enriched)):
        rng.shuffle(selected)
        with (directory / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["review_id", "prompt", "gold_variants",
                "raw_completion", "judgment", "reason"])
            writer.writeheader()
            for row in selected:
                writer.writerow({key: json.dumps(row[key], ensure_ascii=False) if key == "gold_variants"
                                 else row[key] for key in ("review_id", "prompt", "gold_variants", "raw_completion")})
        (directory / f"{name}_unblinding_key.json").write_text(json.dumps(selected, indent=2) + "\n")
    (directory / "README.md").write_text(
        "# Unannotated response review\n\n"
        "No human judgments have been collected. Give reviewers only the CSV files; "
        "keep the unblinding keys separate. Judge the complete response against the question "
        "and acceptable answers, including contradictions or incorrect additions. "
        "Use correct / incorrect / uncertain and give a short reason.\n\n"
        "The uniform worksheet is a random sample of response occurrences from acquisition, "
        "post-interference, and k=8 cells. The second worksheet is enriched for scorer "
        "disagreement and cannot estimate overall error prevalence. A response may appear "
        "in both; use review_id to reconcile judgments. This is not a balanced sample of "
        "families or independent items.\n\n"
        f"Population: {len(rows)} response occurrences; disagreement population: {len(disagree)}. "
        f"Sampling seed: {seed}. Requested per-worksheet sample: {n}.\n")
    return {"population": len(rows), "uniform": len(uniform), "disagreements": len(enriched)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n", type=int, default=200)
    args = parser.parse_args()
    print(export(args.manifest, args.output_dir, args.n))
