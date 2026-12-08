"""Gate and summarize access-versus-erasure phase-diagram results."""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def cost_to_quality(row: Dict, tau: float) -> Tuple[float | None, bool]:
    """Return unique-example recovery cost and whether it is right-censored."""
    if row["target_code"]["greedy"] >= tau:
        return 0.0, False
    restudy = sorted(row.get("restudy", []), key=lambda item: item["k"])
    for item in restudy:
        if item["target_code"]["greedy"] >= tau:
            return float(item["k"]), False
    return None, bool(restudy)


def _key(result: Dict) -> Tuple:
    cfg = result["config"]
    return (
        cfg["model_name"],
        cfg.get("model_revision") or "main",
        result["operator"],
        float(cfg["lr"]),
        int(cfg["seed"]),
    )


def _rows_by_target(result: Dict) -> Dict[float, Dict]:
    return {
        float(row["target_b_acc"]): row
        for row in result.get("recovery", [])
        if row.get("target_b_acc") is not None
    }


def evaluate(
    results: Iterable[Dict],
    *,
    max_b_spread: float = 0.05,
    access_fraction: float = 0.80,
    min_savings: float = 4.0,
    min_latent_cells: int = 2,
) -> Dict:
    grouped: Dict[Tuple, Dict[str, Dict]] = {}
    for result in results:
        if result.get("status") != "complete":
            continue
        grouped.setdefault(_key(result), {})[result["branch"]] = result

    cells: List[Dict] = []
    for key, branches in sorted(grouped.items()):
        if not {"acquired", "novice"} <= branches.keys():
            continue
        acquired = branches["acquired"]
        novice = branches["novice"]
        exposure = branches.get("exposure")
        post_a = acquired["phase_A"]["target_code"]["greedy"]
        tau = min(0.80, 0.80 * post_a)
        maps = {name: _rows_by_target(run) for name, run in branches.items()}
        targets = sorted(set(maps["acquired"]) & set(maps["novice"]))
        if exposure is not None:
            targets = [target for target in targets if target in maps["exposure"]]
        for target in targets:
            matched = {name: rows[target] for name, rows in maps.items()}
            b_values = [row["b_task_acc"] for row in matched.values()]
            b_spread = max(b_values) - min(b_values)
            ca, ca_censored = cost_to_quality(matched["acquired"], tau)
            cn, cn_censored = cost_to_quality(matched["novice"], tau)
            ce, ce_censored = (
                cost_to_quality(matched["exposure"], tau)
                if "exposure" in matched
                else (None, False)
            )
            budgets = [
                item["k"]
                for row in matched.values()
                for item in row.get("restudy", [])
            ]
            cap = float(max(budgets)) if budgets else 0.0
            novice_for_ratio = cap if cn is None and cn_censored else cn
            exposure_for_ratio = cap if ce is None and ce_censored else ce
            savings = (
                novice_for_ratio / ca
                if ca is not None and ca > 0 and novice_for_ratio is not None
                else None
            )
            exposure_savings = (
                exposure_for_ratio / ca
                if ca is not None and ca > 0 and exposure_for_ratio is not None
                else None
            )
            access_ratio = (
                matched["acquired"]["target_code"]["greedy"] / post_a
                if post_a > 0
                else float("nan")
            )
            latent = (
                b_spread <= max_b_spread
                and access_ratio <= access_fraction
                and savings is not None
                and savings >= min_savings
                and (
                    exposure_savings is None
                    or exposure_savings >= min_savings
                )
            )
            cells.append(
                {
                    "model": key[0],
                    "revision": key[1],
                    "operator": key[2],
                    "lr": key[3],
                    "seed": key[4],
                    "target_b_acc": target,
                    "actual_b_spread": b_spread,
                    "post_a": post_a,
                    "tau": tau,
                    "access": matched["acquired"]["target_code"]["greedy"],
                    "access_ratio": access_ratio,
                    "cost_acquired": ca,
                    "cost_novice": cn,
                    "cost_exposure": ce,
                    "novice_censored": cn is None and cn_censored,
                    "exposure_censored": ce is None and ce_censored,
                    "savings": savings,
                    "exposure_savings": exposure_savings,
                    "latent": latent,
                }
            )

    latent = [cell for cell in cells if cell["latent"]]
    savings = [cell["savings"] for cell in latent if cell["savings"]]
    geo = (
        math.exp(sum(math.log(value) for value in savings) / len(savings))
        if savings
        else 0.0
    )
    distinct_revisions = {cell["revision"] for cell in latent}
    distinct_operators = {cell["operator"] for cell in latent}
    passed = (
        len(latent) >= min_latent_cells
        and geo >= min_savings
        and (len(distinct_revisions) >= 2 or len(distinct_operators) >= 2)
    )
    return {
        "passed": passed,
        "n_complete_groups": len(grouped),
        "n_matched_cells": len(cells),
        "n_latent_cells": len(latent),
        "geo_mean_savings": geo,
        "latent_revisions": sorted(distinct_revisions),
        "latent_operators": sorted(distinct_operators),
        "cells": cells,
    }


def load_results(results_dir: str) -> List[Dict]:
    paths = glob.glob(
        str(Path(results_dir) / "phase_diagram" / "**" / "*.json"),
        recursive=True,
    )
    return [json.loads(Path(path).read_text()) for path in paths]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "results_dir",
        nargs="?",
        default="results/recoverable_forgetting/phase_olmo",
    )
    parser.add_argument("--max-b-spread", type=float, default=0.05)
    parser.add_argument("--access-fraction", type=float, default=0.80)
    parser.add_argument("--min-savings", type=float, default=4.0)
    parser.add_argument("--min-latent-cells", type=int, default=2)
    parser.add_argument("--json-out")
    args = parser.parse_args(argv)
    summary = evaluate(
        load_results(args.results_dir),
        max_b_spread=args.max_b_spread,
        access_fraction=args.access_fraction,
        min_savings=args.min_savings,
        min_latent_cells=args.min_latent_cells,
    )
    for cell in summary["cells"]:
        print(
            f"{cell['revision']:>28} {cell['operator']:<24} "
            f"lr={cell['lr']:.1e} B={cell['target_b_acc']:.2f} "
            f"spread={cell['actual_b_spread']:.3f} "
            f"access={cell['access_ratio']:.2f} "
            f"cost={cell['cost_acquired']}/{cell['cost_novice']} "
            f"savings={cell['savings']} latent={cell['latent']}"
        )
    print(
        f"GATE: matched={summary['n_matched_cells']} "
        f"latent={summary['n_latent_cells']} "
        f"geo_savings={summary['geo_mean_savings']:.2f}x -> "
        f"{'GO' if summary['passed'] else 'NOT MET'}"
    )
    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2))
    raise SystemExit(0 if summary["passed"] else 1)


if __name__ == "__main__":
    main()

