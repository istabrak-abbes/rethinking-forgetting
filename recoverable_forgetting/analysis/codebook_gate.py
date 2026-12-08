"""Validity and go/no-go gate for the codebook-memory experiment."""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path


def cost_to_target(result: dict, tau: float):
    """Minimum unique-example budget reaching tau; None means right-censored."""
    post_b = result["post_B"]["target_code"]["greedy"]
    if post_b >= tau:
        return 0.0
    for row in sorted(result.get("restudy", []), key=lambda item: item["k"]):
        if row["target_code"]["greedy"] >= tau:
            return float(row["k"])
    return None


def check_canary(path: str, min_acquisition: float) -> bool:
    result = json.loads(Path(path).read_text())
    acquired = result["post_A"]["own_code"]["greedy"]
    semantic = result["post_A"]["semantic"]["closed_accuracy"]
    hidden = result["split"]["hidden"]
    print(f"codebook acquisition canary: hidden={hidden} own-code={acquired:.3f} "
          f"semantic={semantic:.3f} threshold={min_acquisition:.3f}")
    passed = acquired >= min_acquisition
    print("CANARY PASS" if passed else "CANARY FAIL")
    return passed


def evaluate_directory(results_dir: str, min_acquisition: float = 0.85,
                       min_code_drop: float = 0.20,
                       max_semantic_drop: float = 0.05,
                       max_b_spread: float = 0.05,
                       min_savings: float = 2.0) -> bool:
    runs = [json.loads(Path(path).read_text()) for path in
            glob.glob(str(Path(results_dir) / "codebook_memory" / "*.json"))]
    by_seed = {}
    for run in runs:
        if run.get("status") == "acquisition_only" or "post_B" not in run:
            continue
        by_seed.setdefault(run["config"]["seed"], {})[run["branch"]] = run

    savings = []
    valid = 0
    for seed, branches in sorted(by_seed.items()):
        if not all(branch in branches for branch in ("acquired", "novice", "exposure")):
            print(f"seed {seed}: incomplete branches {sorted(branches)}")
            continue
        own = {branch: branches[branch]["post_A"]["own_code"]["greedy"]
               for branch in branches}
        acquisition_ok = all(value >= min_acquisition for value in own.values())
        acquired = branches["acquired"]
        b_accs = {branch: run["b_task_acc"] for branch, run in branches.items()}
        b_spread = max(b_accs.values()) - min(b_accs.values())
        code_drop = (acquired["post_A"]["target_code"]["greedy"]
                     - acquired["post_B"]["target_code"]["greedy"])
        semantic_drop = (acquired["post_A"]["semantic"]["closed_accuracy"]
                         - acquired["post_B"]["semantic"]["closed_accuracy"])
        tau = min(0.80, 0.80 * acquired["post_A"]["target_code"]["greedy"])
        c_acq = cost_to_target(acquired, tau)
        c_nov = cost_to_target(branches["novice"], tau)
        max_budget = max(row["k"] for row in branches["novice"].get("restudy", []))
        ratio = None
        censored = c_nov is None
        if c_acq is not None and c_acq > 0:
            ratio = (max_budget if censored else c_nov) / c_acq
        seed_ok = (acquisition_ok and b_spread <= max_b_spread
                   and code_drop >= min_code_drop
                   and semantic_drop <= max_semantic_drop
                   and ratio is not None)
        valid += int(seed_ok)
        if seed_ok:
            savings.append(ratio)
        novice_cost = str(c_nov) if c_nov is not None else str(max_budget) + "+"
        print(f"seed {seed}: own={own} B={b_accs} spread={b_spread:.3f} "
              f"code_drop={code_drop:.3f} semantic_drop={semantic_drop:+.3f} "
              f"tau={tau:.3f} costs(acq/nov)={c_acq}/{novice_cost} "
              f"savings={ratio} {'censored' if censored else ''}")

    geo = math.exp(sum(math.log(x) for x in savings) / len(savings)) if savings else 0.0
    passed = valid >= 3 and len(savings) >= 3 and geo >= min_savings
    print(f"GATE: valid_seeds={valid} geo_mean_savings={geo:.2f}x -> "
          f"{'GO' if passed else 'NOT MET'}")
    return passed


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", nargs="?",
                        default="results/recoverable_forgetting")
    parser.add_argument("--canary")
    parser.add_argument("--min-acquisition", type=float, default=0.85)
    parser.add_argument("--min-code-drop", type=float, default=0.20)
    parser.add_argument("--max-semantic-drop", type=float, default=0.05)
    parser.add_argument("--max-b-spread", type=float, default=0.05)
    parser.add_argument("--min-savings", type=float, default=2.0)
    args = parser.parse_args(argv)
    if args.canary:
        passed = check_canary(args.canary, args.min_acquisition)
    else:
        passed = evaluate_directory(args.results_dir, args.min_acquisition,
                                    args.min_code_drop, args.max_semantic_drop,
                                    args.max_b_spread, args.min_savings)
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
