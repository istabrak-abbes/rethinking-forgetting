"""Command-line entry points.

    python -m recoverable_forgetting.cli run  --config configs/mvp.yaml \
        --set method=grpo seed=1
    python -m recoverable_forgetting.cli mechanism --seed 0 \
        --out results/mechanism/seed0.json

The ``run`` command evaluates one experiment-grid cell; SLURM fans the grid out
across jobs.  ``mechanism`` runs the controlled NTK validation (CPU, seconds).
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
from pathlib import Path

from .config import ExperimentConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)


def _coerce(v: str):
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return v


def _apply_overrides(cfg_dict: dict, overrides) -> dict:
    for kv in overrides or []:
        if "=" not in kv:
            raise SystemExit(f"--set expects key=value, got {kv!r}")
        key, val = kv.split("=", 1)
        cfg_dict[key] = _coerce(val)
    return cfg_dict


def cmd_run(args):
    cfg_dict = {}
    if args.config:
        import yaml

        cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    _apply_overrides(cfg_dict, args.set)
    cfg = ExperimentConfig.from_dict(cfg_dict)

    from .pipeline import run_experiment

    run_experiment(cfg, force=args.force)


def cmd_predict(args):
    cfg_dict = {}
    if args.config:
        import yaml

        cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    _apply_overrides(cfg_dict, args.set)
    cfg = ExperimentConfig.from_dict(cfg_dict)

    from .predict import run_prediction_experiment

    res = run_prediction_experiment(cfg, force=args.force)
    c = res["correlations"]
    print(f"\nPredicting forgetting | {cfg.method} on {cfg.task} -> {cfg.probes}")
    print(f"  spearman(F_hat, measured) = {c['spearman']:.3f}")
    print(f"  pearson  = {c['pearson']:.3f}   (n={c['n']}, {res['n_train_points']} train pts)")


def cmd_continual(args):
    cfg_dict = {}
    if args.config:
        import yaml
        cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    _apply_overrides(cfg_dict, args.set)
    cfg = ExperimentConfig.from_dict(cfg_dict)
    from .continual import run_continual

    seq = args.sequence.split(",") if args.sequence else cfg.probes  # reuse field if unset
    res = run_continual(cfg, seq, force=args.force)
    print(f"\nContinual ({cfg.method}) over {seq}")
    print(f"  average accuracy   = {res['average_accuracy']:.3f}")
    print(f"  average forgetting = {res['average_forgetting']:.3f}")
    print(f"  backward transfer  = {res['bwt']:.3f}")
    print("  per-task final:", {n: round(v, 3) for n, v in zip(seq, res['per_task_final'])})


def cmd_recondition(args):
    cfg_dict = {}
    if args.config:
        import yaml
        cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    _apply_overrides(cfg_dict, args.set)
    cfg = ExperimentConfig.from_dict(cfg_dict)
    from .continual import run_recondition

    seq = args.sequence.split(",") if args.sequence else cfg.probes
    res = run_recondition(cfg, seq, force=args.force)
    print(f"\nConditioned eviction ({cfg.method}, seed {cfg.seed}):")
    for t, d in res["conditioned_recovery"].items():
        print(f"  {t}: {d}")


def cmd_temporal(args):
    cfg_dict = {}
    if args.config:
        import yaml
        cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    _apply_overrides(cfg_dict, args.set)
    cfg = ExperimentConfig.from_dict(cfg_dict)
    from .temporal import run_temporal

    res = run_temporal(cfg, force=args.force)
    print(f"\nTemporal-sampling operator ({cfg.method} on {cfg.task}, seed {cfg.seed}):")
    print(f"  sampling-evicted (final)     = {res['evicted_sampling_final']:.3f}")
    print(f"  temporal recovers of evicted = {res['temporal_recovers_of_evicted']:.3f}")
    print(f"  evicted after temporal       = {res['evicted_after_temporal']:.3f}")
    print(f"  per-checkpoint: {res['recovered_per_ckpt']}")
    med = res.get("temporal_cost_samples_median")
    if med is not None:
        print(f"  retrieval cost (samples)     = median {med:.0f} / "
              f"mean {res['temporal_cost_samples_mean']:.0f} "
              f"(budget {res['budget_samples_per_ckpt']}/ckpt)")


def cmd_pareto(args):
    cfg_dict = {}
    if args.config:
        import yaml
        cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    _apply_overrides(cfg_dict, args.set)
    cfg = ExperimentConfig.from_dict(cfg_dict)
    from .pareto import run_pareto

    res = run_pareto(cfg, force=args.force)
    print(f"\nPlasticity-retention curve ({cfg.method} on {cfg.task}, seed {cfg.seed}):")
    for r in res["curve"]:
        print(f"  {str(r['ckpt']):>6}: task={r['new_task_acc']:.3f} "
              f"probe_greedy={r['probe_greedy']:.3f} reach16={r['probe_reach16']:.3f} "
              f"KL(ft||base)={r['kl_to_base']:.4f}")


def cmd_recode(args):
    cfg_dict = {}
    if args.config:
        import yaml
        cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    _apply_overrides(cfg_dict, args.set)
    cfg = ExperimentConfig.from_dict(cfg_dict)
    from .interface_exp import run_recode

    res = run_recode(cfg, force=args.force)
    print(f"\nInterface recoding ({cfg.task}, seed {cfg.seed}):")
    print(f"  post-A greedy   = {res['post_A']['greedy']:.3f}")
    print(f"  post-B open     = {res['post_B']['open']['greedy']:.3f} "
          f"(reach16 {res['post_B']['open'].get('reach', float('nan')):.3f})")
    print(f"  post-B cued     = {res['post_B']['cued']['greedy']:.3f}")
    print(f"  apparent forget = {res['apparent_forgetting']:.3f}")


def cmd_alias(args):
    cfg_dict = {}
    if args.config:
        import yaml
        cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    _apply_overrides(cfg_dict, args.set)
    cfg = ExperimentConfig.from_dict(cfg_dict)
    from .interface_exp import run_alias

    res = run_alias(cfg, force=args.force)
    rs = res.get("recovery_suite") or {}
    print(f"\nAlias-multiplicity cell ({cfg.task}, seed {cfg.seed}):")
    print(f"  init coherence C_g = {res['grad_coherence_init']['coherence']}")
    print(f"  new_task_acc = {res.get('new_task_acc')}")
    print(f"  probe evicted = {rs.get('evicted_fraction')}  "
          f"floor = {(rs.get('prompt_ops') or {}).get('evicted_fraction_all_ops')}")


def cmd_counterfactual(args):
    cfg_dict = {}
    if args.config:
        import yaml
        cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    _apply_overrides(cfg_dict, args.set)
    cfg = ExperimentConfig.from_dict(cfg_dict)
    from .counterfactual import run_counterfactual

    res = run_counterfactual(cfg, branch=args.branch, force=args.force)
    print(f"\nCounterfactual branch {args.branch} (seed {cfg.seed}):")
    print(f"  post-A hidden_iid greedy = {res['post_A']['hidden_iid']['greedy']:.3f}")
    print(f"  B task acc               = {res['b_task_acc']:.3f}")
    print(f"  post-B iid greedy/reach  = {res['post_B']['hidden_iid']['greedy']:.3f}"
          f"/{res['post_B']['hidden_iid']['reach']:.3f}")
    for row in res["restudy"]:
        print(f"  restudy k={row['k']:>4}: iid={row['hidden_iid']['greedy']:.3f} "
              f"comp={row['hidden_comp']['greedy']:.3f}")


def cmd_semantic_holdout(args):
    cfg_dict = {}
    if args.config:
        import yaml
        cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    _apply_overrides(cfg_dict, args.set)
    cfg = ExperimentConfig.from_dict(cfg_dict)
    from .semantic_holdout import run_semantic_holdout

    res = run_semantic_holdout(cfg, force=args.force)
    print(f"\nSemantic holdout (seed {cfg.seed}):")
    print("  train/eval prompt overlap = "
          f"{res['prompt_audit']['train_evaluation_exact_overlap']}")
    print("  post-A held-out A/B/C     = "
          f"{res['post_A']['A']['greedy']:.3f}/"
          f"{res['post_A']['B']['greedy']:.3f}/"
          f"{res['post_A']['C']['greedy']:.3f}")
    print("  post-B held-out A/B/C     = "
          f"{res['post_B']['A']['greedy']:.3f}/"
          f"{res['post_B']['B']['greedy']:.3f}/"
          f"{res['post_B']['C']['greedy']:.3f}")
    for row in res.get("restudy", []):
        print(f"  steps={row['steps']:>3}: after-C A/B="
              f"{row['acquired_after_C']:.3f}/{row['withheld_after_C']:.3f} "
              f"gain-gap={row['disjoint_gain_gap']:+.3f}")


def cmd_codebook_memory(args):
    cfg_dict = {}
    if args.config:
        import yaml
        cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    _apply_overrides(cfg_dict, args.set)
    cfg = ExperimentConfig.from_dict(cfg_dict)
    from .codebook_memory import run_codebook_memory

    res = run_codebook_memory(cfg, branch=args.branch, force=args.force)
    print(f"\nCodebook-memory branch {args.branch} (seed {cfg.seed}):")
    print(f"  post-A own/target code = {res['post_A']['own_code']['greedy']:.3f}/"
          f"{res['post_A']['target_code']['greedy']:.3f}")
    print(f"  post-A semantic        = "
          f"{res['post_A']['semantic']['closed_accuracy']:.3f}")
    if "post_B" in res:
        print(f"  B task acc             = {res['b_task_acc']:.3f}")
        print(f"  post-B target/reach    = "
              f"{res['post_B']['target_code']['greedy']:.3f}/"
              f"{res['post_B']['target_code'].get('reach', float('nan')):.3f}")
        print(f"  post-B cue/semantic    = "
              f"{res['post_B']['target_code_cued']['greedy']:.3f}/"
              f"{res['post_B']['semantic']['closed_accuracy']:.3f}")
        for row in res.get("restudy", []):
            print(f"  restudy k={row['k']:>4}: "
                  f"target={row['target_code']['greedy']:.3f}")


def cmd_facts_memory(args):
    cfg_dict = {}
    if args.config:
        import yaml
        cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    _apply_overrides(cfg_dict, args.set)
    cfg = ExperimentConfig.from_dict(cfg_dict)
    from .facts_memory import run_facts_memory

    res = run_facts_memory(cfg, branch=args.branch, force=args.force)
    print(f"\nFacts-memory branch {args.branch} (seed {cfg.seed}):")
    print(f"  post-A own/setA recall = {res['post_A']['own_code']['greedy']:.3f}/"
          f"{res['post_A']['target_code']['greedy']:.3f}")
    if "post_B" in res:
        print(f"  B task acc             = {res['b_task_acc']:.3f}")
        print(f"  post-B setA/reach      = "
              f"{res['post_B']['target_code']['greedy']:.3f}/"
              f"{res['post_B']['target_code'].get('reach', float('nan')):.3f}")
        for row in res.get("restudy", []):
            print(f"  restudy k={row['k']:>4}: "
                  f"setA={row['target_code']['greedy']:.3f}")


def cmd_realknow_memory(args):
    cfg_dict = {}
    if args.config:
        import yaml
        cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    _apply_overrides(cfg_dict, args.set)
    cfg = ExperimentConfig.from_dict(cfg_dict)
    from .realknow_memory import run_realknow_memory

    res = run_realknow_memory(cfg, branch=args.branch, force=args.force)
    print(f"\nReal-knowledge-memory branch {args.branch} (seed {cfg.seed}):")
    diag = res.get("split", {}).get("diag", {})
    if diag:
        print(f"  base-known frac        = {diag.get('base_known_frac', float('nan')):.3f} "
              f"({diag.get('base_known')}/{diag.get('pool_size')})")
    print(f"  baseline target recall = {res['post_A']['target_code']['greedy']:.3f}")
    if "post_B" in res:
        print(f"  B task acc             = {res['b_task_acc']:.3f}")
        print(f"  post-B target/reach    = "
              f"{res['post_B']['target_code']['greedy']:.3f}/"
              f"{res['post_B']['target_code'].get('reach', float('nan')):.3f}")
        print(f"  code_drop              = {res['code_drop']:.3f}")
        for row in res.get("restudy", []):
            print(f"  restudy k={row['k']:>4}: "
                  f"target={row['target_code']['greedy']:.3f}")


def cmd_realknow_interaction(args):
    cfg_dict = {}
    if args.config:
        import yaml
        cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    _apply_overrides(cfg_dict, args.set)
    cfg = ExperimentConfig.from_dict(cfg_dict)
    from .realknow_memory import run_realknow_interaction

    res = run_realknow_interaction(cfg, force=args.force)
    print(f"\nReal-knowledge acquisition x restudy interaction (seed {cfg.seed}):")
    print(f"  post-A A/B/C recall = "
          f"{res['post_A']['acquired_A']['greedy']:.3f}/"
          f"{res['post_A']['novice_B']['greedy']:.3f}/"
          f"{res['post_A']['acquired_C']['greedy']:.3f}")
    print(f"  B task acc          = {res['b_task_acc']:.3f}")
    for row in res["restudy"]:
        print(f"  k={row['k']:>4}: A(dir/dis)={row['acquired_direct']:.3f}/"
              f"{row['acquired_disjoint']:.3f} B(dir/dis)="
              f"{row['novice_direct']:.3f}/{row['novice_disjoint']:.3f} "
              f"interaction={row['interaction']:+.3f}")


def cmd_realknow_format_control(args):
    cfg_dict = {}
    if args.config:
        import yaml
        cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    _apply_overrides(cfg_dict, args.set)
    cfg = ExperimentConfig.from_dict(cfg_dict)
    from .format_control import run_realknow_format_control

    res = run_realknow_format_control(cfg, force=args.force)
    print(f"\nFormat-collapse controls (seed {cfg.seed}):")
    for name, r in res["prompt_ops"].items():
        extra = ""
        if "reach" in r["acquired_A"]:
            extra = (f"  reach@{r['acquired_A']['n_best']} "
                     f"A={r['acquired_A']['reach']:.3f} B={r['withheld_B']['reach']:.3f}")
        print(f"  op    {name:<20} A={r['acquired_A']['greedy']:.3f} "
              f"B={r['withheld_B']['greedy']:.3f}{extra}")
    for row in res["adapter_scaling"]:
        print(f"  scale {row['scale']:<20} A={row['acquired_A']:.3f} B={row['withheld_B']:.3f}")
    for row in res["restudy"]:
        print(f"  arm   {row['arm']:<20} k={row['k']:>3}: A={row['acquired_A']:.3f} "
              f"B={row['withheld_B']:.3f} gap={row['gap']:+.3f}")


def cmd_realknow_transfer(args):
    cfg_dict = {}
    if args.config:
        import yaml
        cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    _apply_overrides(cfg_dict, args.set)
    cfg = ExperimentConfig.from_dict(cfg_dict)
    from .realknow_memory import run_realknow_transfer

    res = run_realknow_transfer(cfg, force=args.force)
    print(f"\nAcquired-vs-withheld restorer transfer (seed {cfg.seed}):")
    for row in res["restudy"]:
        print(
            f"  k={row['k']:>4}: direct A/B={row['acquired_direct']:.3f}/"
            f"{row['withheld_direct']:.3f} C-restorer A/B="
            f"{row['acquired_after_acquired_restorer']:.3f}/"
            f"{row['withheld_after_acquired_restorer']:.3f} D-restorer A/B="
            f"{row['acquired_after_withheld_restorer']:.3f}/"
            f"{row['withheld_after_withheld_restorer']:.3f} "
            f"restorer-DiD={row['restorer_acquisition_effect']:+.3f}")


def cmd_realknow_syntax(args):
    cfg_dict = {}
    if args.config:
        import yaml
        cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    _apply_overrides(cfg_dict, args.set)
    cfg = ExperimentConfig.from_dict(cfg_dict)
    from .realknow_memory import run_realknow_syntax

    res = run_realknow_syntax(cfg, force=args.force)
    print(f"\nControlled syntax/gradient sweep (seed {cfg.seed}):")
    for name, row in res["syntax_alignment"].items():
        print(
            f"  {name:>18}: token-edit={row['mean_normalized_token_edit']:.3f} "
            f"cos(A/B/canon)={row['gradient_cosine_to_acquired_A']:+.4f}/"
            f"{row['gradient_cosine_to_withheld_B']:+.4f}/"
            f"{row['gradient_cosine_to_canonical_C']:+.4f}"
        )
    for row in res["restudy"]:
        print(
            f"  {row['format']:>18} k={row['k']:>4}: "
            f"A/B={row['acquired_target_A']:.3f}/{row['withheld_target_B']:.3f} "
            f"gap={row['acquired_gap']:+.3f}"
        )


def cmd_phase_diagram(args):
    cfg_dict = {}
    if args.config:
        import yaml

        cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    _apply_overrides(cfg_dict, args.set)
    cfg = ExperimentConfig.from_dict(cfg_dict)
    from .phase_diagram import run_phase_diagram

    res = run_phase_diagram(cfg, branch=args.branch, force=args.force)
    print(
        f"\nAccess/erasure phase diagram | {args.branch} | "
        f"{cfg.model_revision or 'main'} | {res['operator']}"
    )
    print(
        f"  phase A own-code={res['phase_A']['own_code']['greedy']:.3f} "
        f"steps={res['phase_A']['steps']}"
    )
    for row in res.get("recovery", []):
        print(
            f"  B target={row.get('target_b_acc')} actual={row['b_task_acc']:.3f} "
            f"step={row['b_step']} access={row['target_code']['greedy']:.3f}"
        )
        for curve in row["restudy"]:
            print(
                f"    restudy k={curve['k']:>4}: "
                f"{curve['target_code']['greedy']:.3f}"
            )


def cmd_b_learnability(args):
    cfg_dict = {}
    if args.config:
        import yaml

        cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    _apply_overrides(cfg_dict, args.set)
    cfg = ExperimentConfig.from_dict(cfg_dict)
    from .b_learnability import run_b_learnability

    result = run_b_learnability(cfg, force=args.force)
    print(
        f"\nPhase-B-only learnability | {cfg.model_revision or 'main'} | "
        f"{result['operator']}"
    )
    for row in result["observations"]:
        print(
            f"  step={row['step']:>4} "
            f"train_exact={row['train']['generation']['exact_accuracy']:.3f} "
            f"heldout_exact={row['heldout']['generation']['exact_accuracy']:.3f} "
            f"heldout_token="
            f"{row['heldout']['teacher_forced']['token_accuracy']:.3f}"
        )
    confirm = result["confirmation"]
    print(
        f"  confirm n={confirm['n']} "
        f"exact={confirm['generation']['exact_accuracy']:.3f} "
        f"passed={result['passed']}"
    )


def cmd_cardinality(args):
    cfg_dict = {}
    if args.config:
        import yaml
        cfg_dict = yaml.safe_load(Path(args.config).read_text()) or {}
    _apply_overrides(cfg_dict, args.set)
    cfg = ExperimentConfig.from_dict(cfg_dict)
    from .continual import run_cardinality

    seq = args.sequence.split(",") if args.sequence else cfg.probes
    res = run_cardinality(cfg, seq, force=args.force)
    print(f"\nCardinality control ({cfg.method}, seed {cfg.seed}):")
    for t, d in res["cardinality"].items():
        print(f"  {t}: " + " ".join(
            f"{k}={v['evicted_all_ops']:.2f}(n={d[k + '_n']})"
            for k, v in d.items() if isinstance(v, dict) and "evicted_all_ops" in v))


def cmd_mechanism(args):
    from .mechanism import run_mechanism

    overrides = dict(kv.split("=", 1) for kv in (args.set or []))
    kwargs = {k: _coerce(v) for k, v in overrides.items()}
    result = run_mechanism(seed=args.seed, **kwargs)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))

    s, g = result["sft"], result["grpo"]
    v = result["validation"]
    print(f"\nMechanism (params={result['params']}, base_acc={result['base_acc']:.2f})")
    print(f"  SFT : slope/step={s['slope_per_step']:+.4f}  final_forget={s['final_forgetting']:.3f}")
    print(f"  GRPO: slope/step={g['slope_per_step']:+.4f}  final_forget={g['final_forgetting']:.3f}")
    print(f"  master-eq one-step pearson  SFT={v['sft']['pearson']:.3f}  GRPO={v['grpo']['pearson']:.3f}")
    print(f"  H5 alignment spearman = {result['H5_alignment_spearman']:.3f}")
    print(f"  -> wrote {out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="recoverable_forgetting")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="one experiment-grid cell")
    pr.add_argument("--config", type=str, default=None)
    pr.add_argument("--set", nargs="*", help="override config: key=value ...")
    pr.add_argument("--force", action="store_true")
    pr.set_defaults(func=cmd_run)

    pp = sub.add_parser("predict", help="predict forgetting from the base-model NTK")
    pp.add_argument("--config", type=str, default=None)
    pp.add_argument("--set", nargs="*", help="override config: key=value ...")
    pp.add_argument("--force", action="store_true")
    pp.set_defaults(func=cmd_predict)

    pc = sub.add_parser("continual", help="sequential CL: R-matrix + average forgetting/BWT")
    pc.add_argument("--config", type=str, default=None)
    pc.add_argument("--sequence", type=str, default=None, help="comma-separated task keys")
    pc.add_argument("--set", nargs="*", help="override config: key=value ...")
    pc.add_argument("--force", action="store_true")
    pc.set_defaults(func=cmd_continual)

    pq = sub.add_parser("recondition", help="conditioned eviction: recovery on the correct-at-j subset")
    pq.add_argument("--config", type=str, default=None)
    pq.add_argument("--sequence", type=str, default=None, help="comma-separated task keys")
    pq.add_argument("--set", nargs="*", help="override config: key=value ...")
    pq.add_argument("--force", action="store_true")
    pq.set_defaults(func=cmd_recondition)

    pt = sub.add_parser("temporal", help="temporal-sampling operator over step checkpoints")
    pt.add_argument("--config", type=str, default=None)
    pt.add_argument("--set", nargs="*", help="override config: key=value ...")
    pt.add_argument("--force", action="store_true")
    pt.set_defaults(func=cmd_temporal)

    pp2 = sub.add_parser("pareto", help="plasticity-retention curve over step checkpoints")
    pp2.add_argument("--config", type=str, default=None)
    pp2.add_argument("--set", nargs="*", help="override config: key=value ...")
    pp2.add_argument("--force", action="store_true")
    pp2.set_defaults(func=cmd_pareto)

    prc = sub.add_parser("recode", help="answer-interface recoding: train A via an interface, interfere, re-measure")
    prc.add_argument("--config", type=str, default=None)
    prc.add_argument("--set", nargs="*", help="override config: key=value ...")
    prc.add_argument("--force", action="store_true")
    prc.set_defaults(func=cmd_recode)

    pal = sub.add_parser("alias", help="alias-multiplicity cell: init gradient coherence + standard pipeline")
    pal.add_argument("--config", type=str, default=None)
    pal.add_argument("--set", nargs="*", help="override config: key=value ...")
    pal.add_argument("--force", action="store_true")
    pal.set_defaults(func=cmd_alias)

    pcf = sub.add_parser("counterfactual", help="three-branch counterfactual memory pilot")
    pcf.add_argument("--config", type=str, default=None)
    pcf.add_argument("--branch", type=str, required=True,
                     choices=["acquired", "novice", "exposure"])
    pcf.add_argument("--set", nargs="*", help="override config: key=value ...")
    pcf.add_argument("--force", action="store_true")
    pcf.set_defaults(func=cmd_counterfactual)

    psh = sub.add_parser(
        "semantic-holdout",
        help="randomized A/B/C restoration with disjoint acquisition, restudy, "
             "and never-trained evaluation phrasings",
    )
    psh.add_argument("--config", type=str, default=None)
    psh.add_argument("--set", nargs="*", help="override config: key=value ...")
    psh.add_argument("--force", action="store_true")
    psh.set_defaults(func=cmd_semantic_holdout)

    pcb = sub.add_parser(
        "codebook-memory",
        help="acquired/novice/exposure codebook binding, interference, and restudy",
    )
    pcb.add_argument("--config", type=str, default=None)
    pcb.add_argument("--branch", type=str, required=True,
                     choices=["acquired", "novice", "exposure", "naive"])
    pcb.add_argument("--set", nargs="*", help="override config: key=value ...")
    pcb.add_argument("--force", action="store_true")
    pcb.set_defaults(func=cmd_codebook_memory)

    pfm = sub.add_parser(
        "facts-memory",
        help="acquired/novice fictional-fact recall, interference, and restudy",
    )
    pfm.add_argument("--config", type=str, default=None)
    pfm.add_argument("--branch", type=str, required=True,
                     choices=["acquired", "novice"])
    pfm.add_argument("--set", nargs="*", help="override config: key=value ...")
    pfm.add_argument("--force", action="store_true")
    pfm.set_defaults(func=cmd_facts_memory)

    prk = sub.add_parser(
        "realknow-memory",
        help="real pretrained-knowledge counterfactual savings: base-known vs "
             "difficulty-matched base-unknown, shared interference, and restudy",
    )
    prk.add_argument("--config", type=str, default=None)
    prk.add_argument("--branch", type=str, required=True,
                     choices=["acquired", "novice"])
    prk.add_argument("--set", nargs="*", help="override config: key=value ...")
    prk.add_argument("--force", action="store_true")
    prk.set_defaults(func=cmd_realknow_memory)

    pri = sub.add_parser(
        "realknow-interaction",
        help="randomized acquisition x direct/disjoint restudy interaction from "
             "one shared post-interference checkpoint",
    )
    pri.add_argument("--config", type=str, default=None)
    pri.add_argument("--set", nargs="*", help="override config: key=value ...")
    pri.add_argument("--force", action="store_true")
    pri.set_defaults(func=cmd_realknow_interaction)

    prt = sub.add_parser(
        "realknow-transfer",
        help="acquired-vs-withheld disjoint-restorer and prompt-format transfer "
             "test from a saved randomized post-interference checkpoint",
    )
    prt.add_argument("--config", type=str, default=None)
    prt.add_argument("--set", nargs="*", help="override config: key=value ...")
    prt.add_argument("--force", action="store_true")
    prt.set_defaults(func=cmd_realknow_transfer)

    prs = sub.add_parser(
        "realknow-syntax",
        help="controlled restorer prompt-syntax, surface-distance, and LoRA "
             "gradient-alignment sweep from a saved randomized checkpoint",
    )
    prs.add_argument("--config", type=str, default=None)
    prs.add_argument("--set", nargs="*", help="override config: key=value ...")
    prs.add_argument("--force", action="store_true")
    prs.set_defaults(func=cmd_realknow_syntax)

    pfc = sub.add_parser(
        "realknow-format-control",
        help="prompt-side rescue, adapter shrinkage, and content-free restudy "
             "controls from a saved randomized post-interference checkpoint",
    )
    pfc.add_argument("--config", type=str, default=None)
    pfc.add_argument("--set", nargs="*", help="override config: key=value ...")
    pfc.add_argument("--force", action="store_true")
    pfc.set_defaults(func=cmd_realknow_format_control)

    ppd = sub.add_parser(
        "phase-diagram",
        help="pretraining-age x update-expressivity access/erasure experiment",
    )
    ppd.add_argument("--config", type=str, default=None)
    ppd.add_argument(
        "--branch",
        type=str,
        required=True,
        choices=["acquired", "novice", "exposure"],
    )
    ppd.add_argument("--set", nargs="*", help="override config: key=value ...")
    ppd.add_argument("--force", action="store_true")
    ppd.set_defaults(func=cmd_phase_diagram)

    pbl = sub.add_parser(
        "b-learnability",
        help="Phase-B-only train/heldout learnability and carry diagnostic",
    )
    pbl.add_argument("--config", type=str, default=None)
    pbl.add_argument("--set", nargs="*", help="override config: key=value ...")
    pbl.add_argument("--force", action="store_true")
    pbl.set_defaults(func=cmd_b_learnability)

    pk = sub.add_parser("cardinality", help="answer-space cardinality control on numglue")
    pk.add_argument("--config", type=str, default=None)
    pk.add_argument("--sequence", type=str, default=None, help="comma-separated task keys")
    pk.add_argument("--set", nargs="*", help="override config: key=value ...")
    pk.add_argument("--force", action="store_true")
    pk.set_defaults(func=cmd_cardinality)

    pm = sub.add_parser("mechanism", help="controlled NTK mechanism experiment")
    pm.add_argument("--seed", type=int, default=0)
    pm.add_argument("--out", type=str, default="results/mechanism/run.json")
    pm.add_argument("--set", nargs="*", help="override run_mechanism kwargs")
    pm.set_defaults(func=cmd_mechanism)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
