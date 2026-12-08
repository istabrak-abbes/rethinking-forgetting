import json
import subprocess
import sys
import pytest
from recoverable_forgetting.review_gsm_calibration import calibration_config, select
from recoverable_forgetting.review_confirmation import eligibility


@pytest.mark.parametrize("module", ["review_gsm_calibration", "review_confirmation"])
def test_fresh_runner_registers_gsm8k_before_training(module):
    # Use a fresh process: other tests importing review_tasks can mask this bug.
    subprocess.run([sys.executable, "-c",
        f"import recoverable_forgetting.{module}; "
        "from recoverable_forgetting.data.tasks import TASKS; "
        "assert callable(TASKS.get('review_gsm8k'))"], check=True)


def result(depth=400, post_b=.8):
    return {"config": {"seed": 59, "task": "review_gsm8k", "n_train_steps": depth,
                       "method_kwargs": {"rk_phase_a_steps": 600}},
            "post_A": {f"acquired_{t}": {"greedy": .9} for t in "AC"},
            "post_B": {f"acquired_{t}": {"greedy": post_b} for t in "AC"},
            "b_task_acc": .2, "restudy": [], "status": "interference_only"}


def test_calibration_cannot_restudy_or_change_other_parameters():
    pilot = result()
    cfg = calibration_config(pilot, 800, "new-output")
    assert cfg.method_kwargs["rk_stop_after_b"] is True
    assert cfg.seed == 59 and cfg.n_train_steps == 800
    assert cfg.method_kwargs["rk_phase_a_steps"] == 600
    assert "rk_stop_after_b" not in pilot["config"]["method_kwargs"]
    with pytest.raises(ValueError):
        calibration_config(pilot, 3200, "new-output")
    with pytest.raises(ValueError):
        calibration_config(result(post_b=.2), 800, "new-output")


def test_shallowest_eligible_depth_and_complete_grid_required(tmp_path):
    entries = []
    for depth in (800, 1600):
        out = tmp_path / str(depth)
        out.mkdir()
        r = result(depth, post_b=.2)
        source = out / "result.json"
        source.write_text(json.dumps(r))
        (out / "decision.json").write_text(json.dumps({"status": "complete", "depth": depth,
            "result": str(source), "eligibility": eligibility(r)}))
        entries.append({"depth": depth, "output_dir": str(out)})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"runs": entries}))
    assert select(manifest)["selected"]["depth"] == 800
    manifest.write_text(json.dumps({"runs": entries[:1]}))
    with pytest.raises(ValueError):
        select(manifest)
