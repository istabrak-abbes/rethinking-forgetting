import copy
import pytest
from recoverable_forgetting.review_confirmation import eligibility, confirmation_config


def pilot():
    return {"config": {"seed": 59, "task": "review_gsm8k"}, "b_task_acc": .2,
            "post_A": {"acquired_A": {"greedy": .9}, "acquired_C": {"greedy": .8}},
            "post_B": {"acquired_A": {"greedy": .1}, "acquired_C": {"greedy": .3}}}


def test_gate_never_depends_on_restudy():
    a = pilot()
    b = copy.deepcopy(a)
    a["restudy"] = "favorable"
    b["restudy"] = "unfavorable"
    assert eligibility(a) == eligibility(b)
    assert eligibility(a)["eligible"]


def test_failures_and_invalid_input():
    p = pilot()
    p["post_B"]["acquired_C"]["greedy"] = .7
    assert not eligibility(p)["eligible"]
    p = pilot()
    p["b_task_acc"] = .09
    assert not eligibility(p)["eligible"]
    p["b_task_acc"] = float("nan")
    with pytest.raises(ValueError):
        eligibility(p)


def test_wrong_pilot_rejected():
    p = pilot()
    p["config"]["seed"] = 60
    with pytest.raises(ValueError):
        eligibility(p)


def test_confirmation_removes_only_calibration_stop_flag():
    p = pilot()
    p["config"].update(n_train_steps=800,
        method_kwargs={"rk_stop_after_b": True, "rk_phase_a_steps": 600})
    cfg = confirmation_config(p, 60, "new-output")
    assert cfg.n_train_steps == 800 and cfg.seed == 60
    assert "rk_stop_after_b" not in cfg.method_kwargs
    assert cfg.method_kwargs["cm_restudy_budgets"] == [2, 4, 8, 16, 32]
    assert cfg.method_kwargs["rk_phase_a_steps"] == 600
    assert p["config"]["method_kwargs"]["rk_stop_after_b"] is True
