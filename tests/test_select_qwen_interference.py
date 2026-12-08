import json

import pytest

from recoverable_forgetting.analysis.select_qwen_interference import select


def _artifact(path, steps, post_b_a, post_b_c, *, b_acc=0.96):
    data = {
        "status": "interference_only",
        "config": {"n_train_steps": steps},
        "post_A": {
            "acquired_A": {"greedy": 0.94},
            "acquired_C": {"greedy": 0.93},
        },
        "post_B": {
            "acquired_A": {"greedy": post_b_a},
            "acquired_C": {"greedy": post_b_c},
        },
        "b_task_acc": b_acc,
    }
    path.write_text(json.dumps(data))
    return path


def test_selects_least_aggressive_passing_candidate(tmp_path):
    p800 = _artifact(tmp_path / "800.json", 800, 0.08, 0.10)
    p1200 = _artifact(tmp_path / "1200.json", 1200, 0.01, 0.02)
    steps, summary = select([p1200, p800])
    assert steps == 800
    assert summary["gate"] == "passed"


def test_rejects_candidate_when_either_acquired_set_remains_accessible(tmp_path):
    p800 = _artifact(tmp_path / "800.json", 800, 0.08, 0.11)
    p1200 = _artifact(tmp_path / "1200.json", 1200, 0.12, 0.02)
    with pytest.raises(RuntimeError):
        select([p800, p1200])
