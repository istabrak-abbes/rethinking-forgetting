from pathlib import Path

import pytest

from recoverable_forgetting.analysis.severity_figure import load_campaign

ROOT = Path(__file__).resolve().parents[1] / "results/recoverable_forgetting"


def test_acquisition_is_not_post_interference_recall():
    rows = load_campaign(ROOT, "severity", 200)
    assert sum(r["after_acquisition"] for r in rows) / 5 == pytest.approx(.764)
    assert sum(r["after_interference"] for r in rows) / 5 == pytest.approx(.0213333333)


def test_severity_retains_failed_seeds_and_pairs_gains():
    rows = load_campaign(ROOT, "interference", 1200)
    assert [r["seed"] for r in rows] == [100, 101, 102, 103, 104]
    assert sum(r["budgets"][8]["direct"] == 0 for r in rows) == 2
    assert sum(r["budgets"][8]["direct"] for r in rows) / 5 == pytest.approx(.2173333333)
    assert all(r["budgets"][8]["direct_gain"] == r["budgets"][8]["direct"] for r in rows)


def test_axis_config_mismatch_rejected():
    with pytest.raises(FileNotFoundError):
        load_campaign(ROOT, "not_a_campaign", 400)
