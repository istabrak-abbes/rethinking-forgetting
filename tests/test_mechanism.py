"""Tests for the controlled NTK mechanism experiment.

These assert the proposal's mechanistic predictions (H5) on a tiny model:
  * the one-step master equation holds (predicted ~ measured Delta log pi);
  * SFT forgetting grows with steps (a mean) while GRPO's stays bounded.
"""

import pytest

torch = pytest.importorskip("torch")

from recoverable_forgetting.mechanism import run_mechanism


def test_mechanism_master_equation_and_split():
    res = run_mechanism(seed=0, pretrain_steps=250)

    # base actually learned the ability it will be asked to retain
    assert res["base_acc"] > 0.6

    # H5 / Section 7: the one-step NTK prediction tracks the measured change.
    assert res["validation"]["sft"]["pearson"] > 0.9
    # GRPO covariance term is noisier but should still be positively correlated.
    assert res["validation"]["grpo"]["pearson"] > 0.3

    # The SFT/RL split (the headline mechanism):
    #   SFT forgetting is large and grows (a kernel MEAN ~ O(t));
    #   GRPO forgetting is small and bounded (a kernel COVARIANCE ~ O(1)).
    assert res["sft"]["final_forgetting"] > 5 * res["grpo"]["final_forgetting"]
    assert res["sft"]["slope_per_step"] > res["grpo"]["slope_per_step"]
    assert res["grpo"]["max_forgetting"] < 0.2 * res["sft"]["max_forgetting"]


def test_mechanism_reproducible():
    a = run_mechanism(seed=3, ft_steps=20, pretrain_steps=200)
    b = run_mechanism(seed=3, ft_steps=20, pretrain_steps=200)
    assert a["sft"]["final_forgetting"] == pytest.approx(b["sft"]["final_forgetting"])
