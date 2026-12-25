"""US-5: calibration is used only when it helps on held-out folds (the older test accepts either answer)."""

import numpy as np

from tab.calibration import cross_fit_calibration


def _table(seed, sharpen):
    rng = np.random.default_rng(seed)
    q = rng.uniform(0.05, 0.95, 60)
    y = (rng.random(60) < q).astype(int)
    logit = np.log(q / (1 - q)) * sharpen
    p = 1 / (1 + np.exp(-logit))
    return np.column_stack([1 - p, p]), y


def _used(sharpen):
    folds = np.arange(60) % 3
    results = [cross_fit_calibration(*_table(s, sharpen), folds) for s in range(40)]
    for r in results:
        assert r.use == (r.log_loss_after < r.log_loss_before)
    return np.mean([r.use for r in results])


def test_calibrated_probabilities_are_mostly_left_alone():
    assert _used(sharpen=1.0) < 0.5


def test_overconfident_probabilities_are_mostly_corrected():
    assert _used(sharpen=4.0) > 0.9
