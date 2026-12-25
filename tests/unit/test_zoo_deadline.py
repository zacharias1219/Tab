"""Models grow in steps when there is a deadline. Without pressure the steps change nothing."""

import time

import numpy as np
import pytest

from tab.zoo import default_config, fit_model


def _data(n=600, d=8, k=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    return X, (X[:, :k] + rng.gumbel(size=(n, k))).argmax(1)


@pytest.mark.parametrize("family", ["hist_gb", "random_forest", "mlp"])
def test_a_distant_deadline_gives_the_same_model(family):
    X, y = _data()
    cfg = default_config(family)
    a, cut_a = fit_model(cfg, X, y, seed=0)
    b, cut_b = fit_model(cfg, X, y, seed=0, deadline=time.perf_counter() + 600)
    assert not cut_a and not cut_b
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))


@pytest.mark.parametrize("family", ["logistic", "hist_gb", "random_forest", "mlp"])
def test_a_passed_deadline_still_returns_a_usable_model(family):
    X, y = _data(4000, 60, 6)
    X = X * np.logspace(-2, 2, 60)  # badly scaled, so that no family is done after one step
    m, cut = fit_model(default_config(family), X, y, seed=0, deadline=time.perf_counter() - 1)
    assert cut
    assert np.isfinite(m.predict_proba(X[:5])).all()


def test_a_class_with_one_row_is_fitted():
    X, y = _data(200, 4, 2)
    y[0] = 2
    for family in ("hist_gb", "mlp"):
        m, _ = fit_model(default_config(family), X, y, seed=0)
        assert m.predict_proba(X).shape == (200, 3)
