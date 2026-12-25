"""US-1 at the edges: hard ceilings, tables that lose a class over time, empty and drifting inputs."""

import time
import warnings

import numpy as np
import pandas as pd
import pytest

from tab import Tab


def _wide(n, d, k, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, d)), columns=[f"f{i}" for i in range(d)])
    z = np.column_stack([X["f0"] * (j + 1) + X[f"f{j + 1}"] for j in range(k)]) + rng.gumbel(
        size=(n, k)
    )
    return X, pd.Series(z.argmax(1).astype(str))


def test_one_slow_trial_cannot_break_the_ceiling():
    """The second trial here used to run ~30x longer than planned."""
    X, y = _wide(3000, 200, 6)
    t0 = time.perf_counter()
    m = Tab(ceiling_s=8.0, seed=0).fit(X, y)
    assert time.perf_counter() - t0 <= 8.0 * 1.10
    assert (
        len({h["family"] for h in m.report_.history}) >= 2
    )  # boosting is still tried, just cut short
    p = m.predict_proba(X.iloc[:20])
    assert p.shape == (20, 6) and np.allclose(p.sum(1), 1)


def test_a_model_cut_short_is_reported():
    X, y = _wide(3000, 200, 6)
    m = Tab(ceiling_s=8.0, seed=0).fit(X, y)
    assert any(h["truncated"] for h in m.report_.history)
    assert not any(
        h["truncated"]
        for h in Tab(max_trials=2, seed=0).fit(X.iloc[:200], y.iloc[:200]).report_.history
    )


def test_class_that_dies_out_over_time_does_not_crash_stacking():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"t": np.arange(400), "a": rng.normal(size=400), "b": rng.normal(size=400)})
    y = ((X.a + 0.3 * rng.normal(size=400) > 0) & (X.t < 200)).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = Tab(max_trials=4, time_col="t").fit(X, y)
    assert m.report_.chosen != "stack"
    assert m.predict_proba(X).shape == (400, 2)


def test_predicting_zero_rows_gives_an_empty_table(binary_frame):
    X, y = binary_frame
    p = Tab(max_trials=2, seed=0).fit(X, y).predict_proba(X.iloc[:0])
    assert p.shape == (0, 2) and p.dtype == np.float64


def test_datetime_resolution_does_not_change_predictions():
    rng = np.random.default_rng(0)
    d = pd.Series(pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 700, 300), unit="D"))
    X = pd.DataFrame({"when": d.astype("datetime64[ns]"), "x": rng.normal(size=300)})
    y = (d > pd.Timestamp("2021-01-01")).astype(int)
    m = Tab(max_trials=3, seed=0).fit(X, y)
    want = m.predict_proba(X)
    for unit in ("us", "s"):
        got = m.predict_proba(X.assign(when=X["when"].astype(f"datetime64[{unit}]")))
        np.testing.assert_array_equal(got, want)


def test_integer_categories_read_back_as_floats_still_match():
    rng = np.random.default_rng(0)
    g = rng.integers(0, 4, 300)
    X = pd.DataFrame({"g": pd.Categorical(g), "x": rng.normal(size=300)})
    m = Tab(max_trials=2, seed=0).fit(X, pd.Series(g >= 2))
    drifted = X.assign(g=pd.Categorical(g.astype(float)))
    np.testing.assert_array_equal(m.predict_proba(drifted), m.predict_proba(X))


def test_unusable_columns_at_predict_time_are_announced(binary_frame):
    X, y = binary_frame
    m = Tab(max_trials=1, seed=0).fit(X, y)
    with pytest.warns(UserWarning, match="'x2'.*not numeric"):
        m.predict_proba(X.assign(x2="n/a"))
    with pytest.warns(UserWarning, match="'cat'.*never seen"):
        m.predict_proba(X.assign(cat="zzz"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.predict_proba(X)


def test_n_jobs_limits_every_model_not_only_the_forest(binary_frame, monkeypatch):
    from threadpoolctl import threadpool_info

    import tab.zoo

    X, y = binary_frame
    seen = []
    real = tab.zoo.HistGradientBoostingClassifier.fit

    def spy(self, *a, **k):
        seen.append(max(lib["num_threads"] for lib in threadpool_info()))
        return real(self, *a, **k)

    monkeypatch.setattr(tab.zoo.HistGradientBoostingClassifier, "fit", spy)
    Tab(max_trials=2, seed=0, n_jobs=1).fit(X, y)
    assert seen and set(seen) == {1}


def test_report_says_when_library_defaults_were_used(binary_frame):
    from tab.config import ControllerConfig

    X, y = binary_frame
    assert Tab(max_trials=1).fit(X, y).report_.provisional_params
    tuned = Tab(max_trials=1, controller=ControllerConfig(window=4), leak_threshold=0.8)
    assert not tuned.fit(X, y).report_.provisional_params


def test_slow_stacking_is_abandoned_before_the_ceiling(binary_frame, monkeypatch):
    import tab.api

    class Slow(tab.api.Stacker):
        def fit(self, *a, **k):
            time.sleep(2.5)
            return super().fit(*a, **k)

    monkeypatch.setattr(tab.api, "Stacker", Slow)
    X, y = binary_frame
    m = Tab(ceiling_s=6.0, seed=0).fit(X, y)
    assert m.report_.actual_wall_s <= 6.0 * 1.10
    assert m.report_.chosen != "stack"
