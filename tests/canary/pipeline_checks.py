"""Data-level leak checks for the whole of `Tab.fit`. They look at the rows and values that really
reached each component, never at what the pipeline says it passed."""

from __future__ import annotations

import numpy as np
import pandas as pd

import tab.api
from tab import Tab


def noise_table(n: int = 240, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Labels are coin flips, so no honest model can beat the class prior out of sample."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=list("abcde"))
    return X, pd.Series(np.array(["no", "yes"])[rng.permutation(n) % 2])


def noise_advantage() -> float:
    """How far the reported inner loss beats the prior on pure noise. Honest: about zero or worse."""
    X, y = noise_table()
    r = Tab(max_trials=4, seed=0).fit(X, y).report_
    return float(np.log(2) - min(r.best_single_loss, r.stack_loss))


def check_inner_preprocessing(monkeypatch, factory=None) -> None:
    """During the search, each row must be transformed by a preprocessor that never saw that row."""
    real = factory or tab.api.Preprocessor
    seen: list[tuple[str, set, list[set]]] = []

    class Spy(real):
        def fit(self, X):
            out = super().fit(X)
            self.rows, self.transformed = self.rows_fitted(X), []
            seen.append((self.mode, self.rows, self.transformed))
            return out

        def rows_fitted(self, X):
            return set(X.index) | set(getattr(self, "extra_rows", ()))

        def transform(self, X):
            self.transformed.append(set(X.index))
            return super().transform(X)

    monkeypatch.setattr(tab.api, "Preprocessor", Spy)
    X, y = noise_table()
    Tab(max_trials=4, seed=0).fit(X, y)
    for mode in ("onehot", "ordinal"):
        unseen: set = set()
        for m, rows, transformed in seen:
            if m == mode:
                unseen |= {i for t in transformed if not t & rows for i in t}
        missing = set(X.index) - unseen
        assert not missing, f"{mode}: {len(missing)} rows were only transformed by a preprocessor fitted on them"


def _rows(a: np.ndarray) -> set[bytes]:
    return {r.tobytes() for r in np.asarray(a, dtype=np.float64)}


def check_cross_fitting(monkeypatch, module, cls_name: str, factory=None) -> None:
    """Every out-of-fold row a meta-model scores must come from a copy that was not fitted on it."""
    real = factory or getattr(module, cls_name)
    scored: list[int] = []

    def flat(p):
        return np.hstack(p) if isinstance(p, (list, tuple)) else np.asarray(p)

    class Spy(real):
        def fit(self, p, *a, **k):
            self.fitted_on = _rows(flat(p))
            return super().fit(p, *a, **k)

        def _check(self, p):
            rows = _rows(flat(p))
            assert not rows & self.fitted_on, f"{cls_name} scored {len(rows & self.fitted_on)} rows it was fitted on"
            scored.append(len(rows))

        def predict_proba(self, p):
            self._check(p)
            return super().predict_proba(p)

        def transform(self, p):
            self._check(p)
            return super().transform(p)

    monkeypatch.setattr(module, cls_name, Spy)
    X, y = noise_table()
    Tab(max_trials=4, seed=0).fit(X, y)
    assert sum(scored) >= 0.95 * len(X), "the spy saw too few scored rows to prove anything"
