"""The boring model zoo (US-4): logistic, random forest, histogram gradient boosting, small MLP."""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier


@dataclass(frozen=True)
class Family:
    name: str
    preproc_mode: str
    sample: Callable[[np.random.RandomState], dict[str, Any]]
    default: dict[str, Any]
    cost: Callable[[dict[str, Any]], float] = field(default=lambda p: 1.0)


def _logistic_sample(rng):
    return {"C": float(10 ** rng.uniform(-3, 2))}


def _rf_sample(rng):
    return {
        "n_estimators": int(rng.choice([100, 200, 300])),
        "max_features": rng.choice(["sqrt", "0.3", "0.6"]).item(),
        "min_samples_leaf": int(rng.choice([1, 2, 5, 10])),
    }


def _hgb_sample(rng):
    return {
        "learning_rate": float(10 ** rng.uniform(np.log10(0.02), np.log10(0.3))),
        "max_leaf_nodes": int(rng.choice([7, 15, 31, 63, 127])),
        "min_samples_leaf": int(rng.choice([5, 10, 20, 50, 100])),
        "l2_regularization": float(rng.choice([0.0, 1e-3, 1e-2, 0.1, 1.0, 10.0])),
    }


def _mlp_sample(rng):
    return {
        "hidden": rng.choice(["64", "128", "64,64", "128,64"]).item(),
        "alpha": float(10 ** rng.uniform(-5, -1)),
        "learning_rate_init": float(10 ** rng.uniform(-3.5, -2)),
    }


FAMILIES: dict[str, Family] = {
    "logistic": Family("logistic", "onehot", _logistic_sample, {"C": 1.0}, lambda p: 1.0),
    "random_forest": Family(
        "random_forest",
        "ordinal",
        _rf_sample,
        {"n_estimators": 100, "max_features": "sqrt", "min_samples_leaf": 1},
        lambda p: p["n_estimators"] / 100.0,
    ),
    "hist_gb": Family(
        "hist_gb",
        "ordinal",
        _hgb_sample,
        {
            "learning_rate": 0.1,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "l2_regularization": 0.0,
        },
        lambda p: 0.1 / p["learning_rate"] * (p["max_leaf_nodes"] / 31.0) ** 0.5,
    ),
    "mlp": Family(
        "mlp",
        "onehot",
        _mlp_sample,
        {"hidden": "64", "alpha": 1e-4, "learning_rate_init": 1e-3},
        lambda p: sum(int(h) for h in p["hidden"].split(",")) / 64.0,
    ),
}

# Fixed order of the first trials: cheap, robust defaults first so a model exists early.
DEFAULT_ORDER = ["logistic", "hist_gb", "random_forest", "mlp"]


def default_config(family: str, n_rows: int = 0, n_features: int = 0) -> dict[str, Any]:
    """The family's first configuration. The table size is accepted but does not change it."""
    return {"family": family, "params": dict(FAMILIES[family].default)}


def sample_config(rng: np.random.RandomState) -> dict[str, Any]:
    family = DEFAULT_ORDER[int(rng.randint(len(DEFAULT_ORDER)))]
    return {"family": family, "params": FAMILIES[family].sample(rng)}


def _max_features(v: str):
    return v if v == "sqrt" else float(v)


def build_model(cfg: dict[str, Any], seed: int, n_jobs: int = 1):
    fam, p = cfg["family"], cfg["params"]
    if fam == "logistic":
        return LogisticRegression(C=p["C"], max_iter=1000, random_state=seed)
    if fam == "random_forest":
        return RandomForestClassifier(
            n_estimators=p["n_estimators"],
            max_features=_max_features(p["max_features"]),
            min_samples_leaf=p["min_samples_leaf"],
            n_jobs=n_jobs,
            random_state=seed,
        )
    if fam == "hist_gb":
        return HistGradientBoostingClassifier(
            learning_rate=p["learning_rate"],
            max_leaf_nodes=p["max_leaf_nodes"],
            min_samples_leaf=p["min_samples_leaf"],
            l2_regularization=p["l2_regularization"],
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=seed,
        )
    if fam == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=tuple(int(h) for h in p["hidden"].split(",")),
            alpha=p["alpha"],
            learning_rate_init=p["learning_rate_init"],
            random_state=seed,
        )
    raise ValueError(f"unknown family {fam}")


def fit_model(
    cfg: dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    n_jobs: int = 1,
    deadline: float | None = None,
) -> tuple[Any, bool]:
    """Fit one model. Returns (model, truncated).

    With a `deadline` (a `time.perf_counter()` value) the model grows in steps, and what exists when
    time runs out is returned with truncated=True. At least one step always runs."""
    model = build_model(cfg, seed, n_jobs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        if cfg["family"] == "mlp":
            return _fit_mlp(model, X, y, seed, deadline)
        if deadline is None:
            return _fit_any(model, X, y), False
        return _fit_in_steps(cfg["family"], model, X, y, deadline)


def _fit_any(model, X: np.ndarray, y: np.ndarray):
    try:
        return model.fit(X, y)
    except ValueError:
        # Early stopping makes a stratified validation split; a class with one member breaks it.
        if getattr(model, "early_stopping", False) is not True:
            raise
        return model.set_params(early_stopping=False).fit(X, y)


# What grows, and by how much in the first step. Later steps are sized from the measured speed.
STEPS = {
    "logistic": ("max_iter", 20),
    "hist_gb": ("max_iter", 2),
    "random_forest": ("n_estimators", 4),
}


def _fit_in_steps(family: str, model, X: np.ndarray, y: np.ndarray, deadline: float):
    param, step = STEPS[family]
    total = getattr(model, param)
    model.set_params(warm_start=True)
    done = 0
    while True:
        start = time.perf_counter()
        step = min(step, total - done)
        # logistic regression counts iterations per call; the ensembles count the total so far
        model.set_params(**{param: step if family == "logistic" else done + step})
        _fit_any(model, X, y)
        done += step
        if family != "random_forest" and _converged(family, model, step, done):
            return model, False
        if done >= total:
            return model, False
        now = time.perf_counter()
        per_unit = (now - start) / step
        step = min(int(0.7 * (deadline - now) / max(per_unit, 1e-9)), 8 * step)
        if step < 1:
            return model, True


def _converged(family: str, model, step: int, done: int) -> bool:
    n_iter = int(np.max(model.n_iter_))
    return n_iter < (step if family == "logistic" else done)


MLP_EPOCHS, MLP_PATIENCE, MLP_TOL = 200, 10, 1e-4


def _fit_mlp(model, X: np.ndarray, y: np.ndarray, seed: int, deadline: float | None):
    """Epoch by epoch with early stopping on the log loss of a 10% validation part."""
    perm = np.random.RandomState(seed).permutation(len(y))
    n_val = max(1, len(y) // 10)
    val, tr = perm[:n_val], perm[n_val:]
    classes = np.unique(y)
    y_val = np.searchsorted(classes, y[val])
    best, best_weights, stale = np.inf, None, 0
    truncated = False
    for _ in range(MLP_EPOCHS):
        model.partial_fit(X[tr], y[tr], classes=classes)
        p = model.predict_proba(X[val])[np.arange(n_val), y_val]
        loss = float(-np.log(np.clip(p, 1e-15, 1.0)).mean())
        stale = 0 if loss < best - MLP_TOL else stale + 1
        if loss < best:
            best = loss
            best_weights = [w.copy() for w in (*model.coefs_, *model.intercepts_)]
        if stale >= MLP_PATIENCE:
            break
        if deadline is not None and time.perf_counter() >= deadline:
            truncated = True
            break
    if best_weights is not None:
        k = len(model.coefs_)
        model.coefs_, model.intercepts_ = best_weights[:k], best_weights[k:]
    return model, truncated


def full_proba(model, X: np.ndarray, k: int) -> np.ndarray:
    """predict_proba mapped onto all k classes (a fold may miss a class), rows renormalized."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p = model.predict_proba(X)
    out = np.zeros((X.shape[0], k), dtype=np.float64)
    out[:, np.asarray(model.classes_, dtype=np.int64)] = p
    out = np.clip(out, 1e-12, None)
    return out / out.sum(axis=1, keepdims=True)
