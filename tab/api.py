"""Public API (ARCHITECTURE 4.1)."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from tab import config as C
from tab._metrics import ece, log_loss_rows
from tab.calibration import apply_temperature, cross_fit_calibration
from tab.config import ControllerConfig
from tab.controller import should_stop
from tab.leak import DEFAULT_THRESHOLD, detect_leaks
from tab.nested import inner_folds
from tab.planner import STACK_MAX_BASE, Planner, Trial, best_by_family, ranked
from tab.preprocess import Preprocessor, dedupe_columns, normalize_frame
from tab.stacking import Stacker
from tab.time_split import forward_chaining_splits
from tab.zoo import FAMILIES, fit_model, full_proba

INNER_FOLDS = 3
LEAK_SCAN_ROWS = 5000
LEAK_SCAN_SHARE = 0.05  # of the ceiling
STACK_MIN_GAIN = 1e-4


def validate_inputs(X: pd.DataFrame, y: pd.Series) -> None:
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame")
    if len(X) != len(y):
        raise ValueError(f"X has {len(X)} rows but y has {len(y)}")
    if len(X) > C.MAX_ROWS:
        raise ValueError(f"Tab supports at most 50,000 rows; got {len(X):,} (NFR-5)")
    if X.shape[1] > C.MAX_COLS:
        raise ValueError(f"Tab supports at most 200 columns; got {X.shape[1]} (NFR-5)")
    if X.shape[1] == 0:
        raise ValueError("X has no columns")
    ys = pd.Series(y)
    if ys.isna().any():
        raise ValueError("target has missing values (NaN); drop or label those rows first")
    k = ys.nunique()
    if k < 2 or k > C.MAX_CLASSES:
        raise ValueError(f"Tab supports between 2 and 10 classes; got {k} classes (NFR-5)")
    if len(X) < 2 * INNER_FOLDS:
        raise ValueError(f"need at least {2 * INNER_FOLDS} rows")


def _sorted_classes(y: pd.Series) -> np.ndarray:
    vals = pd.Series(y).to_numpy()
    try:
        return np.unique(vals)
    except TypeError:
        return np.array(sorted(pd.unique(vals), key=str), dtype=object)


def _mean_and_ci(rows: np.ndarray) -> tuple[float, tuple[float, float]]:
    mean = float(rows.mean())
    half = 1.96 * float(rows.std(ddof=1)) / math.sqrt(rows.size) if rows.size > 1 else 0.0
    return mean, (mean - half, mean + half)


def _entry(
    model: str,
    family: str,
    params: dict[str, Any],
    loss: float,
    ci: tuple[float, float],
    fold_losses: list[float],
    wall_s: float = 0.0,
) -> dict[str, Any]:
    """One leaderboard row (contracts/leaderboard.schema.json, without the rank)."""
    return {
        "model": model,
        "family": family,
        "params": params,
        "mean_log_loss": loss,
        "ci_low": ci[0],
        "ci_high": ci[1],
        "fold_log_loss": fold_losses,
        "wall_s": wall_s,
    }


@dataclass
class FitReport:
    actual_wall_s: float
    refit_s: float
    stop_reason: str
    n_trials: int
    n_failed_trials: int
    leaderboard: list[dict[str, Any]]
    ece_before: float | None
    ece_after: float | None
    calibrated: bool
    temperature: float | None
    chosen: str
    stack_considered: bool
    best_single_loss: float | None
    stack_loss: float | None
    leak_flags: list[dict[str, Any]]
    refit_mode: str
    provisional_params: bool  # True if the controller or leak threshold was left at its default
    ceiling_s: float | None
    max_trials: int | None
    timings: dict[str, float]
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _Folds:
    """The training table with its inner folds and the per-fold preprocessed arrays."""

    def __init__(self, X: pd.DataFrame, y: np.ndarray, k: int, folds: list, observer: Any):
        self.X, self.y, self.k, self.folds, self.observer = X, y, k, folds, observer
        self.index = X.index.to_numpy()
        self.fold_id = np.full(len(X), -1)
        for f, (_, va) in enumerate(folds):
            self.fold_id[va] = f
        self.scored = self.fold_id >= 0  # forward chaining never validates the first rows
        self.preprocessors: dict[tuple[str, int], Preprocessor] = {}
        self._arrays: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}

    def arrays(self, mode: str, f: int) -> tuple[np.ndarray, np.ndarray]:
        key = (mode, f)
        if key not in self._arrays:
            tr, va = self.folds[f]
            pre = Preprocessor(mode=mode, observer=self.observer).fit(self.X.iloc[tr])
            self.preprocessors[key] = pre
            self._arrays[key] = (pre.transform(self.X.iloc[tr]), pre.transform(self.X.iloc[va]))
        return self._arrays[key]

    def losses(self, oof: np.ndarray) -> tuple[float, tuple[float, float], list[float]]:
        """(mean, interval, per-fold means) of the log loss of out-of-fold predictions."""
        mean, ci = _mean_and_ci(log_loss_rows(self.y[self.scored], oof[self.scored]))
        per_fold = [float(log_loss_rows(self.y[va], oof[va]).mean()) for _, va in self.folds]
        return mean, ci, per_fold


@dataclass
class _Selection:
    """What `predict_proba` will use, and how it did on the inner folds."""

    kind: str = "prior"  # "prior", "single" or "stack"
    members: list[Trial] = field(default_factory=list)
    oof: np.ndarray | None = None
    stacker: Stacker | None = None
    stack_considered: bool = False
    stack_loss: float | None = None
    stack_entry: dict[str, Any] | None = None

    @property
    def chosen(self) -> str:
        return self.members[0].name if self.kind == "single" else self.kind


@dataclass
class _Member:
    """A fitted base model: one refit on all rows, or the bag of its fold models."""

    preprocessors: list[Preprocessor]
    models: list[Any]

    def predict(self, X: pd.DataFrame, k: int) -> np.ndarray:
        ps = [
            full_proba(m, pre.transform(X, warn=i == 0), k)
            for i, (m, pre) in enumerate(zip(self.models, self.preprocessors, strict=True))
        ]
        return ps[0] if len(ps) == 1 else np.mean(ps, axis=0)


class Tab:
    def __init__(
        self,
        *,
        ceiling_s: float | None = None,
        max_trials: int | None = None,
        seed: int = 0,
        n_jobs: int = 1,
        controller: ControllerConfig | None = None,
        time_col: str | None = None,
        stacking: bool = True,
        calibrate: bool = True,
        leak_threshold: float | None = None,
        _observer: Any = None,
    ):
        if (ceiling_s is None) == (max_trials is None):
            raise ValueError("set exactly one of ceiling_s (time mode) or max_trials (trial mode)")
        if ceiling_s is not None and not ceiling_s > 0:
            raise ValueError("ceiling_s must be positive")
        if max_trials is not None and max_trials < 1:
            raise ValueError("max_trials must be >= 1")
        self.ceiling_s = ceiling_s
        self.max_trials = max_trials
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.controller = controller or ControllerConfig()
        self.time_col = time_col
        self.stacking = stacking
        self.calibrate = calibrate
        self.leak_threshold = DEFAULT_THRESHOLD if leak_threshold is None else leak_threshold
        self._defaults_used = controller is None or leak_threshold is None
        self._observer = _observer
        self._fitted = False

    def _threads(self) -> threadpool_limits:
        """Boosting and linear algebra ignore `n_jobs`, so their thread pools are capped as well."""
        return threadpool_limits(self.n_jobs if self.n_jobs > 0 else os.cpu_count())

    # ---------------------------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y: pd.Series) -> Tab:
        with self._threads():
            return self._fit(X, y)

    def _fit(self, X: pd.DataFrame, y: pd.Series) -> Tab:
        t0 = time.perf_counter()
        timings: dict[str, float] = {}

        def lap(name: str, since: float) -> float:
            now = time.perf_counter()
            timings[name] = now - since
            return now

        data = self._prepare(X, y)
        t = time.perf_counter()
        leak_flags = self._scan_for_leaks(data.X, pd.Series(y))
        t = lap("leak_scan_s", t)
        trials, stop_reason = self._search(data, t0)
        t = lap("search_s", t)
        end = None if self.ceiling_s is None else t0 + self.ceiling_s
        sel = self._select(data, trials, end)
        ece_before, ece_after = self._calibrate(data, sel)
        t = lap("select_s", t)
        refit_mode = self._refit(data, sel, end)
        refit_s = max(lap("refit_s", t) - t, 1e-9)

        self._kind, self._stacker = sel.kind, sel.stacker
        self._fitted = True
        self.report_ = FitReport(
            actual_wall_s=time.perf_counter() - t0,
            refit_s=refit_s,
            stop_reason=stop_reason,
            n_trials=len(trials),
            n_failed_trials=sum(t.status != "ok" for t in trials),
            leaderboard=self._leaderboard(data, trials, sel),
            ece_before=ece_before,
            ece_after=ece_after,
            calibrated=self._temperature is not None,
            temperature=self._temperature,
            chosen=sel.chosen,
            stack_considered=sel.stack_considered,
            best_single_loss=next((t.mean_loss for t in ranked(trials)), None),
            stack_loss=sel.stack_loss,
            leak_flags=leak_flags,
            refit_mode=refit_mode,
            provisional_params=self._defaults_used,
            ceiling_s=self.ceiling_s,
            max_trials=self.max_trials,
            timings=timings,
            history=[
                {
                    "trial": t.idx,
                    "family": t.family,
                    "loss": t.mean_loss if math.isfinite(t.mean_loss) else None,
                    "wall_s": t.wall_s,
                    "status": t.status,
                    "truncated": t.truncated,
                }
                for t in trials
            ],
        )
        return self

    # ---- the steps of fit, in order -------------------------------------------------------
    def _prepare(self, X: pd.DataFrame, y: pd.Series) -> _Folds:
        """Check the input, encode the labels, split off the time column and make the inner folds."""
        validate_inputs(X, y)
        X, y = normalize_frame(X), pd.Series(y)
        times = None
        if self.time_col is not None:
            tc = dedupe_columns([self.time_col])[0]
            if tc not in X.columns:
                raise ValueError(f"time column {self.time_col!r} not in X")
            times = X[tc]
            X = X.drop(columns=[tc])
        self.columns_ = list(X.columns)
        self.classes_ = _sorted_classes(y)
        self._k = int(self.classes_.size)
        code = {c: i for i, c in enumerate(self.classes_.tolist())}
        yc = np.array([code[v] for v in y.to_numpy().tolist()], dtype=np.int64)
        prior = np.bincount(yc, minlength=self._k).astype(float) + 1e-3
        self._prior = prior / prior.sum()
        if times is not None:
            folds = forward_chaining_splits(times, n_splits=INNER_FOLDS)
        else:
            folds = inner_folds(yc, INNER_FOLDS, self.seed)
        return _Folds(X, yc, self._k, folds, self._observer)

    def _scan_for_leaks(self, X: pd.DataFrame, y: pd.Series) -> list[dict[str, Any]]:
        """Flagged columns, plus one entry per column or scan that could not be checked."""
        end = None
        if self.ceiling_s is not None:
            end = time.perf_counter() + LEAK_SCAN_SHARE * self.ceiling_s
        try:
            report = detect_leaks(
                X,
                y.to_numpy(),
                threshold=self.leak_threshold,
                null_columns=0,
                seed=self.seed,
                max_rows=LEAK_SCAN_ROWS,
                deadline=end,
            )
            return [f for f in report.flags if f["flagged"] or f["type"] == "not_scanned"]
        except Exception as e:  # never let a diagnostic break fitting
            return [
                {
                    "column": None,
                    "type": "detector_error",
                    "score": 0.0,
                    "flagged": False,
                    "error": str(e),
                }
            ]

    def _search(self, data: _Folds, t0: float) -> tuple[list[Trial], str]:
        planner = Planner(t0, self.ceiling_s, self.seed, self.stacking)
        trials: list[Trial] = []
        while self.max_trials is None or len(trials) < self.max_trials:
            cfg = planner.next_config(len(trials), trials)
            if cfg is None:
                return trials, "ceiling"
            trial = self._run_trial(data, len(trials), cfg, planner.deadline(cfg, trials))
            trials.append(trial)
            planner.observe(trial)
            self._free_memory(trials)
            reason = should_stop([t.mean_loss for t in trials], self.controller)
            if reason:
                return trials, reason
            if self.ceiling_s is not None and time.perf_counter() >= planner.end:
                return trials, "ceiling"
        return trials, "max_trials"

    def _run_trial(
        self, data: _Folds, i: int, cfg: dict[str, Any], deadline: float | None
    ) -> Trial:
        start = time.perf_counter()
        t = Trial(i, cfg["family"], cfg["params"])
        oof = np.full((len(data.y), data.k), np.nan)
        models = []
        try:
            mode = FAMILIES[t.family].preproc_mode
            for f, (tr, va) in enumerate(data.folds):
                Xtr, Xva = data.arrays(mode, f)
                fold_end = None
                if deadline is not None:  # an equal share of what is left for each fold
                    now = time.perf_counter()
                    fold_end = now + (deadline - now) / (len(data.folds) - f)
                model, cut = fit_model(cfg, Xtr, data.y[tr], self.seed + i, self.n_jobs, fold_end)
                if data.observer is not None:
                    data.observer.record("model", data.index[tr])
                    data.observer.record_oof(data.index[tr], data.index[va])
                oof[va] = full_proba(model, Xva, data.k)
                models.append(model)
                t.truncated |= cut
            t.mean_loss, t.ci, t.fold_losses = data.losses(oof)
            t.oof, t.fold_models = oof, models
        except Exception as e:  # a failed trial is recorded, never fatal
            t.status = "failed"
            t.error = f"{type(e).__name__}: {e}"[:300]
            t.mean_loss = math.nan
        t.wall_s = time.perf_counter() - start
        return t

    @staticmethod
    def _free_memory(trials: list[Trial]) -> None:
        """Keep fold models and predictions only for the best trial of each family."""
        keep = {t.idx for t in best_by_family(trials)}
        for t in trials:
            if t.idx not in keep:
                t.fold_models = t.oof = None

    def _select(self, data: _Folds, trials: list[Trial], end: float | None) -> _Selection:
        """The best single model, or a stack of the best model per family if that does better.
        Stacking is abandoned as soon as finishing it would leave no time before `end`."""
        bases = best_by_family(trials)[:STACK_MAX_BASE]
        if not bases:
            return _Selection()
        best = bases[0]
        sel = _Selection("single", [best], best.oof)
        y, fold_id = data.y, data.fold_id
        fit_rows = [data.scored & (fold_id != f) for f in range(len(data.folds))]
        # with forward chaining a class can be missing from the rows a stacker would learn from
        learnable = all(np.unique(y[rows]).size >= 2 for rows in fit_rows)
        if not self.stacking or len(bases) < 2 or not learnable:
            return sel

        def fit_stacker(rows: np.ndarray) -> Stacker:
            if data.observer is not None:
                data.observer.record("stacker", data.index[rows])
            return Stacker(seed=self.seed).fit([o[rows] for o in base_oof], y[rows], data.k)

        base_oof = [t.oof for t in bases if t.oof is not None]
        oof = np.full((len(y), data.k), np.nan)
        for f, rows in enumerate(fit_rows):
            start = time.perf_counter()
            held_out = fold_id == f
            oof[held_out] = fit_stacker(rows).predict_proba([o[held_out] for o in base_oof])
            if end is not None:
                now = time.perf_counter()
                fits_left = len(fit_rows) - f  # the other folds and the final fit
                if now + 1.1 * fits_left * (now - start) > end - 0.03 * (self.ceiling_s or 0.0):
                    return sel
        loss, ci, fold_losses = data.losses(oof)
        names = [t.name for t in bases]
        sel.stack_considered, sel.stack_loss = True, loss
        sel.stack_entry = _entry(
            f"stack({','.join(names)})",
            "stack",
            {"members": names, "meta": "logistic C=1"},
            loss,
            ci,
            fold_losses,
        )
        if loss < best.mean_loss - STACK_MIN_GAIN:
            sel.kind, sel.members, sel.oof = "stack", bases, oof
            sel.stacker = fit_stacker(data.scored)
        return sel

    def _calibrate(self, data: _Folds, sel: _Selection) -> tuple[float | None, float | None]:
        """Set the temperature if cross-fitting says it helps. Returns ECE before and after."""
        self._temperature: float | None = None
        if sel.oof is None:
            return None, None
        rows = data.scored
        before = ece(data.y[rows], sel.oof[rows])
        if not self.calibrate:
            return before, before
        res = cross_fit_calibration(
            sel.oof[rows],
            data.y[rows],
            data.fold_id[rows],
            observer=data.observer,
            index=data.index[rows],
        )
        if not res.use:
            return before, before
        self._temperature = res.temperature
        return before, res.ece_after

    def _refit(self, data: _Folds, sel: _Selection, deadline: float | None) -> str:
        """Refit the chosen models on every row. A model that was cut short, or that has no time
        left for a refit, is used as the bag of its fold models, which is what was validated."""
        full: dict[str, tuple[Preprocessor, np.ndarray]] = {}
        self._members: list[_Member] = []
        bagged = False
        for i, t in enumerate(sel.members):
            mode = FAMILIES[t.family].preproc_mode
            share = None
            if deadline is not None:
                now = time.perf_counter()
                share = now + 0.9 * (deadline - now) / (len(sel.members) - i)
            model, cut = None, t.truncated
            if not cut:
                if mode not in full:
                    pre = Preprocessor(mode=mode, observer=data.observer).fit(data.X)
                    full[mode] = (pre, pre.transform(data.X))
                seed = self.seed + t.idx
                model, cut = fit_model(t.cfg, full[mode][1], data.y, seed, self.n_jobs, share)
                if data.observer is not None:
                    data.observer.record("model", data.index)
            if cut and t.fold_models:
                pres = [data.preprocessors[(mode, f)] for f in range(len(data.folds))]
                self._members.append(_Member(pres, t.fold_models))
                bagged = True
            else:
                self._members.append(_Member([full[mode][0]], [model]))
        if not sel.members:
            return "none"
        return "fold_bag" if bagged else "full"

    def _leaderboard(
        self, data: _Folds, trials: list[Trial], sel: _Selection
    ) -> list[dict[str, Any]]:
        rows = [
            _entry(t.name, t.family, t.params, t.mean_loss, t.ci, t.fold_losses, t.wall_s)
            for t in ranked(trials)
        ]
        if sel.stack_entry is not None:
            rows.append(sel.stack_entry)
        if not rows:
            loss, ci, fold_losses = data.losses(np.tile(self._prior, (len(data.y), 1)))
            rows = [_entry("prior", "prior", {}, loss, ci, fold_losses)]
        rows.sort(key=lambda e: (e["mean_log_loss"], e["model"]))
        return [{"rank": i, **e} for i, e in enumerate(rows, 1)]

    # ---------------------------------------------------------------------------------------
    def _align(self, X: pd.DataFrame) -> pd.DataFrame:
        X = normalize_frame(X)
        missing = [c for c in self.columns_ if c not in X.columns]
        if missing:
            raise ValueError(f"columns missing at predict time: {missing[:5]}")
        return X[self.columns_]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("call fit before predict_proba")
        X = self._align(X)
        if len(X) == 0:
            return np.zeros((0, self._k), dtype=np.float64)
        if self._kind == "prior":
            return np.tile(self._prior, (len(X), 1))
        with self._threads():
            probas = [m.predict(X, self._k) for m in self._members]
            p = probas[0] if self._stacker is None else self._stacker.predict_proba(probas)
        if self._temperature is not None:
            p = apply_temperature(p, self._temperature)
        p = np.clip(np.asarray(p, dtype=np.float64), 0.0, None)
        return p / p.sum(axis=1, keepdims=True)

    # ---------------------------------------------------------------------------------------
    def leaderboard_json(self) -> dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("not fitted")
        return {
            "schema_version": "1",
            "metric": "inner_cv_log_loss",
            "entries": self.report_.leaderboard,
        }

    def write_leaderboard(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.leaderboard_json(), indent=2), encoding="utf-8")
        return path
