"""Time-aware study (PREREG section 8): random folds vs forward chaining, on electricity if its
time ordering holds, and on a synthetic drift set with a known onset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bench import assemble as asm
from bench import datasets, grid
from bench.datasets import TIME_COL
from evalkit.stats import bootstrap_diff_ci
from tab.nested import outer_splits
from tab.time_split import forward_chaining_splits

ONSET = 0.6
N_SPLITS = 5


def check_ordering(X: pd.DataFrame, col: str) -> dict[str, Any]:
    if col not in X.columns:
        return {"usable": False, "reason": f"no column {col!r}"}
    t = pd.to_numeric(X[col], errors="coerce")
    if t.isna().any():
        return {"usable": False, "reason": "missing timestamps"}
    frac_monotone = float((np.diff(t.to_numpy()) >= 0).mean())
    n_unique = int(t.nunique())
    usable = frac_monotone >= 0.99 and n_unique >= 50
    return {
        "usable": usable,
        "fraction_non_decreasing": frac_monotone,
        "n_unique": n_unique,
        "reason": "time column is non-decreasing in row order"
        if usable
        else "row order is not time order",
    }


def compare(
    name: str, X: pd.DataFrame, y: pd.Series, spec: grid.GridSpec, runs_root: Path
) -> dict[str, Any]:
    """Tab on random folds against Tab on forward-chaining folds, both through the runner. In the
    forward arm Tab is also told the time column, so its inner folds are forward-chaining as well.
    Tab never uses that column as a feature, so the random arm does not get it either: the gap must
    come from the split alone."""
    y = y.astype(str)
    order = np.argsort(pd.to_numeric(X[TIME_COL]).to_numpy(), kind="mergesort")
    X, y = X.iloc[order].reset_index(drop=True), y.iloc[order].reset_index(drop=True)
    folds = list(range(N_SPLITS))
    arms = {
        "skill_random": ("tab", f"{name}-random", outer_splits(y, N_SPLITS, spec.seed)),
        "skill_forward": (
            "tab_time",
            f"{name}-forward",
            forward_chaining_splits(X[TIME_COL], n_splits=N_SPLITS),
        ),
    }
    out: dict[str, Any] = {}
    runs = []
    for key, (system, ds_name, splits) in arms.items():
        table = X if system == "tab_time" else X.drop(columns=[TIME_COL])
        ds = datasets.Dataset(ds_name, None, table, y, sorted(y.unique()), splits, "time_study")
        recs = grid.run_grid([system], [ds], folds, spec, runs_root)
        out[key] = [asm.run_skill(r) for r in recs]
        runs += recs
    out["failures"] = asm.failures(runs)
    out["note"] = asm.failure_note(runs)
    m, lo, hi = bootstrap_diff_ci(np.array(out["skill_random"]), np.array(out["skill_forward"]))
    return {**out, "optimism_gap": {"estimate": m, "ci_low": lo, "ci_high": hi}}


def synthetic_drift(
    n: int = 3000, onset: float = ONSET, seed: int = 0
) -> tuple[pd.DataFrame, pd.Series]:
    """Label rule flips sign on x2 after `onset` (fraction of time): random folds see both regimes,
    forward chaining must predict the new regime from the old one."""
    rng = np.random.RandomState(seed)
    t = np.sort(rng.uniform(0, 1, n))
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    after = t >= onset
    logit = 1.5 * x1 + np.where(after, -2.0, 2.0) * x2
    y = np.where(logit + rng.normal(scale=0.5, size=n) > 0, "a", "b")
    return pd.DataFrame({"t": t, "x1": x1, "x2": x2}), pd.Series(y)


def run(
    spec: grid.GridSpec, runs_root: Path, include_electricity: bool = True, n: int = 3000
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    Xs, ys = synthetic_drift(n)
    out["synthetic_drift"] = {
        "onset": ONSET,
        **compare("drift", Xs.rename(columns={"t": TIME_COL}), ys, spec, runs_root),
    }
    if include_electricity:
        ds = datasets.load("electricity")
        chk = check_ordering(ds.X, "date")
        out["electricity_ordering"] = chk
        if chk["usable"]:
            X = ds.X.rename(columns={"date": TIME_COL})
            out["electricity"] = compare("electricity", X, ds.y, spec, runs_root)
    g = out["synthetic_drift"]["optimism_gap"]
    stmt = f"Synthetic drift: random folds overstate skill by {g['estimate']:+.3f} [{g['ci_low']:+.3f}, {g['ci_high']:+.3f}] vs forward chaining."
    if "electricity" in out:
        e = out["electricity"]["optimism_gap"]
        stmt += f" Electricity: optimism gap {e['estimate']:+.3f} [{e['ci_low']:+.3f}, {e['ci_high']:+.3f}]."
    else:
        stmt += f" Electricity not used: {out.get('electricity_ordering', {}).get('reason', 'skipped')}."
    arms = [out[k] for k in ("synthetic_drift", "electricity") if k in out]
    out["failures"] = [f for a in arms for f in a["failures"]]
    out["statement"] = stmt + "".join(a.pop("note") for a in arms)
    return out


def main(argv: list[str] | None = None) -> int:
    """`python -m bench.time_study --check`: is electricity stored in time order? (PREREG section 8)"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", required=True)
    ap.parse_args(argv)
    chk = check_ordering(datasets.load("electricity").X, "date")
    print(json.dumps(chk, indent=2))
    return 0 if chk["usable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
