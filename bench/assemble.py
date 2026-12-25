"""Assemble results.json from run records (ADR-004). Validates against the schema before writing."""

from __future__ import annotations

import json
import platform
import subprocess
import time
from collections import defaultdict
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import pyarrow.parquet as pq

import evalkit
from bench import datasets, params, paths, runner
from bench.grid import to_jsonable
from evalkit.headline import build_headline, compare_systems
from evalkit.schema import validate
from evalkit.stats import bootstrap_mean_ci, verdict

PRIMARY = "tab"
NOT_BASELINES = {
    "prior",
    "tab_fixed",
    "tab_nostack",
    "tab_time",
}  # stub and study arms are not headline baselines
NFR3_LIMIT_GB = 8.0


VERSIONED = (
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "pyarrow",
    "flaml",
    "autogluon.tabular",
    "xgboost",
    "xgboost-cpu",
    "lightgbm",
    "catboost",
    "torch",
)
REGISTERED_DATASETS, REGISTERED_FOLDS = 20, 5
REGISTERED_BASELINES = ("flaml", "autogluon", "hgb_default", "logreg")


def git_sha(root: Path = paths.ROOT) -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()  # noqa: S607
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()  # noqa: S607
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "0000000"


def hardware() -> dict[str, Any]:
    cpu = platform.processor() or platform.machine() or "unknown"
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "cpu_model": cpu,
        "n_logical_cpus": psutil.cpu_count(logical=True) or 1,
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 2),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
    }


def versions() -> dict[str, str]:
    import tab

    out = {"tab": tab.__version__, "evalkit": evalkit.__version__}
    for pkg in VERSIONED:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def dataset_list_sha() -> str:
    return datasets.file_sha256(paths.SELECTED)


def collect(
    runs_root: Path,
    systems: list[str],
    dsets: list[str],
    folds: list[int],
    seed: int,
    allow_missing: bool,
) -> list[dict[str, Any]]:
    out, missing = [], []
    for s in systems:
        for d in dsets:
            for f in folds:
                p = runner.run_dir(runs_root, s, d, f, seed) / "record.json"
                if p.exists():
                    out.append(json.loads(p.read_text(encoding="utf-8")))
                else:
                    missing.append(f"{s}/{d}/f{f}")
    if missing and not allow_missing:
        raise ValueError(
            f"{len(missing)} expected runs have no record (no run may be dropped): {missing[:10]}"
        )
    return out


def run_skill(rec: dict[str, Any]) -> float:
    """PREREG section 1: a failed run scores as the class-prior predictor (S = 0)."""
    return float(rec["scores"]["skill"]) if rec["status"] == "ok" else 0.0


def failures(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: r[k] for k in ("run_id", "status", "error")} for r in runs if r["status"] != "ok"]


def failure_note(runs: list[dict[str, Any]]) -> str:
    """A sentence for a study's statement, empty when every run finished."""
    n = len(failures(runs))
    return f" {n} of {len(runs)} runs failed and count as skill 0." if n else ""


def _on_shared_folds(
    a: dict[str, dict[str, Any]], b: dict[str, dict[str, Any]], what: str
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Per dataset, the values of two systems on the folds that both have, in the same order."""
    out_a, out_b = {}, {}
    for d in sorted(set(a) & set(b)):
        shared = sorted(set(a[d][what]) & set(b[d][what]))
        if shared:
            out_a[d] = np.array([a[d][what][f] for f in shared])
            out_b[d] = np.array([b[d][what][f] for f in shared])
    return out_a, out_b


def compare(
    table: dict[str, dict[str, dict[str, Any]]], primary: str, baseline: str
) -> dict[str, Any]:
    a, b = table.get(primary, {}), table.get(baseline, {})
    return compare_systems(
        baseline, *_on_shared_folds(a, b, "skill"), *_on_shared_folds(a, b, "auc")
    )


def per_dataset_table(runs: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    tab: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        grouped[(r["system"], r["dataset"])].append(r)
    for (s, d), rs in grouped.items():
        rs = sorted(rs, key=lambda r: r["fold"])
        ok = [r for r in rs if r["status"] == "ok"]
        tab[s][d] = {
            "folds": [r["fold"] for r in rs],
            "skill": {r["fold"]: run_skill(r) for r in rs},
            "auc": {r["fold"]: r["scores"]["auc"] for r in ok if r["scores"]["auc"] is not None},
            "log_loss": [r["scores"]["log_loss"] if r["status"] == "ok" else None for r in rs],
            "actual_s": [r["actual_wall_s"] for r in rs],
            "rss": [r["peak_rss_gb_tree"] for r in rs],
            "status": [r["status"] for r in rs],
        }
    return tab


def analyses(
    runs: list[dict[str, Any]], primary: str = PRIMARY, blockers: Sequence[str] = ()
) -> tuple[dict[str, Any], dict[str, Any]]:
    table = per_dataset_table(runs)
    systems = sorted(table)
    per_dataset = []
    for s in systems:
        for d, v in sorted(table[s].items()):
            row = {
                "system": s,
                "dataset": d,
                "n_folds": len(v["folds"]),
                "mean_skill": float(np.mean(list(v["skill"].values()))),
                "mean_log_loss": float(np.mean([x for x in v["log_loss"] if x is not None]))
                if any(x is not None for x in v["log_loss"])
                else None,
                "mean_auc": float(np.mean(list(v["auc"].values()))) if v["auc"] else None,
                "mean_actual_s": float(np.mean(v["actual_s"])),
                "median_actual_s": float(np.median(v["actual_s"])),
                "max_peak_rss_gb": float(np.max(v["rss"])),
                "failures": [st for st in v["status"] if st != "ok"],
            }
            if s != primary and primary in table and d in table[primary]:
                a, b = _on_shared_folds({d: table[primary][d]}, {d: v}, "skill")
                if not a:
                    per_dataset.append(row)
                    continue
                diff = a[d] - b[d]
                m, lo, hi = bootstrap_mean_ci(diff)
                row["vs_primary"] = {
                    "primary": primary,
                    "mean_diff": m,
                    "ci_low": lo,
                    "ci_high": hi,
                    "verdict": verdict(diff) if diff.size > 1 else "insufficient",
                }
            per_dataset.append(row)

    comparisons = []
    if primary in table:
        for s in systems:
            if s == primary or s in NOT_BASELINES:
                continue
            comparisons.append(compare(table, primary, s))

    prim_runs = [r for r in runs if r["system"] == primary]
    n_within = sum(r["within_nfr1"] for r in prim_runs)
    nfr1 = {
        "system": primary,
        "n_runs": len(prim_runs),
        "n_within": int(n_within),
        "fraction_within": (n_within / len(prim_runs)) if prim_runs else None,
        "passes": (n_within / len(prim_runs) >= 0.95) if prim_runs else None,
        "overruns": [
            {
                "run_id": r["run_id"],
                "budget_ratio": r["budget_ratio"],
                "actual_wall_s": r["actual_wall_s"],
            }
            for r in prim_runs
            if not r["within_nfr1"]
        ],
    }

    cost = []
    for s in systems:
        rs = [r for r in runs if r["system"] == s]
        cost.append(
            {
                "system": s,
                "n_runs": len(rs),
                "median_actual_s": float(np.median([r["actual_wall_s"] for r in rs])),
                "p95_actual_s": float(np.percentile([r["actual_wall_s"] for r in rs], 95)),
                "max_peak_rss_gb": float(max(r["peak_rss_gb_tree"] for r in rs)),
                "median_budget_ratio": float(np.median([r["budget_ratio"] for r in rs])),
                "n_failed": sum(r["status"] != "ok" for r in rs),
                "statuses": {
                    st: sum(r["status"] == st for r in rs)
                    for st in ("ok", "error", "timeout", "oom")
                },
            }
        )

    out: dict[str, Any] = {"per_dataset": per_dataset, "nfr1": nfr1, "cost": cost}
    floor = next((c for c in comparisons if c["baseline"] == "hgb_default"), None)
    if floor is not None:
        paid = floor["verdict"] == "win"
        out["floor_check"] = {
            "baseline": "hgb_default",
            "verdict": floor["verdict"],
            "passes": paid,
            "statement": "Tuning paid: Tab beats default HistGradientBoosting (interval excludes zero)."
            if paid
            else "Tuning did not pay: Tab does not beat default HistGradientBoosting with an interval excluding zero.",
        }
    if prim_runs:
        peak = max(prim_runs, key=lambda r: r["peak_rss_gb_tree"])
        out["memory"] = {
            "system": primary,
            "max_peak_rss_gb": peak["peak_rss_gb_tree"],
            "dataset": peak["dataset"],
            "limit_gb": NFR3_LIMIT_GB,
            "passes": peak["peak_rss_gb_tree"] <= NFR3_LIMIT_GB,
        }
    n_datasets = len(table.get(primary, {}))
    headline = build_headline(primary, comparisons, n_datasets, blockers)
    return out, headline


def claim_blockers(config: dict[str, Any]) -> list[str]:
    """Every way in which a run falls short of the registered benchmark (PREREG sections 1, 3-5)."""
    if config["mode"] != "full":
        return [f"this is a {config['mode']} run that checks the pipeline, not the benchmark"]
    out = []
    if (n := len(config["datasets"])) < REGISTERED_DATASETS:
        out.append(f"{n} of {REGISTERED_DATASETS} datasets")
    if (n := len(config["folds"])) < REGISTERED_FOLDS:
        out.append(f"{n} of {REGISTERED_FOLDS} folds")
    if missing := [s for s in REGISTERED_BASELINES if s not in config["systems"]]:
        out.append(f"not compared with {', '.join(missing)}")
    if config["provisional_params"]:
        out.append("Tab ran with provisional parameters, not the ones set on the development pool")
    if not datasets.check_frozen():
        out.append("the dataset list is not frozen")
    return out


def dataset_sizes(dsets: list[str]) -> list[dict[str, Any]]:
    """Size of the first training fold, read from the split files (none if they are gone)."""
    out = []
    for d in dsets:
        f = paths.safe_join(paths.SPLITS, d, "f0", "train.parquet")
        classes = paths.safe_join(paths.LABELS, d, "f0", "classes.json")
        if f.exists() and classes.exists():
            meta = pq.ParquetFile(f).metadata
            out.append(
                {
                    "dataset": d,
                    "n_train": meta.num_rows,
                    "n_features": meta.num_columns - 1,  # one column is the target
                    "n_classes": len(json.loads(classes.read_text(encoding="utf-8"))["classes"]),
                }
            )
    return out


def assemble(
    runs_root: Path,
    out_path: Path,
    mode: str,
    budget_s: float,
    systems: list[str],
    dsets: list[str],
    folds: list[int],
    seed: int = 0,
    cpus: int = 1,
    allow_missing: bool = False,
    studies: dict[str, Any] | None = None,
) -> dict[str, Any]:
    runs = collect(runs_root, systems, dsets, folds, seed, allow_missing)
    if not runs:
        raise ValueError("no run records found")
    config = {
        "mode": mode,
        "budget_s": float(budget_s),
        "folds": list(folds),
        "systems": list(systems),
        "datasets": list(dsets),
        "n_cpus": int(cpus),
        "provisional_params": params.load().provisional,
    }
    an, headline = analyses(runs, blockers=claim_blockers(config))
    an.update(studies or {})
    if sizes := dataset_sizes(dsets):
        an["dataset_sizes"] = sizes
    ids = {r["run_id"] for r in runs}
    if again := [r for r in runner.redone(runs_root) if r["run_id"] in ids]:
        an["redone_runs"] = again
    doc = {
        "schema_version": "1",
        "project": "3A-tab",
        "git_sha": git_sha(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hardware(),
        "versions": versions(),
        "dataset_list_sha256": dataset_list_sha(),
        "config": config,
        "runs": runs,
        "analyses": an,
        "headline": headline,
    }
    doc = json.loads(json.dumps(doc, default=to_jsonable))
    validate(doc, "results")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    runner.write_atomic(out_path, json.dumps(doc, indent=2))
    return doc
