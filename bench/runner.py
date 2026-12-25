"""The runner (ADR-003): one subprocess per (system, dataset, fold, seed), measured from outside.

The runner, not the system, measures wall-clock (spawn to exit, refit included) and peak RSS
summed over the whole process tree. It validates the files the system wrote, then evalkit scores
them against labels the system never saw.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from functools import cache
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

from bench import datasets, params, paths
from evalkit import metrics as ek_metrics
from evalkit.schema import SchemaError, validate, validate_def
from evalkit.score import score_predictions

SYSTEMS: dict[str, str] = {
    "prior": "bench.systems.prior",
    "logreg": "bench.systems.logreg",
    "hgb_default": "bench.systems.hgb_default",
    "tab": "bench.systems.tab",
    "tab_fixed": "bench.systems.tab_fixed",
    "tab_nostack": "bench.systems.tab_nostack",
    "tab_time": "bench.systems.tab_time",
    "flaml": "bench.systems.flaml",
    "autogluon": "bench.systems.autogluon",
}
TIMEOUT_FACTOR = 1.5
# PREREG section 3: the floors run to completion. The cap only catches a hung process.
FLOORS = {"prior", "logreg", "hgb_default"}
FLOOR_CAP_S = 3600.0
NFR1_FACTOR = 1.10
POLL_S = 0.05
THREAD_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def kill_after_s(system: str, budget_s: float) -> float:
    limit = TIMEOUT_FACTOR * budget_s
    return max(limit, FLOOR_CAP_S) if system in FLOORS else limit


@cache
def _source_sha(files: tuple[Path, ...]) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def setup_sha(system: str, module: str) -> str:
    """Fingerprint of what decides a run's outcome besides the data, seed, ceiling and CPU count:
    the wrapper's code, the libraries, and for Tab its own code and the tuned parameters."""
    spec = find_spec(module)
    files = [paths.ROOT / "bench" / "systems" / "_common.py"]
    if spec is not None and spec.origin:
        files.append(Path(spec.origin))
    parts = []
    is_tab = system == "tab" or system.startswith("tab_")
    if is_tab:
        files += [paths.ROOT / "bench" / "systems" / "tab.py", paths.ROOT / "bench" / "params.py"]
        files += sorted((paths.ROOT / "tab").glob("*.py"))
        parts.append(repr(params.load()))
    elif system in FLOORS:
        files.append(paths.ROOT / "tab" / "preprocess.py")
    libraries = {"flaml": ["flaml"], "autogluon": ["autogluon.tabular"]}.get(system, [])
    for lib in ["numpy", "pandas", "scikit-learn", *libraries]:
        try:
            parts.append(f"{lib} {metadata.version(lib)}")
        except metadata.PackageNotFoundError:
            parts.append(f"{lib} missing")
    text = "\n".join([_source_sha(tuple(files)), *parts])
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass
class Measured:
    returncode: int | None
    wall_s: float
    peak_rss_bytes: int
    status: str  # ok | error | timeout | oom


def _tree_rss(proc: psutil.Process) -> int:
    total = 0
    try:
        procs = [proc, *proc.children(recursive=True)]
    except psutil.Error:
        return 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total


def _kill_tree(proc: psutil.Process) -> None:
    try:
        kids = proc.children(recursive=True)
    except psutil.Error:
        kids = []
    for p in [*kids, proc]:
        try:
            p.kill()
        except psutil.Error:
            pass
    psutil.wait_procs([*kids, proc], timeout=10)


def measure_tree(
    args: list[str],
    timeout_s: float,
    mem_limit_bytes: int | None = None,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
) -> Measured:
    """Spawn `args` (an argument list, never a shell string) and watch its whole process tree."""
    t0 = time.perf_counter()
    popen = subprocess.Popen(args, env=env, cwd=cwd, stdout=stdout, stderr=stderr)  # noqa: S603
    proc = psutil.Process(popen.pid)
    peak = 0
    status = "ok"
    while True:
        rc = popen.poll()
        if rc is not None:
            break
        peak = max(peak, _tree_rss(proc))
        elapsed = time.perf_counter() - t0
        if elapsed > timeout_s:
            _kill_tree(proc)
            status = "timeout"
            break
        if mem_limit_bytes is not None and peak > mem_limit_bytes:
            _kill_tree(proc)
            status = "oom"
            break
        time.sleep(POLL_S)
    popen.wait()
    wall = time.perf_counter() - t0
    rc = popen.returncode
    if status == "ok" and rc != 0:
        status = "error"
    return Measured(rc, wall, peak, status)


def run_dir(runs_root: Path, system: str, dataset: str, fold: int, seed: int) -> Path:
    if not paths.SYSTEM_RE.match(system):
        raise ValueError(f"invalid system name {system!r}")
    paths.check_name(dataset, "dataset")
    return paths.safe_join(Path(runs_root), system, dataset, f"f{int(fold)}_s{int(seed)}")


def build_command(
    system: str,
    registry: dict[str, str],
    split_dir: Path,
    budget_s: float,
    seed: int,
    cpus: int,
    out: Path,
) -> list[str]:
    if not paths.SYSTEM_RE.match(system):
        raise ValueError(f"invalid system name {system!r}")
    if system not in registry:
        raise ValueError(f"system {system!r} not registered")
    return [
        sys.executable,
        "-m",
        registry[system],
        "--split-dir",
        str(split_dir),
        "--budget-s",
        repr(float(budget_s)),
        "--seed",
        str(int(seed)),
        "--cpus",
        str(int(cpus)),
        "--out",
        str(out),
    ]


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tail(path: Path, n: int = 1500) -> str:
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    return text[-n:].strip()


def _validate_outputs(
    rd: Path, system: str, n_test: int, budget_s: float, seed: int
) -> tuple[list[str], dict[str, Any]]:
    meta_path, proba_path = rd / "meta.json", rd / "proba.npy"
    if not meta_path.exists() or not proba_path.exists():
        raise ValueError("system did not write proba.npy and meta.json")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        validate(meta, "predictions_meta")
    except (SchemaError, json.JSONDecodeError) as e:
        raise ValueError(f"invalid meta.json: {e}") from e
    if meta["system"] != system or meta["seed"] != seed or abs(meta["budget_s"] - budget_s) > 1e-9:
        raise ValueError("meta.json does not match the run (system, seed or budget)")
    proba = np.load(proba_path, allow_pickle=False)
    if proba.dtype != np.float64:
        raise ValueError(f"proba dtype {proba.dtype}, expected float64")
    if proba.shape != (n_test, len(meta["classes"])) or meta["n_rows"] != n_test:
        raise ValueError(
            f"proba shape {proba.shape} does not match {n_test} test rows x {len(meta['classes'])} classes"
        )
    try:
        ek_metrics.check_proba(proba, tol=1e-6)
    except ValueError as e:
        raise ValueError(f"invalid probabilities: {e} (rows must sum to 1)") from e
    log: dict[str, Any] = {}
    if (rd / "system_log.json").exists():
        log = json.loads((rd / "system_log.json").read_text(encoding="utf-8"))
        validate(log, "system_log")
    return list(meta["classes"]), log


class SettingsMismatch(ValueError):
    """A finished run on disk was measured with another ceiling, CPU count, code or parameters."""


def write_atomic(path: Path, text: str) -> None:
    """Write then rename, so a crash never leaves half a file under the final name."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _load_record(rd: Path) -> dict[str, Any] | None:
    p = rd / "record.json"
    if not p.exists():
        return None
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
        validate_def(rec, "results", "run")
        return rec
    except Exception:
        return None


def _check_same_setup(rec: dict[str, Any], rd: Path, want: dict[str, Any]) -> None:
    names = {
        "budget_s": "ceiling",
        "n_cpus": "CPU count",
        "setup_sha256": "code or tuned parameters",
    }
    changed = [f"{names[k]}" for k, v in want.items() if rec.get(k) != v]
    if changed:
        raise SettingsMismatch(
            f"{rd} was measured with a different {' and '.join(changed)}. Mixing the two would make "
            "the comparison meaningless: restore the old setup, or start over in another folder "
            "with --runs."
        )


REDONE = "_redone"


def redo(runs_root: Path, system: str, dataset: str, fold: int, seed: int, reason: str) -> Path:
    """Set a finished run aside so that it is measured again, for a cause outside the system (the
    laptop slept, the disk was full). The old run is kept, and results.json lists it with the reason."""
    if not reason.strip():
        raise ValueError("give a reason: it is published with the results")
    rd = run_dir(runs_root, system, dataset, fold, seed)
    rec = json.loads((rd / "record.json").read_text(encoding="utf-8"))
    shelf = Path(runs_root) / REDONE
    shelf.mkdir(exist_ok=True)
    kept = shelf / f"{rec['run_id']}__{len(list(shelf.glob(rec['run_id'] + '__*')))}"
    shutil.move(str(rd), str(kept))
    entry = {k: rec[k] for k in ("run_id", "status", "actual_wall_s")} | {"reason": reason.strip()}
    with (shelf / "log.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry) + "\n")
    return kept


def redone(runs_root: Path) -> list[dict[str, Any]]:
    log = Path(runs_root) / REDONE / "log.jsonl"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]


def score_run(rd: Path, meta_classes: list[str], split: datasets.SplitPaths) -> dict[str, Any]:
    """Score saved probabilities against the withheld labels. Used by the runner and by `verify`."""
    train = pd.read_parquet(Path(split.split_dir) / "train.parquet", columns=[datasets.TARGET])
    return score_predictions(
        np.load(rd / "proba.npy", allow_pickle=False),
        meta_classes,
        datasets.read_labels(split),
        train[datasets.TARGET].astype(str).to_numpy(),
        datasets.read_classes(split),
    )


def run_one(
    system: str,
    dataset: str,
    task_id: int | None,
    fold: int,
    seed: int,
    budget_s: float,
    cpus: int,
    split: datasets.SplitPaths,
    runs_root: Path = paths.RUNS,
    registry: dict[str, str] | None = None,
    mem_limit_gb: float | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    registry = registry or SYSTEMS
    rd = run_dir(runs_root, system, dataset, fold, seed)
    cmd = build_command(system, registry, split.split_dir, budget_s, seed, cpus, rd)
    setup = {
        "budget_s": float(budget_s),
        "n_cpus": int(cpus),
        "setup_sha256": setup_sha(system, registry[system]),
    }
    if resume:
        rec = _load_record(rd)
        if rec is not None:
            _check_same_setup(rec, rd, setup)
            return rec
    if rd.exists():
        shutil.rmtree(rd)  # a partial run without a valid record is redone (ADR-004)
    rd.mkdir(parents=True)
    env = dict(os.environ)
    for v in THREAD_VARS:
        env[v] = str(cpus)
    env["PYTHONPATH"] = os.pathsep.join([str(paths.ROOT), env.get("PYTHONPATH", "")]).rstrip(
        os.pathsep
    )
    limit_s = kill_after_s(system, budget_s)
    with open(rd / "stdout.log", "wb") as out, open(rd / "stderr.log", "wb") as err:
        m = measure_tree(
            cmd,
            timeout_s=limit_s,
            mem_limit_bytes=int(mem_limit_gb * 2**30) if mem_limit_gb else None,
            env=env,
            cwd=paths.ROOT,
            stdout=out,
            stderr=err,
        )
    rec: dict[str, Any] = {
        "run_id": f"{system}__{dataset}__f{fold}__s{seed}",
        "system": system,
        "dataset": dataset,
        "task_id": task_id,
        "fold": int(fold),
        "seed": int(seed),
        **setup,
        "actual_wall_s": max(m.wall_s, 1e-6),
        "peak_rss_gb_tree": m.peak_rss_bytes / 2**30,
        "status": m.status,
        "error": None,
        "exit_code": m.returncode,
        "proba_sha256": None,
        "budget_ratio": max(m.wall_s, 1e-6) / budget_s,
        "within_nfr1": bool(m.wall_s <= NFR1_FACTOR * budget_s),
        "stop_reason": None,
        "n_trials": None,
        "scores": None,
    }
    if m.status == "timeout":
        rec["error"] = (
            f"killed after {limit_s:.1f} s ({limit_s / budget_s:g} x the {budget_s:g} s ceiling)"
        )
    elif m.status == "oom":
        rec["error"] = f"killed: process tree exceeded {mem_limit_gb} GB"
    elif m.status == "error":
        rec["error"] = f"exit code {m.returncode}: {_tail(rd / 'stderr.log')}"
    else:
        try:
            classes, log = _validate_outputs(rd, system, split.n_test, budget_s, seed)
            rec["scores"] = score_run(rd, classes, split)
            rec["proba_sha256"] = file_sha(rd / "proba.npy")
            rec["stop_reason"] = log.get("stop_reason")
            rec["n_trials"] = log.get("n_trials")
        except Exception as e:
            rec["status"] = "error"
            rec["error"] = f"{type(e).__name__}: {e}"[:2000]
            rec["scores"] = None
    write_atomic(rd / "record.json", json.dumps(rec, indent=2))
    return rec
