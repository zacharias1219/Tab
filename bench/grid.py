"""Run systems x datasets x folds under one set of rules. Every benchmark arm and study uses this loop,
so the ceiling, CPU count and memory guard cannot differ between them (ADR-003)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bench import datasets, runner


@dataclass(frozen=True)
class GridSpec:
    budget_s: float
    cpus: int
    seed: int = 0
    mem_limit_gb: float | None = None


class GridError(RuntimeError):
    """Some datasets could not be prepared. Every other run finished and is on disk."""


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _describe(r: dict[str, Any]) -> str:
    skill = f"{r['scores']['skill']:.4f}" if r["scores"] else "none"
    return f"{r['system']:12s} {r['dataset']:28s} f{r['fold']}  {r['status']:7s} {r['actual_wall_s']:7.1f}s  skill={skill}"


def run_grid(
    systems: list[str],
    dsets: Iterable[str | datasets.Dataset],
    folds: list[int],
    spec: GridSpec,
    runs_root: Path,
    load: Callable[[str], datasets.Dataset] = datasets.load,
) -> list[dict[str, Any]]:
    """Dataset, then fold, then system, so that systems on one split run close together in time."""
    recs: list[dict[str, Any]] = []
    broken: list[str] = []
    for d in dsets:
        try:
            ds = load(d) if isinstance(d, str) else d
            splits = [datasets.write_split(ds, f) for f in folds]
        except Exception as e:
            broken.append(f"{d if isinstance(d, str) else d.name}: {type(e).__name__}: {e}")
            log(f"SKIPPED {broken[-1]}")
            continue
        for sp in splits:
            for s in systems:
                recs.append(
                    runner.run_one(
                        s,
                        ds.name,
                        ds.task_id,
                        sp.fold,
                        spec.seed,
                        spec.budget_s,
                        spec.cpus,
                        sp,
                        Path(runs_root),
                        mem_limit_gb=spec.mem_limit_gb,
                    )
                )
                log(_describe(recs[-1]))
    if broken:
        raise GridError(
            "no run may be dropped, but these datasets could not be loaded: " + "; ".join(broken)
        )
    return recs


def to_jsonable(o: Any) -> Any:
    """`json.dumps(default=...)` hook for numpy values."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def run_studies(
    studies: dict[str, Callable[[], dict[str, Any]]],
    out_dir: Path,
    fingerprint: str | Callable[[str], str],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Run each study once and save it. A saved study is reused while its inputs (`fingerprint`) are
    unchanged. A callable fingerprint gets the study's name and is taken again once it is done, since
    a study adds runs.
    One failing study never costs the others. Returns (results, errors by name)."""
    current = fingerprint if callable(fingerprint) else lambda name: str(fingerprint)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done: dict[str, Any] = {}
    failed: dict[str, str] = {}
    for name, fn in studies.items():
        f = out_dir / f"{name}.json"
        if f.exists():
            saved = json.loads(f.read_text(encoding="utf-8"))
            if saved.get("fingerprint") == current(name):
                done[name] = saved["result"]
                log(f"study {name}: already done")
                continue
        try:
            log(f"study {name}: started")
            result = fn()
            entry = {"fingerprint": current(name), "result": result}
            text = json.dumps(entry, indent=2, default=to_jsonable, allow_nan=False)
        except Exception as e:
            failed[name] = f"{type(e).__name__}: {e}"
            log(f"study {name}: FAILED {failed[name]}")
            continue
        runner.write_atomic(f, text)
        done[name] = json.loads(text)["result"]
        log(f"study {name}: done")
    return done, failed
