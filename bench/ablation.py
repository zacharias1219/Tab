"""Stacking ablation (PREREG section 9): Tab vs Tab without stacking, tier 1, paired."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from bench import assemble as asm
from bench import grid


def run(dsets: list[str], folds: list[int], spec: grid.GridSpec, runs_root: Path) -> dict[str, Any]:
    systems = ["tab", "tab_nostack"]
    grid.run_grid(systems, dsets, folds, spec, runs_root)
    return summarize(asm.collect(runs_root, systems, dsets, folds, spec.seed, allow_missing=False))


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    comp = asm.compare(asm.per_dataset_table(runs), "tab", "tab_nostack")
    word = {
        "win": "helps",
        "loss": "hurts",
        "tie": "makes no detectable difference",
        "insufficient": "has insufficient data",
    }[comp["verdict"]]
    md = comp["mean_diff"]
    stmt = f"Stacking {word}" + (
        f": mean skill difference {md:+.4f} [{comp['ci_low']:+.4f}, {comp['ci_high']:+.4f}]."
        if md is not None
        else "."
    )
    return {
        "statement": stmt + asm.failure_note(runs),
        "comparison": comp,
        "failures": asm.failures(runs),
    }
