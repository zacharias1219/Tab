"""Decides what to try next and how long it may take (time mode, US-1).

The plan has to end inside the ceiling with a fitted model, so every trial gets a deadline and the
time to refit the final model is always held back."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from tab.zoo import DEFAULT_ORDER, FAMILIES, default_config, sample_config

SAFETY = 0.88  # fraction of the ceiling the planner aims to finish inside
REFIT_COST = 0.6  # refitting on all rows, relative to a trial's three fold fits
STACK_MAX_BASE = 4
SPARE_FOR_NEW_FAMILY = 0.1  # try an unseen family if this much of the ceiling is still free
# The first trial of a family may take this share of the free time, so that one slow family
# cannot keep the others from being tried. Later trials may use all of it.
FIRST_SHARE = {"logistic": 0.25}
FIRST_SHARE_OTHER = 0.6


@dataclass
class Trial:
    idx: int
    family: str
    params: dict[str, Any]
    status: str = "ok"
    error: str | None = None
    truncated: bool = False
    mean_loss: float = math.inf
    fold_losses: list[float] = field(default_factory=list)
    ci: tuple[float, float] = (math.inf, math.inf)
    wall_s: float = 0.0
    oof: np.ndarray | None = None
    fold_models: list[Any] | None = None

    @property
    def name(self) -> str:
        return f"t{self.idx:03d}_{self.family}"

    @property
    def cfg(self) -> dict[str, Any]:
        return {"family": self.family, "params": self.params}


def ranked(trials: list[Trial]) -> list[Trial]:
    return sorted((t for t in trials if t.status == "ok"), key=lambda t: (t.mean_loss, t.idx))


def best_by_family(trials: list[Trial]) -> list[Trial]:
    """The best finished trial of each family, best first."""
    best: dict[str, Trial] = {}
    for t in ranked(trials):
        best.setdefault(t.family, t)
    return list(best.values())


class Planner:
    def __init__(self, start: float, ceiling_s: float | None, seed: int, stacking: bool):
        self.ceiling_s = ceiling_s
        self.end = math.inf if ceiling_s is None else start + SAFETY * ceiling_s
        self.rng = np.random.RandomState(seed)
        self.stacking = stacking
        self.unit_cost: dict[str, float] = {}

    def next_config(self, i: int, trials: list[Trial]) -> dict[str, Any] | None:
        """The next configuration, or None when nothing useful fits before the ceiling."""
        cfg = (
            default_config(DEFAULT_ORDER[i]) if i < len(DEFAULT_ORDER) else sample_config(self.rng)
        )
        if self.ceiling_s is None or not trials:
            return cfg
        for _ in range(7):
            if self._fits(cfg, trials):
                return cfg
            cfg = sample_config(self.rng)
        return None

    def _free(self, trials: list[Trial]) -> float:
        return self.end - self.finalize_cost(trials) - time.perf_counter()

    def _fits(self, cfg: dict[str, Any], trials: list[Trial]) -> bool:
        free = self._free(trials)
        unit = self.unit_cost.get(cfg["family"])
        if unit is None:  # no measurement yet; the trial's own deadline protects the ceiling
            return free > SPARE_FOR_NEW_FAMILY * (self.ceiling_s or 0.0)
        return free > 1.3 * unit * FAMILIES[cfg["family"]].cost(cfg["params"])

    def deadline(self, cfg: dict[str, Any], trials: list[Trial]) -> float | None:
        if self.ceiling_s is None:
            return None
        share = 1.0
        if cfg["family"] not in self.unit_cost:
            share = FIRST_SHARE.get(cfg["family"], FIRST_SHARE_OTHER)
        return time.perf_counter() + share * max(self._free(trials), 0.0)

    def observe(self, t: Trial) -> None:
        if t.status == "ok":
            unit = t.wall_s / max(FAMILIES[t.family].cost(t.params), 1e-6)
            self.unit_cost[t.family] = max(self.unit_cost.get(t.family, 0.0), unit)

    def finalize_cost(self, trials: list[Trial]) -> float:
        """Seconds to keep for selection and refit. Truncated models are used as they are."""
        members = best_by_family(trials)[: STACK_MAX_BASE if self.stacking else 1]
        if not members:
            return 0.0
        refit = sum(REFIT_COST * t.wall_s for t in members if not t.truncated)
        return refit + 0.02 * (self.ceiling_s or 0.0) + 0.3
