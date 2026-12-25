"""The only reader of prereg/tuned_params.json (PREREG section 5)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from bench import paths
from tab.config import ControllerConfig
from tab.leak import DEFAULT_THRESHOLD

REQUIRED = (
    "controller_window",
    "controller_delta",
    "leak_threshold",
    "calibrate",
    "non_inferiority_margin",
)


@dataclass(frozen=True)
class Tuned:
    window: int = ControllerConfig.window
    delta: float = ControllerConfig.delta
    leak_threshold: float = DEFAULT_THRESHOLD
    calibrate: bool = True
    margin: float | None = None
    provisional: bool = True

    def controller(self, enabled: bool = True) -> ControllerConfig:
        return ControllerConfig(window=self.window, delta=self.delta, enabled=enabled)


def load(path: Path | None = None) -> Tuned:
    """Values set on the development pool, or the library defaults marked provisional."""
    path = Path(path or paths.TUNED)
    if not path.exists():
        return Tuned()
    d = json.loads(path.read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED if k not in d]
    if missing:
        raise ValueError(
            f"{path.name} lacks {', '.join(missing)}; rerun `python -m bench.tune_dev`"
        )
    return Tuned(
        window=int(d["controller_window"]),
        delta=float(d["controller_delta"]),
        leak_threshold=float(d["leak_threshold"]),
        calibrate=bool(d["calibrate"]),
        margin=float(d["non_inferiority_margin"]),
        provisional=False,
    )
