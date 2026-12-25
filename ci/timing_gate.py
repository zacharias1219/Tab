"""NFR-4 / NFR-7 timing gates: run a command and fail if it exceeds a limit in seconds.

python ci/timing_gate.py 180 -- python -m pytest -q
"""

from __future__ import annotations

import subprocess
import sys
import time

USAGE = "usage: python ci/timing_gate.py SECONDS -- COMMAND [ARGUMENT ...]"


def main(argv: list[str]) -> int:
    try:
        limit, dashes, *cmd = argv
        limit_s = float(limit)
    except ValueError:
        print(USAGE)
        return 2
    if dashes != "--" or not cmd:
        print(USAGE)
        return 2
    t0 = time.perf_counter()
    rc = subprocess.run(cmd).returncode
    took = time.perf_counter() - t0
    print(f"timing gate: {took:.1f} s (limit {limit_s:.0f} s), exit {rc}")
    if rc != 0:
        return rc
    if took > limit_s:
        print("FAIL: over the time limit")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
