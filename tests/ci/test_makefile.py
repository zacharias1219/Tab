"""`make ci` runs what the `checks` job runs, and each target is a plain command (native Windows)."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _targets():
    """Target -> (prerequisites, commands) with the variables filled in."""
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    values = dict(re.findall(r"^(\w+) \?=[ \t]*(.*)$", text, flags=re.M))
    text = re.sub(r"\$\((\w+)\)", lambda m: values[m[1]], text)
    out = {}
    for name, needs, body in re.findall(r"^([\w-]+):(.*)\n((?:\t.*\n?)*)", text, flags=re.M):
        out[name] = (needs.split(), [line.strip() for line in body.splitlines()])
    return out


def _commands_of(name):
    targets = _targets()
    needs, commands = targets[name]
    return [c for n in needs for c in _commands_of(n)] + commands


def _checks_job():
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    return text[text.index("  checks:") : text.index("  windows-tests:")]


@pytest.mark.parametrize(
    "step",
    [
        "ruff check .",
        "mypy --strict evalkit",
        "mypy tab",
        "ci/dataset_hash.py",
        "ci/prereg_order.py",
        "ci/test_lock.py",
        "ci/timing_gate.py 180 -- uv run python -m pytest -q",
        "uv export --locked --no-hashes --extra dev",
        "pip-audit -r",
        "bench.cli skeleton",
        "ci/timing_gate.py 900 -- uv run python -m bench.cli repro",
        "bench.cli verify --results results/smoke/results.json",
    ],
)
def test_make_ci_runs_every_step_of_the_checks_job(step):
    assert step in _checks_job()
    assert any(step in c for c in _commands_of("ci"))


def test_every_target_is_a_plain_command():
    for name, (_, commands) in _targets().items():
        for c in commands:
            assert not re.search(r"&&|\|\||[|<>;`]", c), f"{name}: {c}"
            assert c.startswith(("uv ", "uvx ")), f"{name}: {c}"
