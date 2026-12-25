"""The ci/ scripts as CI and the Makefile start them, and the timing gate (NFR-4, NFR-7)."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ci import timing_gate

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable


@pytest.mark.parametrize("script", ["test_lock.py", "dataset_hash.py", "prereg_order.py"])
def test_each_check_runs_as_a_plain_script_from_any_folder(git_repo, tmp_path, script):
    for f in [*(ROOT / "ci").glob("*.py"), *(ROOT / "bench" / n for n in ("__init__.py", "datasets.py", "paths.py"))]:
        dest = git_repo.path / f.relative_to(ROOT)
        dest.parent.mkdir(exist_ok=True)
        shutil.copy(f, dest)
    files = {"prereg/PREREG.md": "# Plan\n\n## Amendments\n(none)\n", "bench/selected_datasets.json": "{}"}
    git_repo.commit("start", files)
    r = subprocess.run([PY, git_repo.path / "ci" / script], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_the_gate_passes_a_quick_command(capsys):
    assert timing_gate.main(["60", "--", PY, "-c", "pass"]) == 0
    assert "limit 60 s" in capsys.readouterr().out


def test_the_gate_fails_a_slow_command(capsys):
    assert timing_gate.main(["0.01", "--", PY, "-c", "pass"]) == 1
    assert "over the time limit" in capsys.readouterr().out


def test_the_gate_passes_on_the_commands_own_failure():
    assert timing_gate.main(["60", "--", PY, "-c", "raise SystemExit(3)"]) == 3


def test_the_command_may_contain_a_double_dash():
    code = "import sys; raise SystemExit(sys.argv[1:] != ['a', '--', 'b'])"
    assert timing_gate.main(["60", "--", PY, "-c", code, "a", "--", "b"]) == 0


@pytest.mark.parametrize("argv", [[], ["60"], ["60", "--"], ["soon", "--", PY], [PY, "-c", "pass"]])
def test_the_gate_explains_wrong_use(argv, capsys):
    assert timing_gate.main(argv) == 2
    assert "usage" in capsys.readouterr().out
