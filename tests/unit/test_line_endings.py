"""Files that are hashed keep their bytes in a Windows checkout (HF-2)."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True).stdout


@pytest.mark.parametrize("name", ["bench/selected_datasets.json", "prereg/PREREG.md", "ci/x.py"])
def test_windows_checkout_keeps_lf(tmp_path, name):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "core.autocrlf", "true")  # the default of Git for Windows
    if (ROOT / ".gitattributes").exists():
        shutil.copy(ROOT / ".gitattributes", tmp_path)
    f = tmp_path / name
    f.parent.mkdir(parents=True)
    f.write_bytes(b"a\nb\n")
    _git(tmp_path, "add", ".")
    f.unlink()
    _git(tmp_path, "checkout", "--", name)
    assert f.read_bytes() == b"a\nb\n"


def test_binary_files_are_never_converted(tmp_path):
    _git(tmp_path, "init", "-q")
    shutil.copy(ROOT / ".gitattributes", tmp_path)
    for ext in ("png", "npy", "parquet", "zip"):
        out = _git(tmp_path, "check-attr", "text", "--", f"x.{ext}").decode()
        assert out.strip().endswith("unset"), out
