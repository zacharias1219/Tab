"""HF-2: `python -m bench.cli freeze` locks a complete list, once, with the same bytes on every system."""

import copy
import json
from pathlib import Path

import pytest

from bench import cli, datasets, paths

EXTRA = [{"name": "electricity", "task_id": 219}, {"name": "credit-g", "task_id": 31}]


def _entry(tid):
    return {"name": f"table-{tid}", "task_id": tid}


def _complete_list():
    return {
        "status": "unfrozen",
        "folds": [0, 1, 2, 3, 4],
        "tier1": [_entry(t) for t in range(1000, 1020)],
        "tier2": [_entry(t) for t in range(1020, 1028)],
        "eligible": list(range(1000, 1054)),
        "dev_pool": [],
        "extra": copy.deepcopy(EXTRA),
    }


@pytest.fixture
def freeze(tmp_path, monkeypatch, capsys):
    """Freeze a given list in a temporary folder. Returns (exit code, output, list file, sha file)."""
    sel, sha = tmp_path / "selected_datasets.json", tmp_path / "selected_datasets.sha256"
    monkeypatch.setattr(paths, "SELECTED", sel)
    monkeypatch.setattr(paths, "SELECTED_SHA", sha)

    def go(doc):
        sel.write_bytes(json.dumps(doc).encode())
        code = cli.main(["freeze"])
        return code, capsys.readouterr().out, sel, sha

    return go


def test_a_complete_list_freezes_and_checks(freeze):
    code, out, sel, sha = freeze(_complete_list())
    assert code == 0, out
    assert json.loads(sel.read_text())["status"] == "frozen"
    assert datasets.check_frozen(sel, sha) is True


def test_a_second_freeze_is_refused(freeze):
    _, _, sel, sha = freeze(_complete_list())
    before = sha.read_bytes()
    code, out, _, _ = freeze(_complete_list())
    assert code == 2 and "already frozen" in out
    assert sha.read_bytes() == before


@pytest.fixture
def windows_text_files(monkeypatch):
    """Text files get CRLF unless the writer asks for a newline, as on Windows."""
    real = Path.write_text

    def write_text(self, data, encoding=None, errors=None, newline=None):
        return real(self, data, encoding=encoding, errors=errors, newline="\r\n" if newline is None else newline)

    monkeypatch.setattr(Path, "write_text", write_text)


def test_freezing_on_windows_hashes_the_bytes_git_commits(freeze, windows_text_files):
    code, out, sel, sha = freeze(_complete_list())
    assert code == 0, out
    assert b"\r" not in sel.read_bytes() and b"\r" not in sha.read_bytes()


def _no_eligible(d):
    d["eligible"] = []


def _eligible_twice(d):
    d["eligible"][53] = 1052


def _eligible_not_a_number(d):
    d["eligible"][53] = "1053"


def _tier1_short(d):
    d["tier1"].pop()


def _tier1_twice(d):
    d["tier1"][1] = {"name": "other-name", "task_id": 1000}


def _tiers_overlap(d):
    d["tier2"][0] = {"name": "other-name", "task_id": 1003}


def _tier2_not_eligible(d):
    d["tier2"][0] = _entry(9999)


def _same_name_twice(d):
    d["tier2"][0]["name"] = "Table-1000"  # one folder on Windows


def _name_escapes(d):
    d["tier1"][0]["name"] = "../x"


def _name_missing(d):
    del d["tier1"][0]["name"]


def _task_id_is_text(d):
    d["tier1"][0]["task_id"] = "1000"


def _name_of_a_fixture(d):
    d["tier1"][0]["name"] = "fixture_binary"


def _no_electricity(d):
    d["extra"] = d["extra"][1:]


def _one_name_two_tasks(d):
    d["tier1"][0]["name"] = "credit-g"


def _fold_dropped(d):
    d["folds"] = [0, 1, 2, 3]


@pytest.mark.parametrize(
    ("break_it", "says"),
    [
        (_no_eligible, "eligible lists 0 task ids, need 54"),
        (_eligible_twice, "eligible repeats 1052"),
        (_eligible_not_a_number, "eligible has '1053', which is not a whole number"),
        (_tier1_short, "tier1 lists 19 tasks, need 20"),
        (_tier1_twice, "tier1 repeats task 1000"),
        (_tiers_overlap, "task 1003 is in both tier1 and tier2"),
        (_tier2_not_eligible, "tier2 task 9999 is not in eligible"),
        (_same_name_twice, "the name 'table-1000' is used twice"),
        (_name_escapes, "invalid dataset name: '../x'"),
        (_name_missing, "tier1 entry 1 needs a name and a whole-number task_id"),
        (_task_id_is_text, "tier1 entry 1 needs a name and a whole-number task_id"),
        (_name_of_a_fixture, "'fixture_binary' is the name of a bundled test table"),
        (_no_electricity, "no entry named 'electricity' (the time-aware study loads it)"),
        (_one_name_two_tasks, "the name 'credit-g' stands for tasks 31 and 1000"),
        (_fold_dropped, "folds must be [0, 1, 2, 3, 4]"),
    ],
    ids=lambda v: v.__name__.strip("_") if callable(v) else "",
)
def test_a_wrong_list_is_refused_with_its_reason(freeze, break_it, says):
    doc = _complete_list()
    break_it(doc)
    code, out, sel, sha = freeze(doc)
    assert code == 2
    assert says in out
    assert json.loads(sel.read_text()) == doc and not sha.exists()  # nothing was written


def test_every_problem_is_reported_at_once(freeze):
    doc = _complete_list()
    _no_electricity(doc)
    _tier1_twice(doc)
    _fold_dropped(doc)
    _, out, _, _ = freeze(doc)
    assert "electricity" in out and "repeats task 1000" in out and "folds" in out


def test_preload_reports_a_missing_electricity_entry(monkeypatch):
    monkeypatch.setattr(datasets, "selected_list", lambda: {"tier1": [], "extra": EXTRA[1:]})
    broken = datasets.preload(["fixture_binary", "electricity"])
    assert len(broken) == 1 and "unknown dataset 'electricity'" in broken[0]
