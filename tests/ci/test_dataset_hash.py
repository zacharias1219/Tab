"""ci/dataset_hash.py (HF-2): once frozen, the dataset list and its hash never change again."""

import hashlib
import json

import pytest

from ci import dataset_hash
from tests.unit.test_freeze import _complete_list

LIST, SHA, RESULTS = (
    "bench/selected_datasets.json",
    "bench/selected_datasets.sha256",
    "results/full/results.json",
)


def _frozen(**change):
    text = json.dumps({**_complete_list(), "status": "frozen", **change}, indent=2) + "\n"
    return {LIST: text, SHA: hashlib.sha256(text.encode()).hexdigest() + "\n"}


def _results(files):
    return {RESULTS: json.dumps({"dataset_list_sha256": files[SHA].strip()})}


@pytest.fixture
def check(git_repo, capsys):
    git_repo.commit("start", {LIST: json.dumps({**_complete_list(), "status": "unfrozen"})})

    def run():
        code = dataset_hash.main([], git_repo.path)
        return code, capsys.readouterr().out

    return run


def test_not_frozen_yet_is_a_notice(check):
    code, out = check()
    assert code == 0 and "not frozen yet" in out


def test_a_frozen_list_passes_before_and_after_the_commit(git_repo, check):
    git_repo.write(_frozen())
    assert check()[0] == 0
    git_repo.commit("freeze", {})
    git_repo.commit("later work", {"x.py": "\n"})
    code, out = check()
    assert code == 0 and "OK" in out


def test_a_changed_list_fails(git_repo, check):
    git_repo.commit("freeze", _frozen())
    git_repo.write({LIST: _frozen(note="new")[LIST]})
    code, out = check()
    assert code == 1 and "HF-2" in out


def test_status_frozen_without_a_hash_fails(git_repo, check):
    git_repo.commit("half a freeze", {LIST: _frozen()[LIST]})
    assert check()[0] == 1


def test_changing_list_and_hash_together_fails(git_repo, check):
    git_repo.commit("freeze", _frozen())
    git_repo.commit("swap a dataset", _frozen(note="new"))
    code, out = check()
    assert code == 1 and "changed after the freeze" in out and "swap a dataset" in out


def test_changing_list_and_hash_together_fails_before_it_is_committed(git_repo, check):
    git_repo.commit("freeze", _frozen())
    git_repo.write(_frozen(note="new"))
    assert check()[0] == 1


def test_changing_both_and_back_fails(git_repo, check):
    git_repo.commit("freeze", _frozen())
    git_repo.commit("try another list", _frozen(note="new"))
    git_repo.commit("back again", _frozen())
    assert check()[0] == 1


def test_unfreezing_fails(git_repo, check):
    git_repo.commit("freeze", _frozen())
    git_repo.commit("unfreeze", {LIST: json.dumps(_complete_list()), SHA: None})
    code, out = check()
    assert code == 1 and "deleted after the freeze" in out


def test_unfreezing_fails_before_it_is_committed(git_repo, check):
    git_repo.commit("freeze", _frozen())
    git_repo.write({LIST: json.dumps(_complete_list()), SHA: None})
    assert check()[0] == 1


def test_a_merge_cannot_bring_in_a_second_freeze(git_repo, check):
    git_repo.git("checkout", "-qb", "side")
    git_repo.commit("other freeze", _frozen(note="other"))
    git_repo.git("checkout", "-q", "main")
    git_repo.commit("freeze", _frozen())
    git_repo.git("merge", "-q", "--no-commit", "side", check=False)
    git_repo.commit("Merge side", _frozen())
    assert check()[0] == 1


def test_merging_a_branch_from_before_the_freeze_passes(git_repo, check):
    git_repo.git("checkout", "-qb", "side")
    git_repo.commit("work", {"x.py": "\n"})
    git_repo.git("checkout", "-q", "main")
    git_repo.commit("freeze", _frozen())
    git_repo.git("merge", "-q", "--no-ff", "-m", "Merge side", "side")
    assert check()[0] == 0


def test_a_list_frozen_by_hand_still_has_to_be_complete(git_repo, check):
    git_repo.commit("freeze", _frozen(eligible=[]))
    code, out = check()
    assert code == 1 and "eligible lists 0 task ids" in out


def test_committed_results_must_come_from_the_frozen_list(git_repo, check):
    git_repo.commit("freeze", _frozen())
    git_repo.commit("results", _results(_frozen()))
    assert check()[0] == 0
    git_repo.commit("new results", _results(_frozen(note="other list")))
    code, out = check()
    assert code == 1 and RESULTS in out


def test_committed_results_without_a_freeze_fail(git_repo, check):
    git_repo.commit("results", _results(_frozen()))
    code, out = check()
    assert code == 1 and "not frozen" in out


def test_a_shallow_clone_fails(git_repo, check, tmp_path, capsys):
    git_repo.commit("freeze", _frozen())
    git_repo.git("clone", "-q", "--depth=1", git_repo.path.as_uri(), str(tmp_path / "clone"))
    assert dataset_hash.main([], tmp_path / "clone") == 1
    assert "full history" in capsys.readouterr().out
