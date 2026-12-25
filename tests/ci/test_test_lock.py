"""ci/test_lock.py: existing tests change only in commits marked [test-change]."""

import contextlib
import io

import pytest

from ci import test_lock

BODY = "".join(f"def test_{i}():\n    assert {i} == {i}\n\n\n" for i in range(8))


def _lock(repo, *args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = test_lock.main(list(args), getattr(repo, "path", repo))
    return code, out.getvalue()


@pytest.fixture
def repo(git_repo):
    git_repo.commit("start", {"tests/test_a.py": BODY, "tests/test_b.py": BODY, "src.py": "x = 1\n"})
    git_repo.git("tag", "base")
    return git_repo


def test_new_tests_and_source_changes_are_free(repo):
    repo.commit("add", {"tests/test_new.py": BODY, "src.py": "x = 2\n"})
    assert _lock(repo, "base..HEAD")[0] == 0


def _edit(repo, msg):
    repo.commit(msg, {"tests/test_a.py": BODY.replace("1 == 1", "True")})


def _delete(repo, msg):
    repo.commit(msg, {"tests/test_a.py": None})


def _rename(repo, msg):
    repo.commit(msg, {"tests/test_a.py": None, "tests/renamed.py": BODY})


def _move_out_of_tests(repo, msg):
    repo.commit(msg, {"tests/test_a.py": None, "old/test_a.py": BODY})


@pytest.mark.parametrize("change", [_edit, _delete, _rename, _move_out_of_tests])
def test_a_changed_test_needs_the_mark(repo, change):
    change(repo, "tidy up")
    code, out = _lock(repo, "base..HEAD")
    assert code == 1 and "tests/test_a.py" in out and "tidy up" in out


@pytest.mark.parametrize("change", [_edit, _delete, _rename, _move_out_of_tests])
def test_a_marked_change_passes(repo, change):
    change(repo, "[test-change] it was wrong")
    assert _lock(repo, "base..HEAD")[0] == 0


def test_a_rename_made_by_git_mv_is_seen_whatever_the_users_diff_settings(repo):
    repo.git("config", "diff.renames", "copies")
    repo.git("mv", "tests/test_a.py", "tests/test_z.py")
    repo.git("commit", "-qm", "move")
    assert _lock(repo, "base..HEAD")[0] == 1


def _branches(repo, ours, theirs):
    """Two branches off `base`; leaves HEAD on main with a merge of `side` started, not committed."""
    repo.git("checkout", "-qb", "side", "base")
    repo.commit("[test-change] side", theirs)
    repo.git("checkout", "-q", "main")
    repo.commit("[test-change] main", ours)
    repo.git("merge", "-q", "--no-commit", "--no-ff", "side", check=False)


def test_a_change_hidden_in_a_merge_is_found(repo):
    _branches(repo, {"src.py": "x = 2\n"}, {"other.py": "y = 1\n"})
    repo.commit("Merge side", {"tests/test_b.py": "def test_0():\n    pass\n"})
    code, out = _lock(repo, "base..HEAD")
    assert code == 1 and "tests/test_b.py" in out and "Merge side" in out


def test_a_deletion_hidden_in_a_merge_is_found(repo):
    _branches(repo, {"src.py": "x = 2\n"}, {"other.py": "y = 1\n"})
    repo.commit("Merge side", {"tests/test_b.py": None})
    assert _lock(repo, "base..HEAD")[0] == 1


def test_a_merge_that_only_brings_changes_together_passes(repo):
    # both sides change the same test file in different places: the merged file differs from both
    # parents, but Git made it and nobody can put a mark on the merge commit GitHub creates
    _branches(
        repo,
        {"tests/test_a.py": BODY.replace("0 == 0", "0 == 0.0")},
        {"tests/test_a.py": BODY.replace("7 == 7", "7 == 7.0"), "tests/test_b.py": BODY + "# more\n"},
    )
    repo.git("commit", "-qm", "Merge side")
    code, out = _lock(repo, "base..HEAD")
    assert code == 0, out


def test_a_hand_made_conflict_resolution_needs_the_mark(repo):
    def merge(msg):
        repo.commit(msg, {"tests/test_a.py": BODY.replace("0 == 0", "True")})

    _branches(
        repo,
        {"tests/test_a.py": BODY.replace("0 == 0", "0 == 1")},
        {"tests/test_a.py": BODY.replace("0 == 0", "0 == 2")},
    )
    merge("Merge side")
    assert _lock(repo, "base..HEAD")[0] == 1
    repo.git("commit", "-q", "--amend", "-m", "[test-change] Merge side")
    assert _lock(repo, "base..HEAD")[0] == 0


def test_a_range_that_does_not_exist_fails_when_asked_for(repo):
    code, out = _lock(repo, "origin/gone..HEAD")
    assert code == 1 and "origin/gone..HEAD" in out


def test_the_default_range_may_be_missing(repo):
    code, out = _lock(repo)  # a fresh clone without origin/main
    assert code == 0 and "not checked" in out


def test_a_shallow_clone_fails(repo, tmp_path):
    _edit(repo, "tidy up")
    clone = tmp_path / "clone"
    repo.git("clone", "-q", "--depth=1", repo.path.as_uri(), str(clone))
    code, out = _lock(clone, "HEAD")
    assert code == 1 and "full history" in out


def test_a_test_with_an_accented_name_is_locked_too(repo):
    repo.commit("add", {"tests/test_é.py": BODY})
    repo.commit("tidy up", {"tests/test_é.py": "\n"})
    assert _lock(repo, "base..HEAD")[0] == 1
