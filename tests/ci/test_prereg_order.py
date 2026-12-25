"""ci/prereg_order.py (HF-6): plan first, then tuned parameters, then results; the plan only grows by
dated amendments, and tuning is over once a result exists."""

import json

import pytest

from ci import prereg_order

PLAN, TUNED, RESULTS = "prereg/PREREG.md", "prereg/tuned_params.json", "results/full/results.json"
TEXT = "# Plan\n\n## 1. Metric\nSkill.\n\n## Amendments\n(none)\n"
FIRST = "### 2026-12-01 Ceiling\nIt is 90 s now.\n"
SECOND = "### 2026-12-09 Folds\nTen folds.\n"


def _amended(*entries):
    return TEXT.replace("(none)\n", "\n".join(entries))


def _result(when, score=0.5):
    return {RESULTS: json.dumps({"created_utc": when, "score": score})}


@pytest.fixture
def check(git_repo, capsys):
    git_repo.commit("plan", {PLAN: TEXT})

    def run():
        code = prereg_order.main([], git_repo.path)
        return code, capsys.readouterr().out

    return run


@pytest.fixture
def published(git_repo, check):
    """Plan, tuned parameters and a first result, in the right order."""
    git_repo.commit("tune", {TUNED: '{"window": 8}\n'})
    git_repo.commit("results", _result("2026-12-02T10:00:00Z"))
    return check


# --- order ------------------------------------------------------------------------------------
def test_no_results_yet_passes(check):
    assert check()[0] == 0


def test_the_right_order_passes(published):
    code, out = published()
    assert code == 0, out


def test_results_without_tuned_parameters_fail(git_repo, check):
    git_repo.commit("results", _result("2026-12-02T10:00:00Z"))
    code, out = check()
    assert code == 1 and TUNED in out


def test_tuned_parameters_in_the_same_commit_as_the_result_fail(git_repo, check):
    git_repo.commit("all at once", {TUNED: "{}\n", **_result("2026-12-02T10:00:00Z")})
    assert check()[0] == 1


@pytest.mark.parametrize("name", ["results/full/results.json", "results/studies/leak.json"])
def test_a_result_before_the_plan_fails(git_repo, capsys, name):
    git_repo.commit("results", {name: "{}"})
    git_repo.commit("tune", {TUNED: "{}\n"})
    git_repo.commit("plan", {PLAN: TEXT})
    assert prereg_order.main([], git_repo.path) == 1
    assert PLAN in capsys.readouterr().out


def test_no_plan_at_all_fails(git_repo):
    git_repo.commit("start", {"x.py": "\n"})
    assert prereg_order.main([], git_repo.path) == 1


# --- tuned parameters -------------------------------------------------------------------------
def test_tuning_again_before_the_first_result_passes(git_repo, check):
    git_repo.commit("tune", {TUNED: '{"window": 8}\n'})
    git_repo.commit("tune again", {TUNED: '{"window": 6}\n'})
    git_repo.commit("results", _result("2026-12-02T10:00:00Z"))
    assert check()[0] == 0


@pytest.mark.parametrize("content", ['{"window": 4}\n', None], ids=["changed", "deleted"])
def test_touching_tuned_parameters_after_a_result_fails(git_repo, published, content):
    git_repo.commit("tune on the results", {TUNED: content})
    code, out = published()
    assert code == 1 and "tune on the results" in out


def test_changing_tuned_parameters_and_back_fails(git_repo, published):
    git_repo.commit("tune on the results", {TUNED: '{"window": 4}\n'})
    git_repo.commit("back", {TUNED: '{"window": 8}\n'})
    assert published()[0] == 1


def test_tuned_parameters_changed_on_a_branch_and_merged_later_fail(git_repo, check):
    git_repo.commit("tune", {TUNED: '{"window": 8}\n'})
    git_repo.git("checkout", "-qb", "side")
    git_repo.commit("other tuning", {TUNED: '{"window": 4}\n'})
    git_repo.git("checkout", "-q", "main")
    git_repo.commit("results", _result("2026-12-02T10:00:00Z"))
    assert check()[0] == 0
    git_repo.git("merge", "-q", "--no-ff", "-m", "Merge side", "side")
    code, out = check()
    assert code == 1 and "other tuning" in out


# --- the plan ---------------------------------------------------------------------------------
def test_dated_amendments_pass(git_repo, published):
    git_repo.commit("amend", {PLAN: _amended(FIRST)})
    git_repo.commit("amend again", {PLAN: _amended(FIRST, SECOND)})
    code, out = published()
    assert code == 0, out


@pytest.mark.parametrize(
    "entry", ["- 2026-12-01: ceiling 90 s.\n", "**2026-12-01** ceiling\n", "### Amendment 1 (2026-12-01)\nx\n"]
)
def test_the_date_may_be_written_in_the_usual_ways(git_repo, check, entry):
    git_repo.commit("amend", {PLAN: _amended(entry)})
    assert check()[0] == 0


@pytest.mark.parametrize(
    ("text", "says"),
    [
        (TEXT.replace("Skill.", "Accuracy."), "text above"),
        (TEXT.replace("# Plan\n", ""), "text above"),
        (TEXT.replace("## Amendments\n(none)\n", ""), "text above"),
        (None, "deleted"),
        (_amended("We now use 90 s.\n"), "ISO date"),
        (_amended("### 2026-13-45 Ceiling\n90 s.\n"), "ISO date"),
        (_amended(FIRST) + "\n## 12. New section\nMore.\n", "new section"),
    ],
    ids=["edit", "remove", "drop-amendments", "delete", "no-date", "bad-date", "section"],
)
def test_other_changes_to_the_plan_fail(git_repo, check, text, says):
    git_repo.commit("rewrite the plan", {PLAN: text})
    code, out = check()
    assert code == 1 and "rewrite the plan" in out and says in out


@pytest.mark.parametrize(
    "text",
    [TEXT, _amended(SECOND), _amended(FIRST.replace("90", "60"), SECOND), _amended(FIRST + "And 5 GB.\n")],
    ids=["removed", "replaced", "edited", "added to"],
)
def test_an_existing_amendment_is_final(git_repo, check, text):
    git_repo.commit("amend", {PLAN: _amended(FIRST)})
    git_repo.commit("touch the amendment", {PLAN: text})
    code, out = check()
    assert code == 1 and "existing amendment" in out


def test_a_plan_changed_and_restored_still_fails(git_repo, check):
    git_repo.commit("rewrite the plan", {PLAN: TEXT.replace("Skill.", "Accuracy.")})
    git_repo.commit("restore", {PLAN: TEXT})
    assert check()[0] == 1


def test_amendments_from_two_branches_can_be_merged(git_repo, check):
    git_repo.git("checkout", "-qb", "side")
    git_repo.commit("amend", {PLAN: _amended(SECOND)})
    git_repo.git("checkout", "-q", "main")
    git_repo.commit("amend", {PLAN: _amended(FIRST)})
    git_repo.git("merge", "-q", "--no-commit", "side", check=False)
    git_repo.commit("Merge side", {PLAN: _amended(FIRST, SECOND)})
    code, out = check()
    assert code == 0, out


def test_a_merge_cannot_drop_an_amendment(git_repo, check):
    git_repo.git("checkout", "-qb", "side")
    git_repo.commit("amend", {PLAN: _amended(FIRST)})
    git_repo.git("checkout", "-q", "main")
    git_repo.commit("work", {"x.py": "\n"})
    git_repo.git("merge", "-q", "-s", "ours", "-m", "Merge side", "side")
    assert check()[0] == 1


def test_other_line_ends_are_not_a_change(git_repo, check):
    git_repo.commit("saved on Windows", {PLAN: TEXT.replace("\n", "\r\n")})
    assert check()[0] == 0


# --- results ----------------------------------------------------------------------------------
def test_a_new_run_may_replace_the_results(git_repo, published):
    git_repo.commit("run again", _result("2026-12-03T10:00:00Z", 0.4))
    assert published()[0] == 0


def test_edited_results_fail(git_repo, published):
    git_repo.commit("polish", _result("2026-12-02T10:00:00Z", 0.9))
    code, out = published()
    assert code == 1 and "polish" in out and "edited" in out


def test_going_back_to_an_earlier_version_passes(git_repo, published):
    # docs/RUNBOOK.md: the page is rolled back by reverting the results commit
    git_repo.commit("run again", _result("2026-12-03T10:00:00Z", 0.4))
    git_repo.git("revert", "--no-edit", "HEAD")
    assert published()[0] == 0
    git_repo.git("revert", "--no-edit", "HEAD")
    assert published()[0] == 0


def test_a_shallow_clone_fails(git_repo, published, tmp_path, capsys):
    git_repo.git("clone", "-q", "--depth=1", git_repo.path.as_uri(), str(tmp_path / "clone"))
    assert prereg_order.main([], tmp_path / "clone") == 1
    assert "full history" in capsys.readouterr().out


def test_a_merge_after_the_results_cannot_bring_back_older_parameters(git_repo, check):
    git_repo.commit("tune", {TUNED: '{"window": 8}\n'})
    git_repo.git("branch", "side")
    git_repo.commit("tune again", {TUNED: '{"window": 6}\n'})
    git_repo.commit("results", _result("2026-12-02T10:00:00Z"))
    git_repo.git("checkout", "-q", "side")
    git_repo.commit("work", {"x.py": "\n"})
    git_repo.git("checkout", "-q", "main")
    git_repo.git("merge", "-q", "--no-commit", "side")
    git_repo.commit("Merge side", {TUNED: '{"window": 8}\n'})
    code, out = check()
    assert code == 1 and "Merge side" in out
