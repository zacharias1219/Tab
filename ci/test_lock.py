"""Locked tests (build-loop rule): existing test files may only change in commits whose message starts
with [test-change]. Checks every commit in the range given (default: origin/main..HEAD).

python ci/test_lock.py origin/main..HEAD

Adding a test is free. Changing, renaming, moving or deleting one is not. For a merge commit only what
the merge itself did counts: a file that differs from every parent and that Git would not have
produced on its own."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ci import history  # noqa: E402

DEFAULT_RANGE = "origin/main..HEAD"
MARK = "[test-change]"
LOCKED = "tests/"


def _automatic_merge(repo: Path, parents: list[str]) -> dict[str, str]:
    """The test files as Git merges them without help, leaving out those with a conflict."""
    args = ["merge-tree", "--write-tree", "--name-only", "--no-messages", "-z", *parents]
    try:
        tree, *conflicts = history.git(repo, *args, ok=(0, 1)).split("\0")  # 1: there are conflicts
    except history.HistoryError:
        return {}  # Git cannot tell: then every difference counts
    merged = history.files(repo, tree, LOCKED)
    return {path: entry for path, entry in merged.items() if path not in conflicts}


def changed_tests(repo: Path, commit: str) -> list[str]:
    """Test files that existed before this commit and that it changed, moved or deleted."""
    parents = history.parents(repo, commit)
    before = [history.files(repo, p, LOCKED) for p in parents]
    after = history.files(repo, commit, LOCKED)
    existing = sorted(set().union(*before))
    changed = [f for f in existing if all(after.get(f) != tests.get(f) for tests in before)]
    if changed and len(parents) == 2:
        automatic = _automatic_merge(repo, parents)
        changed = [f for f in changed if f not in automatic or automatic[f] != after.get(f)]
    return changed


def check(repo: Path, rev_range: str) -> tuple[int, list[str]]:
    """(number of commits checked, one message per commit that breaks the rule)"""
    history.require_full(repo)
    todo = history.commits(repo, rev_range)
    problems = []
    for c in todo:
        subject = history.git(repo, "log", "-1", "--format=%s", c).strip()
        changed = [] if subject.startswith(MARK) else changed_tests(repo, c)
        if changed:
            problems.append(
                f"{c[:10]} '{subject}' changed locked tests without {MARK}: {', '.join(changed)}"
            )
    return len(todo), problems


def main(argv: list[str], repo: Path = ROOT) -> int:
    rev_range = argv[0] if argv else DEFAULT_RANGE
    try:
        n, problems = check(repo, rev_range)
    except history.HistoryError as e:
        if argv:
            print(f"FAIL cannot check {rev_range!r}: {e}")
            return 1
        print(f"NOTICE: locked tests not checked, no {DEFAULT_RANGE} here ({e})")
        return 0
    for p in problems:
        print(f"FAIL {p}")
    print(f"test lock {'FAILED' if problems else 'OK'}: {n} commits in {rev_range}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
