"""HF-6: plan first, then tuned parameters, then results, and none of them quietly changed later.

Checked in the whole Git history (docs: prereg/PREREG.md, header and section 5):
- every commit with a result (results/full, results/studies) comes after the commits that added
  prereg/PREREG.md and prereg/tuned_params.json;
- prereg/tuned_params.json never changes once a result exists;
- prereg/PREREG.md only gains dated entries under "## Amendments";
- a published results.json is only replaced by a later run, or by an earlier published version."""

from __future__ import annotations

import datetime
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ci import history  # noqa: E402

PLAN = "prereg/PREREG.md"
TUNED = "prereg/tuned_params.json"
RESULT_FOLDERS = ("results/full", "results/studies")
RESULTS = "results/full/results.json"
AMENDMENTS = "## Amendments"
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


# --------------------------------------------------------------------------------------------
def _starts_entry(line: str) -> bool:
    if line[:1].isspace():
        return False
    for d in DATE.findall(line):
        try:
            datetime.date.fromisoformat(d)
            return True
        except ValueError:
            continue
    return False


def _parse_plan(text: str) -> tuple[list[str], str, list[str]]:
    """(lines up to and including the Amendments heading, undated text below it, dated entries).
    An entry starts at a line with an ISO date that is not indented, such as `### 2026-12-01 Title`."""
    lines = [line.rstrip() for line in text.rstrip().split("\n")]
    cut = lines.index(AMENDMENTS) + 1 if AMENDMENTS in lines else len(lines)
    blocks: list[list[str]] = [[]]
    for line in lines[cut:]:
        if _starts_entry(line):
            blocks.append([])
        blocks[-1].append(line)
    undated, *entries = ["\n".join(b).strip() for b in blocks]
    return lines[:cut], undated, entries


def _kept_in_order(old: list[str], new: list[str]) -> bool:
    rest = iter(new)
    return all(entry in rest for entry in old)


def plan_change_problem(old: str, new: str | None) -> str | None:
    """Why this change to the plan is not an amendment, or None if it is one."""
    if new is None:
        return "was deleted"
    old_plan, old_undated, old_entries = _parse_plan(old)
    plan, undated, entries = _parse_plan(new)
    if plan != old_plan:
        return f"changed in the text above '{AMENDMENTS}'"
    if any(re.match(r"#{1,2}\s", line) for e in [undated, *entries] for line in e.split("\n")):
        return f"gained a new section below '{AMENDMENTS}'"
    if undated not in ("", "(none)", old_undated):
        return (
            "gained an amendment that does not start with an ISO date, like '### 2026-12-01 Title'"
        )
    if not _kept_in_order(old_entries, entries):
        return "changed or lost an existing amendment (add a new dated entry instead)"
    return None


def plan_problems(repo: Path) -> list[str]:
    if not history.commits(repo, "HEAD", PLAN):
        return [f"{PLAN} was never committed"]
    out = []
    for commit, parent in history.rewrites(repo, PLAN):
        before = history.read(repo, parent, PLAN) or ""
        why = plan_change_problem(before, history.read(repo, commit, PLAN))
        if why:
            out.append(f"{PLAN} {why} in {history.label(repo, commit)}")
    return list(dict.fromkeys(out))


# --------------------------------------------------------------------------------------------
def order_problems(repo: Path, results: list[str]) -> list[str]:
    out = []
    for r in results:
        before = history.parents(repo, r)
        for needed in (PLAN, TUNED):
            if not before or any(history.read(repo, p, needed) is None for p in before):
                out.append(
                    f"{needed} must be committed before the result in {history.label(repo, r)}"
                )
    return out


def tuning_problems(repo: Path, results: list[str]) -> list[str]:
    def before_every_result(c: str) -> bool:
        return all(c != r and history.is_ancestor(repo, c, r) for r in results)

    late = [c for c in history.commits(repo, "HEAD", TUNED) if not before_every_result(c)]
    # a merge that takes an older version from the other side changes nothing by itself
    late += [
        commit
        for commit, parent in history.rewrites(repo, TUNED)
        if any(history.is_ancestor(repo, r, parent) for r in results)
    ]
    return [
        f"{TUNED} changed after or beside a published result in {history.label(repo, c)}"
        for c in dict.fromkeys(late)
    ]


def replaced_results_problems(repo: Path) -> list[str]:
    versions = {c: history.read(repo, c, RESULTS) for c in history.commits(repo, "HEAD", RESULTS)}
    out = []
    for commit, parent in history.rewrites(repo, RESULTS):
        new, old = history.read(repo, commit, RESULTS), history.read(repo, parent, RESULTS)
        rolled_back = any(
            text == new and c != commit and history.is_ancestor(repo, c, commit)
            for c, text in versions.items()
        )
        if new is None or old is None or rolled_back:
            continue
        times = [str(json.loads(text).get("created_utc") or "") for text in (old, new)]
        if not times[1] > times[0]:
            out.append(
                f"{RESULTS} was edited in {history.label(repo, commit)}: other content, but created_utc "
                f"{times[1] or 'missing'} is not later than {times[0] or 'missing'}"
            )
    return out


def main(argv: list[str], repo: Path = ROOT) -> int:
    results: list[str] = []
    try:
        history.require_full(repo)
        results = history.commits(repo, "HEAD", *RESULT_FOLDERS)
        problems = plan_problems(repo)
        if results:
            problems += order_problems(repo, results)
            problems += tuning_problems(repo, results)
            problems += replaced_results_problems(repo)
    except history.HistoryError as e:
        problems = [str(e)]
    for p in problems:
        print(f"FAIL (HF-6): {p}")
    if problems:
        return 1
    first = history.label(repo, results[0]) if results else "no benchmark results committed yet"
    print(f"OK: {PLAN} only has dated amendments; first result: {first}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
