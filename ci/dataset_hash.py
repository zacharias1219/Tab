"""HF-2: the dataset list is frozen once, and after that neither the list nor its hash changes.

The hash file may be added to the Git history once. Changing it, deleting it or both files together
fails, and so do published results that were made with another list."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench import datasets  # noqa: E402
from ci import history  # noqa: E402

LIST = "bench/selected_datasets.json"
SHA = "bench/selected_datasets.sha256"
RESULTS = "results/full/results.json"


def history_problems(repo: Path) -> list[str]:
    """What happened to the hash file after the commit that added it."""
    out = []
    for commit, _ in history.rewrites(repo, SHA):
        what = "deleted" if history.read(repo, commit, SHA) is None else "changed"
        out.append(f"{SHA} was {what} after the freeze in {history.label(repo, commit)}")
    return list(dict.fromkeys(out))


def results_problems(repo: Path) -> list[str]:
    results = history.read(repo, "HEAD", RESULTS)
    if results is None:
        return []
    frozen = history.read(repo, "HEAD", SHA)
    if frozen is None:
        return [f"{RESULTS} is committed but the dataset list is not frozen"]
    used = json.loads(results).get("dataset_list_sha256")
    if used != frozen.strip():
        return [f"{RESULTS} was made with dataset list {used}, not the frozen {frozen.strip()}"]
    return []


def file_problems(repo: Path) -> list[str]:
    """The files as they are on disk, so that a mistake is found before it is committed."""
    committed = history.read(repo, "HEAD", SHA)
    on_disk = (repo / SHA).read_text(encoding="utf-8") if (repo / SHA).exists() else None
    if committed is not None and on_disk != committed:
        return [f"{SHA} on disk differs from the committed freeze"]
    selection = datasets.selected_list(repo / LIST)
    if on_disk is None:
        return [f"status is 'frozen' but {SHA} is missing"] * (selection.get("status") == "frozen")
    try:
        datasets.check_frozen(repo / LIST, repo / SHA)
    except ValueError as e:
        return [str(e)]
    return datasets.selection_problems(selection)


def main(argv: list[str], repo: Path = ROOT) -> int:
    try:
        history.require_full(repo)
        problems = history_problems(repo) + results_problems(repo) + file_problems(repo)
    except history.HistoryError as e:
        problems = [str(e)]
    for p in problems:
        print(f"FAIL (HF-2): {p}")
    if problems:
        return 1
    if (repo / SHA).exists():
        print(f"OK: {LIST} matches the frozen hash {(repo / SHA).read_text()[:16]}…")
    else:
        print("NOTICE: dataset list not frozen yet; the full benchmark refuses to run until it is")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
