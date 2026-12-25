"""What the ci/ checks ask Git. Every question reads committed objects, never the working tree."""

from __future__ import annotations

import subprocess
from pathlib import Path


class HistoryError(Exception):
    """The history needed for a check is not there. Checks fail on this; they never skip."""


def git(repo: Path, *args: str, ok: tuple[int, ...] = (0,)) -> str:
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True)
    if r.returncode not in ok:
        why = r.stderr.decode("utf-8", "replace").strip().splitlines()
        raise HistoryError(f"git {' '.join(args)}: {why[-1] if why else 'failed'}")
    return r.stdout.decode("utf-8", "replace")


def require_full(repo: Path) -> None:
    """In a shallow clone the oldest commit looks like the first one, so every order check would lie."""
    if git(repo, "rev-parse", "--is-shallow-repository").strip() != "false":
        raise HistoryError(
            "this is a shallow clone; the check needs the full history (git fetch --unshallow)"
        )


def commits(repo: Path, rev_range: str = "HEAD", *paths: str) -> list[str]:
    """Commits in the range, oldest first. With paths: only those that changed one of them, on every
    side branch too, including merges whose result differs from all their parents."""
    args = ["rev-list", "--reverse", "--topo-order", "--full-history", rev_range, "--", *paths]
    return git(repo, *args).split()


def parents(repo: Path, commit: str) -> list[str]:
    return git(repo, "rev-list", "--no-walk", "--parents", commit).split()[1:]


def is_ancestor(repo: Path, a: str, b: str) -> bool:
    """True if commit a comes before b, or is b."""
    r = subprocess.run(["git", "merge-base", "--is-ancestor", a, b], cwd=repo, capture_output=True)
    if r.returncode not in (0, 1):
        raise HistoryError(f"cannot compare commits {a} and {b}")
    return r.returncode == 0


def files(repo: Path, tree: str, folder: str) -> dict[str, str]:
    """Path -> 'mode type object' for each file below the folder in this commit or tree."""
    out = {}
    for line in git(repo, "ls-tree", "-r", "-z", "--full-tree", tree, "--", folder).split("\0"):
        if line:
            entry, path = line.split("\t", 1)
            out[path] = entry
    return out


def read(repo: Path, commit: str, path: str) -> str | None:
    """The file's text in that commit with LF line ends, or None if it is not there."""
    entry = files(repo, commit, path).get(path)
    if entry is None:
        return None
    return git(repo, "cat-file", "blob", entry.split()[2]).replace("\r\n", "\n")


def rewrites(repo: Path, path: str) -> list[tuple[str, str]]:
    """Each (commit, parent) where the parent has the file and the commit has it changed or not at all.
    Merges are compared with every parent, so a merge that drops one side's version is found too."""
    touched = {*commits(repo, "HEAD", path), *git(repo, "rev-list", "--merges", "HEAD").split()}
    out = []
    for c in commits(repo):
        if c not in touched:
            continue
        now = files(repo, c, path).get(path)
        for p in parents(repo, c):
            before = files(repo, p, path).get(path)
            if before is not None and before != now:
                out.append((c, p))
    return out


def label(repo: Path, commit: str) -> str:
    return git(repo, "log", "-1", "--format=%h '%s'", commit).strip()
