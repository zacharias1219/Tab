"""Small throwaway Git repositories for the ci/ scripts. Your own Git settings are not used."""

import subprocess

import pytest


class GitRepo:
    def __init__(self, path):
        self.path = path

    def git(self, *args, check=True):
        r = subprocess.run(
            ["git", *args], cwd=self.path, capture_output=True, text=True, check=check
        )
        return r.stdout.strip()

    def write(self, files):
        for name, content in files.items():
            f = self.path / name
            if content is None:
                f.unlink()
                continue
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(content if isinstance(content, bytes) else content.encode())

    def commit(self, message, files):
        """Write the files (None deletes one) and commit everything, also to finish a merge."""
        self.write(files)
        self.git("add", "-A")
        self.git("commit", "-qm", message)
        return self.git("rev-parse", "HEAD")


@pytest.fixture
def git_repo(tmp_path, monkeypatch):
    empty = tmp_path / "gitconfig"
    empty.touch()
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for var in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):  # set when run from a Git hook
        monkeypatch.delenv(var, raising=False)
    path = tmp_path / "repo"
    path.mkdir()
    repo = GitRepo(path)
    repo.git("init", "-q", "-b", "main")
    repo.git("config", "user.name", "Test")
    repo.git("config", "user.email", "test@example.invalid")
    repo.git("config", "core.autocrlf", "false")
    return repo
