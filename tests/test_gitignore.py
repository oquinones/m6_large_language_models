"""Which files the project ``.gitignore`` keeps out of the repository."""

import os
import shutil
import subprocess

import pytest

from rag_tenerife.core import paths


def git(*args, cwd):
    """Run git without the configuration of this machine."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    return subprocess.run(  # noqa: S603
        ["git", "-c", f"core.excludesFile={os.devnull}", *args],  # noqa: S607
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
    )


@pytest.fixture(scope="module")
def scratch_repo(tmp_path_factory):
    """Empty repository holding only a copy of the project ``.gitignore``."""
    repo = tmp_path_factory.mktemp("repo")
    template = tmp_path_factory.mktemp("template")
    assert git("init", f"--template={template}", cwd=repo).returncode == 0
    shutil.copy(paths.PROJECT_ROOT / ".gitignore", repo / ".gitignore")
    return repo


def is_ignored(repo, path):
    """Tell whether git ignores ``path``, which does not need to exist."""
    result = git("check-ignore", "--quiet", "--no-index", path, cwd=repo)
    assert result.returncode in (0, 1), result.stderr
    return result.returncode == 0


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".env.local",
        ".env.production",
        ".env.example.local",
        "prod.env",
        "config/.env",
        "config/.env.local",
        "config/prod.env",
        ".streamlit/secrets.toml",
    ],
)
def test_secret_file_is_ignored(scratch_repo, path):
    assert is_ignored(scratch_repo, path)


@pytest.mark.parametrize(
    "path",
    [
        ".env.example",
        "data/raw/TENERIFE.pdf",
        "uv.lock",
    ],
)
def test_versioned_file_is_not_ignored(scratch_repo, path):
    assert not is_ignored(scratch_repo, path)
