"""Behaviour of the project paths."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rag_tenerife.core import paths

# Location of each path relative to the project root.
LAYOUT = {
    "ENV_FILE": ".env",
    "DATA_DIR": "data",
    "RAW_DIR": "data/raw",
    "PROCESSED_DIR": "data/processed",
    "QDRANT_DIR": "data/qdrant",
    "LOGS_DIR": "logs",
    "PDF_PATH": "data/raw/TENERIFE.pdf",
    "EXCLUDED_IMAGES_PATH": "data/raw/excluded_images.yaml",
}


def run_python(code, cwd, root=None, home=None):
    """Run ``code`` in a new interpreter and return the JSON it prints.

    The project root is computed at import time, so each value of
    ``RAG_TENERIFE_ROOT`` needs its own process.
    """
    env = dict(os.environ)
    env.pop("RAG_TENERIFE_ROOT", None)
    if root is not None:
        env["RAG_TENERIFE_ROOT"] = root
    if home is not None:
        env["HOME"] = env["USERPROFILE"] = str(home)
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


def imported_paths(cwd, root=None, home=None):
    """Return the paths seen by a process that has just imported them."""
    names = ["PROJECT_ROOT", *LAYOUT]
    code = (
        "import json\n"
        "from rag_tenerife.core import paths\n"
        f"print(json.dumps({{n: str(getattr(paths, n)) for n in {names}}}))"
    )
    values = run_python(code, cwd, root, home)
    return {name: Path(value) for name, value in values.items()}


def expected_paths(root):
    """Return every path as it should be for the given root."""
    return {"PROJECT_ROOT": root} | {
        name: root / relative for name, relative in LAYOUT.items()
    }


def test_project_root_is_the_folder_with_pyproject():
    assert (paths.PROJECT_ROOT / "pyproject.toml").is_file()


@pytest.mark.parametrize(
    "path",
    [
        paths.ENV_FILE,
        paths.DATA_DIR,
        paths.RAW_DIR,
        paths.PROCESSED_DIR,
        paths.QDRANT_DIR,
        paths.LOGS_DIR,
        paths.PDF_PATH,
        paths.EXCLUDED_IMAGES_PATH,
    ],
)
def test_default_paths_are_absolute_and_inside_the_project(path):
    assert path.is_absolute()
    assert path.is_relative_to(paths.PROJECT_ROOT)


@pytest.mark.parametrize("value", ["data/x.pdf", Path("data/x.pdf")])
def test_resolve_path_anchors_relative_paths_to_the_root(
    tmp_path, monkeypatch, value
):
    monkeypatch.chdir(tmp_path)

    assert paths.resolve_path(value) == paths.PROJECT_ROOT / "data" / "x.pdf"


def test_resolve_path_keeps_absolute_paths(tmp_path):
    assert paths.resolve_path(tmp_path) == tmp_path
    assert paths.resolve_path(str(tmp_path)) == tmp_path


@pytest.mark.parametrize("value", ["~", "~/data/x.pdf"])
def test_resolve_path_expands_the_home_folder(tmp_path, monkeypatch, value):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    expected = tmp_path / value[2:]

    assert paths.resolve_path(value) == expected
    assert paths.resolve_path(Path(value)) == expected


def test_resolve_path_does_not_expand_a_tilde_in_the_middle():
    assert paths.resolve_path("a/~/b") == paths.PROJECT_ROOT / "a" / "~" / "b"


# --- RAG_TENERIFE_ROOT ------------------------------------------------------


@pytest.mark.parametrize("value", [None, "", "   ", "\t\n"])
def test_unset_or_blank_root_variable_keeps_the_source_tree_root(
    tmp_path, value
):
    seen = imported_paths(tmp_path, root=value)

    assert seen == expected_paths(paths.PROJECT_ROOT)


@pytest.mark.parametrize("template", ["{}", "  {}  ", "\t{}\n"])
def test_root_variable_moves_every_default_path(tmp_path, template):
    root = tmp_path.resolve() / "my root"

    seen = imported_paths(tmp_path, root=template.format(root))

    assert seen == expected_paths(root)


@pytest.mark.parametrize(
    ("value", "relative"),
    [(".", "."), ("some/place", "some/place"), ("a/../b", "b")],
)
def test_relative_root_variable_is_made_absolute(tmp_path, value, relative):
    seen = imported_paths(tmp_path, root=value)

    assert seen == expected_paths(tmp_path.resolve() / relative)


@pytest.mark.parametrize("value", ["~", "~/app", "  ~/app  "])
def test_root_variable_expands_the_home_folder(tmp_path, value):
    home = tmp_path.resolve() / "home"

    seen = imported_paths(tmp_path, root=value, home=home)

    assert seen == expected_paths(home / value.strip()[2:])


def test_settings_follow_the_root_variable(tmp_path):
    root = tmp_path.resolve() / "root"
    root.mkdir()
    (root / ".env").write_text(
        "LLM_MODEL=from-root\nLOGS_DIR=my-logs\n", encoding="utf-8"
    )
    code = (
        "import json\n"
        "from rag_tenerife.core.config import Settings\n"
        "print(Settings().model_dump_json())"
    )

    settings = run_python(code, tmp_path, root=str(root))

    assert settings["llm_model"] == "from-root"
    assert Path(settings["logs_dir"]) == root / "my-logs"
    assert Path(settings["pdf_path"]) == root / "data/raw/TENERIFE.pdf"
