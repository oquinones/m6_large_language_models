"""Shared fixtures that isolate the tests from the machine they run on."""

import logging
import os

import pytest

# The project root is computed when ``rag_tenerife`` is first imported, so the
# override has to disappear before that import, not inside a fixture.
os.environ.pop("RAG_TENERIFE_ROOT", None)

from rag_tenerife.core.config import Settings, get_settings  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch):
    """Hide the real ``.env`` and system variables, and reset the cache."""
    fields = {name.upper() for name in Settings.model_fields}
    for name in list(os.environ):
        if name.upper() in fields:
            monkeypatch.delenv(name)
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def restored_root_logger():
    """Undo whatever a test does to the root logger."""
    root = logging.getLogger()
    level = root.level
    handlers = list(root.handlers)
    yield
    for handler in list(root.handlers):
        # pytest manages its own capture handlers in each test phase.
        own = type(handler).__module__ == "_pytest.logging"
        if handler not in handlers and not own:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(level)
