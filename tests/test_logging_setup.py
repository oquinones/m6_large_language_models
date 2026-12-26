"""Behaviour of the logging configuration."""

import io
import logging

import pytest

from rag_tenerife.core.logging_setup import LOG_FILE_NAME, setup_logging

LOGGER = logging.getLogger("rag_tenerife.tests")


def log_lines(logs_dir):
    """Return the lines of the log file."""
    return (logs_dir / LOG_FILE_NAME).read_text("utf-8").splitlines()


@pytest.fixture
def foreign_handler():
    """Attach a handler that does not belong to the application."""
    handler = logging.StreamHandler(io.StringIO())
    logging.getLogger().addHandler(handler)
    return handler


def test_record_goes_to_console_and_file(tmp_path, capsys):
    setup_logging("INFO", tmp_path)

    LOGGER.info("hello")

    [line] = log_lines(tmp_path)
    assert line.endswith("INFO [rag_tenerife.tests] hello")
    assert capsys.readouterr().err.count("hello") == 1


def test_missing_log_folder_is_created(tmp_path):
    logs_dir = tmp_path / "a" / "b"

    setup_logging("INFO", str(logs_dir))

    assert (logs_dir / LOG_FILE_NAME).is_file()


def test_log_file_keeps_non_ascii_text(tmp_path):
    setup_logging("INFO", tmp_path)

    LOGGER.info("Güímar, año 1,5 €")

    assert "Güímar, año 1,5 €" in log_lines(tmp_path)[0]


@pytest.mark.parametrize("level", ["WARNING", logging.WARNING])
def test_records_below_the_level_are_discarded(tmp_path, level):
    setup_logging(level, tmp_path)

    LOGGER.info("low")
    LOGGER.warning("high")

    [line] = log_lines(tmp_path)
    assert line.endswith("high")


@pytest.mark.parametrize("calls", [2, 5])
def test_repeated_calls_do_not_duplicate_lines(tmp_path, capsys, calls):
    for _ in range(calls):
        setup_logging("INFO", tmp_path)

    LOGGER.info("once")

    assert len(log_lines(tmp_path)) == 1
    assert capsys.readouterr().err.count("once") == 1


def test_repeated_calls_do_not_accumulate_handlers(tmp_path):
    root = logging.getLogger()
    setup_logging("INFO", tmp_path)
    count = len(root.handlers)

    setup_logging("INFO", tmp_path)

    assert len(root.handlers) == count


def test_second_call_keeps_the_previous_lines_of_the_file(tmp_path):
    setup_logging("INFO", tmp_path)
    LOGGER.info("first")
    setup_logging("INFO", tmp_path)
    LOGGER.info("second")

    first, second = log_lines(tmp_path)
    assert first.endswith("first")
    assert second.endswith("second")


def test_second_call_applies_the_new_level_and_folder(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    setup_logging("ERROR", old)

    setup_logging("DEBUG", new)
    LOGGER.debug("detail")

    assert log_lines(old) == []
    assert len(log_lines(new)) == 1


def test_previous_log_file_is_released(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    setup_logging("INFO", old)

    setup_logging("INFO", new)

    # Windows refuses to delete a file that is still open.
    (old / LOG_FILE_NAME).unlink()


def test_foreign_handlers_are_kept_untouched(tmp_path, foreign_handler):
    formatter = foreign_handler.formatter

    setup_logging("INFO", tmp_path)
    setup_logging("INFO", tmp_path)
    LOGGER.info("shared")

    assert foreign_handler in logging.getLogger().handlers
    assert foreign_handler.formatter is formatter
    assert foreign_handler.stream.getvalue() == "shared\n"


def test_invalid_level_is_rejected_without_adding_handlers(tmp_path):
    before = list(logging.getLogger().handlers)

    with pytest.raises(ValueError):
        setup_logging("TRACE", tmp_path)

    assert logging.getLogger().handlers == before
