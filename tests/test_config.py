"""Behaviour of the application settings."""

import re
from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from rag_tenerife.core import paths
from rag_tenerife.core.config import Settings, get_settings

ENV_EXAMPLE = paths.PROJECT_ROOT / ".env.example"
SECRET = "sk-test-very-secret-1234"
PATH_FIELDS = [
    "pdf_path",
    "processed_dir",
    "qdrant_dir",
    "logs_dir",
    "excluded_images_path",
]
DEFAULTS = {
    "openai_api_key": None,
    "llm_model": "gpt-4.1-mini",
    "embedding_model": "text-embedding-3-small",
    "llm_temperature": 0.2,
    "llm_top_p": 0.8,
    "llm_max_tokens": 800,
    "weather_api_url": "https://api.open-meteo.com/v1/forecast",
    "weather_timeout_s": 5,
    "weather_max_retries": 2,
    "weather_retry_backoff_s": 0.5,
    "weather_max_forecast_days": 15,
    "tool_max_rounds": 3,
    "api_url": None,
    "api_host": "127.0.0.1",
    "api_port": 8000,
    "api_timeout_s": 120,
    "api_ingest_enabled": False,
    "qdrant_url": None,
    "pdf_path": paths.PROJECT_ROOT / "data/raw/TENERIFE.pdf",
    "processed_dir": paths.PROJECT_ROOT / "data/processed",
    "qdrant_dir": paths.PROJECT_ROOT / "data/qdrant",
    "logs_dir": paths.PROJECT_ROOT / "logs",
    "excluded_images_path": (
        paths.PROJECT_ROOT / "data/raw/excluded_images.yaml"
    ),
    "log_level": "INFO",
}


def load(env_file=None):
    """Build the settings from the environment and an optional file."""
    return Settings(_env_file=env_file)


def write_env(tmp_path, content):
    """Write a temporary ``.env`` file and return its path."""
    env_file = tmp_path / "test.env"
    env_file.write_text(content, encoding="utf-8")
    return env_file


# --- Defaults and .env.example --------------------------------------------


def test_defaults_match_the_contract():
    assert load().model_dump() == DEFAULTS


def test_there_is_one_field_per_variable_in_env_example():
    text = ENV_EXAMPLE.read_text(encoding="utf-8")
    variables = set(re.findall(r"^(?:# )?([A-Z][A-Z0-9_]*)=", text, re.M))

    assert variables == {name.upper() for name in Settings.model_fields}


def test_env_example_as_env_file_gives_the_defaults():
    assert load(ENV_EXAMPLE).model_dump() == DEFAULTS


@pytest.mark.parametrize("name", ["QDRANT_DIR", "EXCLUDED_IMAGES_PATH"])
def test_commented_path_in_env_example_matches_the_default(name):
    text = ENV_EXAMPLE.read_text(encoding="utf-8")
    value = re.search(rf"^# {name}=(.+)$", text, re.M).group(1).strip()

    assert paths.resolve_path(value) == DEFAULTS[name.lower()]


# --- Sources ---------------------------------------------------------------


def test_values_are_read_from_environment(monkeypatch):
    monkeypatch.setenv("LLM_TEMPERATURE", "1.25")
    monkeypatch.setenv("API_PORT", "9001")
    monkeypatch.setenv("API_INGEST_ENABLED", "true")

    settings = load()

    assert settings.llm_temperature == 1.25
    assert settings.api_port == 9001
    assert settings.api_ingest_enabled is True


def test_values_are_read_from_env_file(tmp_path):
    env_file = write_env(tmp_path, 'LLM_MODEL="other"\nLLM_TOP_P=0.55\n')

    settings = load(env_file)

    assert settings.llm_model == "other"
    assert settings.llm_top_p == 0.55


def test_environment_takes_priority_over_env_file(tmp_path, monkeypatch):
    env_file = write_env(tmp_path, "API_PORT=9001\n")
    monkeypatch.setenv("API_PORT", "9002")

    assert load(env_file).api_port == 9002


def test_unknown_variables_in_env_file_are_ignored(tmp_path):
    env_file = write_env(tmp_path, "SOMETHING_ELSE=1\n")

    assert load(env_file).model_dump() == DEFAULTS


# --- Empty and blank values ------------------------------------------------


@pytest.mark.parametrize("field", sorted(DEFAULTS))
def test_empty_environment_variable_keeps_the_default(monkeypatch, field):
    monkeypatch.setenv(field.upper(), "")

    assert getattr(load(), field) == DEFAULTS[field]


@pytest.mark.parametrize("content", ['{}=""\n', "{}=\n", "{}=''\n"])
def test_env_file_with_every_variable_empty_gives_the_defaults(
    tmp_path, content
):
    text = "".join(content.format(name.upper()) for name in DEFAULTS)

    assert load(write_env(tmp_path, text)).model_dump() == DEFAULTS


def test_empty_environment_variable_does_not_hide_env_file_value(
    tmp_path, monkeypatch
):
    env_file = write_env(tmp_path, "LLM_TEMPERATURE=1.5\n")
    monkeypatch.setenv("LLM_TEMPERATURE", "")

    assert load(env_file).llm_temperature == 1.5


@pytest.mark.parametrize("field", ["openai_api_key", "api_url", "qdrant_url"])
@pytest.mark.parametrize("value", ["", "   ", "\t"])
def test_blank_optional_value_is_none(monkeypatch, field, value):
    monkeypatch.setenv(field.upper(), value)

    assert getattr(load(), field) is None
    assert getattr(Settings(_env_file=None, **{field: value}), field) is None


# --- Limits ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("llm_temperature", 0),
        ("llm_temperature", 2),
        ("llm_top_p", 0),
        ("llm_top_p", 1),
        ("llm_max_tokens", 1),
        ("weather_timeout_s", 0.001),
        ("weather_max_retries", 0),
        ("weather_retry_backoff_s", 0),
        ("weather_max_forecast_days", 0),
        ("weather_max_forecast_days", 15),
        ("tool_max_rounds", 1),
        ("api_port", 1),
        ("api_port", 65535),
        ("api_timeout_s", 0.5),
        ("log_level", "DEBUG"),
        ("log_level", "INFO"),
        ("log_level", "WARNING"),
        ("log_level", "ERROR"),
        ("log_level", "CRITICAL"),
    ],
)
def test_value_on_the_limit_is_accepted(monkeypatch, field, value):
    monkeypatch.setenv(field.upper(), str(value))

    assert getattr(load(), field) == value


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("llm_temperature", "-0.01"),
        ("llm_temperature", "2.01"),
        ("llm_temperature", "nan"),
        ("llm_temperature", "0,5"),
        ("llm_top_p", "-0.01"),
        ("llm_top_p", "1.01"),
        ("llm_max_tokens", "0"),
        ("llm_max_tokens", "-1"),
        ("llm_max_tokens", "800.5"),
        ("weather_timeout_s", "0"),
        ("weather_timeout_s", "-1"),
        ("weather_max_retries", "-1"),
        ("weather_max_retries", "1.5"),
        ("weather_retry_backoff_s", "-0.1"),
        ("weather_max_forecast_days", "-1"),
        ("weather_max_forecast_days", "16"),
        ("tool_max_rounds", "0"),
        ("tool_max_rounds", "1.5"),
        ("api_port", "0"),
        ("api_port", "65536"),
        ("api_timeout_s", "0"),
        ("api_timeout_s", "-0.5"),
        ("api_ingest_enabled", "maybe"),
        ("log_level", "TRACE"),
    ],
)
def test_value_out_of_limits_is_rejected(monkeypatch, field, value):
    monkeypatch.setenv(field.upper(), value)

    with pytest.raises(ValidationError) as error:
        load()

    assert [e["loc"] for e in error.value.errors()] == [(field,)]


# --- API key ---------------------------------------------------------------


def test_missing_api_key_is_none():
    assert load().openai_api_key is None


def test_api_key_is_a_secret_that_can_be_revealed(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)

    key = load().openai_api_key

    assert isinstance(key, SecretStr)
    assert key.get_secret_value() == SECRET


@pytest.mark.parametrize(
    "render",
    [
        repr,
        str,
        lambda s: f"{s}",
        lambda s: str(s.model_dump()),
        lambda s: str(s.model_dump(mode="json")),
        lambda s: s.model_dump_json(),
        lambda s: str(dict(s)),
    ],
    ids=["repr", "str", "format", "dump", "dump_mode_json", "json", "dict"],
)
@pytest.mark.parametrize("source", ["environment", "env_file", "argument"])
def test_api_key_never_appears_in_clear(tmp_path, monkeypatch, render, source):
    if source == "environment":
        monkeypatch.setenv("OPENAI_API_KEY", SECRET)
        settings = load()
    elif source == "env_file":
        settings = load(write_env(tmp_path, f"OPENAI_API_KEY={SECRET}\n"))
    else:
        settings = Settings(_env_file=None, openai_api_key=SECRET)

    assert SECRET not in render(settings)


def test_api_key_is_not_in_the_error_of_another_field(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.setenv("API_PORT", "0")

    with pytest.raises(ValidationError) as error:
        load()

    assert SECRET not in str(error.value)
    assert SECRET not in repr(error.value)


# --- Paths -----------------------------------------------------------------


@pytest.mark.parametrize("field", PATH_FIELDS)
def test_relative_path_hangs_from_project_root(tmp_path, monkeypatch, field):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(field.upper(), "some/place")

    assert getattr(load(), field) == paths.PROJECT_ROOT / "some" / "place"


@pytest.mark.parametrize("field", PATH_FIELDS)
def test_absolute_path_is_kept(tmp_path, monkeypatch, field):
    target = tmp_path / "place"
    monkeypatch.setenv(field.upper(), str(target))

    assert getattr(load(), field) == target


def test_loading_settings_does_not_create_folders(tmp_path, monkeypatch):
    monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("QDRANT_DIR", str(tmp_path / "qdrant"))

    load()

    assert list(tmp_path.iterdir()) == []


def test_path_fields_are_path_objects():
    settings = load()

    assert all(isinstance(getattr(settings, f), Path) for f in PATH_FIELDS)


@pytest.mark.parametrize("field", PATH_FIELDS)
@pytest.mark.parametrize("source", ["environment", "env_file", "argument"])
def test_home_folder_in_a_path_is_expanded(
    tmp_path, monkeypatch, field, source
):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    value = "~/some/place"

    if source == "environment":
        monkeypatch.setenv(field.upper(), value)
        settings = load()
    elif source == "env_file":
        settings = load(write_env(tmp_path, f"{field.upper()}={value}\n"))
    else:
        settings = Settings(_env_file=None, **{field: value})

    assert getattr(settings, field) == home / "some" / "place"


# --- Log level -------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    ["debug", "Info", "wArNiNg", "errOR", "Critical", "cRITICAL"],
)
@pytest.mark.parametrize("source", ["environment", "env_file", "argument"])
def test_log_level_in_any_case_is_stored_in_upper_case(
    tmp_path, monkeypatch, value, source
):
    if source == "environment":
        monkeypatch.setenv("LOG_LEVEL", value)
        settings = load()
    elif source == "env_file":
        settings = load(write_env(tmp_path, f"LOG_LEVEL={value}\n"))
    else:
        settings = Settings(_env_file=None, log_level=value)

    assert settings.log_level == value.upper()


@pytest.mark.parametrize("value", ["trace", "Verbose", "warn", "inf", "10"])
def test_unknown_log_level_in_any_case_is_rejected(monkeypatch, value):
    monkeypatch.setenv("LOG_LEVEL", value)

    with pytest.raises(ValidationError) as error:
        load()

    assert [e["loc"] for e in error.value.errors()] == [("log_level",)]


# --- Cache -----------------------------------------------------------------


def test_get_settings_is_cached(monkeypatch):
    first = get_settings()
    monkeypatch.setenv("API_PORT", "9001")

    assert get_settings() is first
    assert get_settings().api_port == 8000


def test_get_settings_reloads_after_cache_clear(monkeypatch):
    get_settings()
    monkeypatch.setenv("API_PORT", "9001")
    get_settings.cache_clear()

    assert get_settings().api_port == 9001


def test_get_settings_does_not_cache_a_failed_load(monkeypatch):
    monkeypatch.setenv("API_PORT", "0")
    with pytest.raises(ValidationError):
        get_settings()
    monkeypatch.setenv("API_PORT", "9001")

    assert get_settings().api_port == 9001
