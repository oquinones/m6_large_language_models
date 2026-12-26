"""Behaviour of the application exceptions."""

import pytest

from rag_tenerife.core.exceptions import ConfigurationError, RagTenerifeError


def test_base_error_is_an_exception():
    assert issubclass(RagTenerifeError, Exception)


def test_configuration_error_is_caught_as_application_error():
    with pytest.raises(RagTenerifeError, match="missing key"):
        raise ConfigurationError("missing key")
