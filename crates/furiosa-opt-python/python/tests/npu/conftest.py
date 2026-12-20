"""Opt-in native binding tests reuse the capture harness and common input setup."""

import pytest
from integrations import checkpoints
from integrations.conftest import pytest_addoption as add_common_options
from integrations.conftest import pytest_collection_modifyitems  # noqa: F401
from integrations.conftest import pytest_configure as configure_groups
from integrations.vllm_test_support import reference  # noqa: F401


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("furiosa")
    if not any("--references" in option.names() for option in group.options):
        add_common_options(parser)
    checkpoints.pytest_addoption(parser)


def pytest_configure(config: pytest.Config) -> None:
    configure_groups(config)
    checkpoints.pytest_configure(config)
