"""Register explicit local checkpoint setup only for NPU test selections."""

from integrations.checkpoints import pytest_addoption, pytest_configure  # noqa: F401

pytest_plugins = ("integrations.mooncake_contracts.fixtures",)
