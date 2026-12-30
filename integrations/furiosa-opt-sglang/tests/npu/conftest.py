"""Register explicit local checkpoint setup only for NPU test selections."""

from tests.integrations.checkpoints import pytest_addoption, pytest_configure  # noqa: F401
