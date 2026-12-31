"""Register vLLM hooks and fixtures only within this framework's pytest subtree.

Importing a support helper in a test does not register its pytest hooks or fixtures.
This conftest provides that scoped entry point while support stays explicitly importable.
"""

from support import (  # noqa: F401
    flags,
    options,
    platform_env,
    pytest_collection_modifyitems,
    pytest_generate_tests,
    pytest_runtest_protocol,
    pytest_sessionstart,
    reference,
    reference_tag,
    served,
    server,
    serving,
    tokenizer,
)
from support.host import host_engine  # noqa: F401
from support.lora import adapters  # noqa: F401

pytest_plugins = ["tests.integrations.conftest"]
