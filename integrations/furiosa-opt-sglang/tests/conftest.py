import pytest
from integrations.features import features


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.getgroup("h3").addoption(
        "--h3",
        action="store_true",
        default=False,
        help="run SGLang H3 tests with a local checkpoint and selected RNGD chips",
    )


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    cells = features("SGLang")
    for item in items:
        for mark in item.iter_markers("feature"):
            support = cells[mark.args[0]]
            if not support.supported:
                item.add_marker(pytest.mark.skip(reason=support.reason))
        if item.get_closest_marker("h3") is not None and not item.config.getoption(
            "h3", default=False
        ):
            item.add_marker(pytest.mark.skip(reason="H3 requires explicit --h3 and local inputs"))
