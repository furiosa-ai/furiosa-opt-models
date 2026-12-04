import pytest
from integrations.features import FeatureTable


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.getgroup("h3").addoption(
        "--h3",
        action="store_true",
        default=False,
        help="run SGLang H3 tests with a local checkpoint and selected RNGD chips",
    )


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    FeatureTable.load("SGLang").mark(items)
    for item in items:
        if item.get_closest_marker("h3") is not None and not item.config.getoption(
            "h3", default=False
        ):
            item.add_marker(pytest.mark.skip(reason="H3 requires explicit --h3 and local inputs"))
