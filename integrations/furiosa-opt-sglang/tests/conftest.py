import pytest
from integrations.features import FeatureTable


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.getgroup("h3").addoption(
        "--h3",
        action="store_true",
        default=False,
        help="run opt-in SGLang H3 tests; device tests require local weights and four RNGD chips",
    )


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    FeatureTable.load("SGLang").mark(items)
    for item in items:
        if item.get_closest_marker("h3") is not None and not item.config.getoption(
            "h3", default=False
        ):
            item.add_marker(pytest.mark.skip(reason="H3 tests require explicit --h3"))
