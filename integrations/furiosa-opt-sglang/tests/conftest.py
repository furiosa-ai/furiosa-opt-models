import pytest
from integrations.features import FeatureTable


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.getgroup("model-specific tests").addoption(
        "--h3",
        metavar="PATH",
        help="run opt-in H3 tests with this local FL2VA checkpoint directory",
    )


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    FeatureTable.load("SGLang").mark(items)
    skip = pytest.mark.skip(reason="H3 tests require --h3 PATH")
    for item in items:
        if item.get_closest_marker("local_checkpoint") is not None and not item.config.getoption(
            "h3"
        ):
            item.add_marker(skip)
