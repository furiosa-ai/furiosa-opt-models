import pytest
from integrations.features import features


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("h3")
    group.addoption(
        "--h3",
        action="store_true",
        default=False,
        help="run opt-in SGLang H3 tests; device tests require local weights and four RNGD chips",
    )
    group.addoption(
        "--h3-checkpoint",
        metavar="PATH",
        help="local MiniMax H3 FL2VA checkpoint directory for --h3 device tests",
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
            item.add_marker(pytest.mark.skip(reason="H3 tests require explicit --h3"))
