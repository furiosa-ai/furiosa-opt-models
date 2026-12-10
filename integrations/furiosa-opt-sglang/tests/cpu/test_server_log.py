"""SGLang server log diagnostics remain bounded and expose the final failure lines."""

from __future__ import annotations

from pathlib import Path

import pytest
from integrations.sglang_test_support import LOG_TAIL_BYTES, LOG_TAIL_LINES, server_log_tail

pytestmark = pytest.mark.cpu


def test_server_log_tail_keeps_the_final_lines(tmp_path: Path) -> None:
    lines = [f"line-{index}: {'x' * 100}" for index in range(100)]
    path = tmp_path / "server.log"
    path.write_text("\n".join(lines) + "\n")

    tail = server_log_tail(path)

    assert tail.splitlines() == lines[-LOG_TAIL_LINES:]


def test_server_log_tail_is_bounded_by_bytes_and_lines(tmp_path: Path) -> None:
    lines = [f"line-{index}: {'x' * 500}" for index in range(100)]
    path = tmp_path / "server.log"
    path.write_text("\n".join(lines) + "\n")

    tail = server_log_tail(path)

    assert len(tail.encode()) <= LOG_TAIL_BYTES
    assert len(tail.splitlines()) <= LOG_TAIL_LINES
    assert tail.splitlines()[-1] == lines[-1]


def test_server_log_tail_reports_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "missing.log"
    tail = server_log_tail(path)

    assert str(path) in tail
    assert "Could not read server log" in tail
