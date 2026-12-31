# SPDX-FileCopyrightText: 2025-present Agenta <hello@buildagenta.com>
#
# SPDX-License-Identifier: Apache-2.0
"""Tests for the sandbox's environment report and clock."""

from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pytest

from adk_code_mode_sandbox import (  # type: ignore[import-not-found]
    _entry,
    _repeatable,
)


@dataclass(frozen=True)
class _Distribution:
    name: str
    version: str


def test_ready_frame_maps_import_names_to_distributions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    distributions = [
        _Distribution(name="Provider-Z", version="2.0"),
        _Distribution(name="PyYAML", version="6.0.2"),
        _Distribution(name="Provider-A", version="1.0"),
        _Distribution(name="websockets", version="15.0"),
    ]
    package_distributions = {
        "yaml": ["PyYAML"],
        "shared": ["Provider-Z", "Provider-A"],
        "websockets": ["websockets"],
    }
    monkeypatch.setattr(_entry.importlib.metadata, "distributions", lambda: distributions)
    monkeypatch.setattr(
        _entry.importlib.metadata,
        "packages_distributions",
        lambda: package_distributions,
    )

    frame = _entry.ready_frame()

    assert frame.packages == {
        "shared": {
            "Provider-A": "1.0",
            "Provider-Z": "2.0",
        },
        "yaml": {"PyYAML": "6.0.2"},
    }
    assert list(frame.packages) == ["shared", "yaml"]
    assert list(frame.packages["shared"]) == ["Provider-A", "Provider-Z"]


def test_detects_live_child_process() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert _entry._has_child_processes()
    finally:
        child.terminate()
        child.wait(timeout=5)


def test_linux_child_detection_reads_each_threads_children(tmp_path: Path) -> None:
    first = tmp_path / "1"
    second = tmp_path / "2"
    first.mkdir()
    second.mkdir()
    (first / "children").write_text("")
    (second / "children").write_text("123")

    assert _entry._has_linux_child_processes(str(tmp_path))
    (second / "children").write_text("")
    assert not _entry._has_linux_child_processes(str(tmp_path))
    (first / "children").unlink()
    (second / "children").unlink()
    assert _entry._has_linux_child_processes(str(tmp_path))


def test_the_clock_reads_an_earlier_runs_times_and_then_the_real_one() -> None:
    times = [1_000_000_000, 2_000_000_000]
    before = time.time_ns()
    with _repeatable.repeatable("seed", times):
        assert time.time() == 1
        assert datetime.now(timezone.utc) == datetime.fromtimestamp(2, timezone.utc)
        now = time.time_ns()
    assert before <= now <= time.time_ns()
    assert times == [1_000_000_000, 2_000_000_000, now]


def test_a_block_keeps_a_limited_number_of_times() -> None:
    times: list[int] = []
    with _repeatable.repeatable("seed", times):
        for _ in range(_repeatable.MAX_TIMES + 1):
            time.time()
    assert len(times) == _repeatable.MAX_TIMES
