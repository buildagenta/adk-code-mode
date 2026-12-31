# SPDX-FileCopyrightText: 2025-present Agenta <hello@buildagenta.com>
#
# SPDX-License-Identifier: Apache-2.0
"""Give a block the same random values and times whenever it runs.

A block that needs approval runs once with its calls held and again once the person
approves, and the blocks before it are replayed. A call only counts as the one the person
approved if its arguments match, so a random ID or the time in them must not change.

The clock runs as normal, so code can time itself. What it reads is kept with the block,
and running the block again reads the same times in the same order.
"""

from __future__ import annotations

import hashlib
import itertools
import os
import random
import time
from collections.abc import Iterator
from contextlib import contextmanager
from unittest import mock

import time_machine

# The times are saved in session state while a block waits for approval, so a loop that
# checks the clock can't grow them forever.
MAX_TIMES = 10_000


@contextmanager
def repeatable(seed: str, times: list[int]) -> Iterator[None]:
    """Seed every source of random values, and read ``times`` before the real clock.

    Each time read from the real clock is added to ``times``, up to ``MAX_TIMES``.
    """
    draws = itertools.count()
    reads = itertools.count()

    def urandom(size: int) -> bytes:
        return hashlib.shake_256(f"{seed}:{next(draws)}".encode()).digest(size)

    def time_ns() -> int:
        read = next(reads)
        if read < len(times):
            return times[read]
        now: int = time_machine.escape_hatch.time.time_ns()
        if len(times) < MAX_TIMES:
            times.append(now)
        return now

    random.seed(seed)
    # `uuid` reads `os.urandom`, and `secrets` reads the name `random` imported it as.
    with (
        time_machine.travel(time.time()) as clock,
        mock.patch.object(clock, "time_ns", time_ns),
        mock.patch.object(os, "urandom", urandom),
        mock.patch.object(random, "_urandom", urandom),
    ):
        yield


__all__ = ["MAX_TIMES", "repeatable"]
