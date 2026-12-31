# SPDX-FileCopyrightText: 2025-present Agenta <hello@buildagenta.com>
#
# SPDX-License-Identifier: Apache-2.0
"""Give a block the same random values and times whenever it runs.

A block that needs approval runs once with its calls held and again once the person
approves, and the blocks before it are replayed. A call only counts as the one the person
approved if its arguments match, so a random ID or the time in them must not change.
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

_real_sleep = time.sleep
_clock: time_machine.Coordinates


def _sleep(seconds: float) -> None:
    _real_sleep(seconds)
    _clock.shift(seconds)


@contextmanager
def repeatable(seed: str, now: float) -> Iterator[None]:
    """Seed every source of random values, and stop the clock at ``now``.

    Only ``time.sleep`` moves the clock on, so code that waits until a time still ends.
    """
    global _clock
    reads = itertools.count()

    def urandom(size: int) -> bytes:
        return hashlib.shake_256(f"{seed}:{next(reads)}".encode()).digest(size)

    random.seed(seed)
    # `uuid` reads `os.urandom`, and `secrets` reads the name `random` imported it as.
    with (
        time_machine.travel(now, tick=False) as _clock,
        mock.patch.object(os, "urandom", urandom),
        mock.patch.object(random, "_urandom", urandom),
        mock.patch.object(time, "sleep", _sleep),
    ):
        yield


__all__ = ["repeatable"]
