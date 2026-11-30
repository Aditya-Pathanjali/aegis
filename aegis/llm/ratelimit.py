"""Spaces out model requests so a per-minute quota (such as Gemini's free tier) is not exceeded.

One pacer is shared by every provider in the process, because the quota belongs to the API key,
not to a run: two runs and the verifier's judge calls all draw from the same allowance.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Deque, Optional


class RequestPacer:
    """Allows at most `per_minute` requests in any 60-second window; callers wait for a slot."""

    def __init__(self, per_minute: int, clock=time.monotonic, sleep=time.sleep):
        if per_minute < 1:
            raise ValueError("per_minute must be at least 1")
        self.per_minute = per_minute
        self._clock = clock
        self._sleep = sleep
        self._sent: Deque[float] = deque()
        self._lock = threading.Lock()

    def wait(self) -> float:
        """Blocks until a request may be sent, records it, and returns the seconds waited."""
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                while self._sent and now - self._sent[0] >= 60.0:
                    self._sent.popleft()
                if len(self._sent) < self.per_minute:
                    self._sent.append(now)
                    return waited
                pause = 60.0 - (now - self._sent[0]) + 0.05
            self._sleep(pause)
            waited += pause


_pacer: Optional[RequestPacer] = None
_pacer_lock = threading.Lock()


def pace(per_minute: Optional[int]) -> None:
    """Waits for a request slot when a limit is configured; does nothing otherwise."""
    if not per_minute:
        return
    global _pacer
    with _pacer_lock:
        if _pacer is None or _pacer.per_minute != per_minute:
            _pacer = RequestPacer(per_minute)
        pacer = _pacer
    pacer.wait()
