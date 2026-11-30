"""In-memory request limits that protect the LLM budget of a public demo.

Two sliding windows: per client IP per minute, and for the whole service per
day. In-memory is enough for a single instance; multiple replicas would need a
shared store such as Redis. The OpenRouter key's own credit limit remains the
hard backstop.
"""

import threading
import time
from collections import deque

from fastapi import HTTPException, Request

MINUTE, DAY = 60.0, 86_400.0


class RateLimiter:
    def __init__(self, per_ip_per_minute: int = 10, global_per_day: int = 500, clock=time.monotonic):
        self.per_ip_per_minute = per_ip_per_minute
        self.global_per_day = global_per_day
        self.clock = clock
        self._by_ip: dict[str, deque[float]] = {}
        self._all: deque[float] = deque()
        self._lock = threading.Lock()

    @staticmethod
    def _trim(window: deque[float], now: float, span: float) -> None:
        while window and now - window[0] >= span:
            window.popleft()

    def check(self, ip: str) -> None:
        """Record one request from ``ip`` or raise 429 if a limit is exhausted."""
        now = self.clock()
        with self._lock:
            mine = self._by_ip.setdefault(ip, deque())
            self._trim(mine, now, MINUTE)
            self._trim(self._all, now, DAY)
            if self.global_per_day and len(self._all) >= self.global_per_day:
                raise HTTPException(429, "Daily demo limit reached. Please try again tomorrow.")
            if self.per_ip_per_minute and len(mine) >= self.per_ip_per_minute:
                raise HTTPException(429, "Too many requests. Please wait a minute.",
                                    headers={"Retry-After": str(int(MINUTE - (now - mine[0])) + 1)})
            mine.append(now)
            self._all.append(now)


def client_ip(request: Request) -> str:
    # Behind Cloud Run / a load balancer the socket peer is the proxy; the
    # original client is the first X-Forwarded-For entry.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
