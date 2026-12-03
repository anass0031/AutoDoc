"""Per-user request limits (promptV4 §8 "request limits"): sliding window, in memory.

Limits are per user and per route family; exceeding one returns HTTP 429. In a multi-replica
deployment this would move to Redis; a single API container is used here.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

DEFAULT_LIMITS = {          # requests per minute
    "ask": 12,              # documentary / multimodal questions
    "agent": 6,             # agent runs (may call the VLM, MCP)
    "approval": 20,
    "mcp": 30,
}


class RateLimited(Exception):
    def __init__(self, family: str, limit: int):
        super().__init__(f"trop de requêtes ({limit}/min pour « {family} »), réessayez dans un instant")
        self.family = family
        self.limit = limit


class RateLimiter:
    def __init__(self, limits: dict[str, int] | None = None, window_s: float = 60.0):
        self.limits = {**DEFAULT_LIMITS, **(limits or {})}
        self.window_s = window_s
        self._hits: dict[tuple[str, str], deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, user_id: str, family: str) -> None:
        limit = self.limits.get(family)
        if not limit:
            return
        now = time.monotonic()
        with self._lock:
            q = self._hits[(user_id, family)]
            while q and now - q[0] > self.window_s:
                q.popleft()
            if len(q) >= limit:
                raise RateLimited(family, limit)
            q.append(now)
