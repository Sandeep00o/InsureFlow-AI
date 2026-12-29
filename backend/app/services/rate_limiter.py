"""Bounded in-memory sliding-window rate limiter for single-worker deployment."""

from collections import OrderedDict, deque
import hashlib
import math
import threading
import time
from fastapi import Request


def get_client_ip(request: Request, trust_proxy_headers: bool = False) -> str:
    """Resolve client IP safely, ignoring spoofable X-Forwarded-For unless trusted proxy mode is enabled."""
    if trust_proxy_headers:
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            first = xff.split(",")[0].strip()
            if first:
                return first
        real_ip = request.headers.get("x-real-ip", "").strip()
        if real_ip:
            return real_ip
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class SlidingWindowRateLimiter:
    """Thread-safe bounded LRU sliding-window rate limiter (single-worker in-process).

    Limitations:
    - Counters reset on process restart/redeploy.
    - State is local to one Uvicorn worker process (suitable for Render Free --workers 1;
      multi-worker or multi-replica deployments require an external shared store such as Redis).
    """

    def __init__(self, max_keys: int = 10000) -> None:
        self.max_keys = max(100, int(max_keys))
        self._lock = threading.Lock()
        self._windows: OrderedDict[tuple[str, str], deque[float]] = OrderedDict()
        self._qa_recent: OrderedDict[tuple[str, str], float] = OrderedDict()

    def reset(self) -> None:
        with self._lock:
            self._windows.clear()
            self._qa_recent.clear()

    def check_and_record(
        self,
        bucket: str,
        subject_key: str,
        limit: int,
        window_seconds: int,
    ) -> tuple[bool, int]:
        """Check whether request fits within limit/window; record attempt if allowed."""
        if limit <= 0 or window_seconds <= 0:
            return True, 0

        now = time.monotonic()
        cutoff = now - window_seconds
        cache_key = (bucket, subject_key)

        with self._lock:
            q = self._windows.get(cache_key)
            if q is None:
                while len(self._windows) >= self.max_keys:
                    self._windows.popitem(last=False)
                q = deque()
                self._windows[cache_key] = q
            else:
                self._windows.move_to_end(cache_key)

            while q and q[0] <= cutoff:
                q.popleft()

            if len(q) >= limit:
                retry_after = max(1, math.ceil((q[0] + window_seconds) - now))
                return False, retry_after

            q.append(now)
            return True, 0

    @staticmethod
    def _question_hash(question: str) -> str:
        norm = " ".join((question or "").lower().split())
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]

    def check_duplicate_qa(
        self,
        subject_key: str,
        question: str,
        cooldown_seconds: int,
    ) -> tuple[bool, int]:
        """Reject identical rapid Grounded Q&A retries within cooldown_seconds."""
        if cooldown_seconds <= 0:
            return True, 0
        now = time.monotonic()
        q_key = (subject_key, self._question_hash(question))
        with self._lock:
            last_ts = self._qa_recent.get(q_key)
            if last_ts is not None:
                elapsed = now - last_ts
                if elapsed < cooldown_seconds:
                    return False, max(1, math.ceil(cooldown_seconds - elapsed))
        return True, 0

    def record_duplicate_qa(self, subject_key: str, question: str) -> None:
        now = time.monotonic()
        q_key = (subject_key, self._question_hash(question))
        with self._lock:
            if q_key in self._qa_recent:
                self._qa_recent.move_to_end(q_key)
            else:
                while len(self._qa_recent) >= max(50, self.max_keys // 4):
                    self._qa_recent.popitem(last=False)
            self._qa_recent[q_key] = now


_DEFAULT_LIMITER: SlidingWindowRateLimiter | None = None
_LIMITER_LOCK = threading.Lock()


def get_rate_limiter(max_keys: int = 10000) -> SlidingWindowRateLimiter:
    global _DEFAULT_LIMITER
    with _LIMITER_LOCK:
        if _DEFAULT_LIMITER is None:
            _DEFAULT_LIMITER = SlidingWindowRateLimiter(max_keys=max_keys)
        return _DEFAULT_LIMITER
