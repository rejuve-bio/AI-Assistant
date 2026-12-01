"""Per-request token accumulation, daily MongoDB persistence, and Redis-accelerated quota checks."""

from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import os
import threading
from typing import Any, Dict, Iterator, Optional, Tuple

logger = logging.getLogger(__name__)

_TOKEN_CACHE_TTL_SECONDS = 48 * 3600

# Only increment an existing Redis cache key; on a cold/evicted cache the next
# quota check hydrates the authoritative daily total from MongoDB instead.
_REDIS_INCR_IF_EXISTS_LUA = """
if redis.call('EXISTS', KEYS[1]) == 1 then
    local val = redis.call('INCRBY', KEYS[1], tonumber(ARGV[1]))
    redis.call('EXPIRE', KEYS[1], tonumber(ARGV[2]))
    return val
end
return nil
"""


def utc_today() -> str:
    """Return today's UTC date formatted as YYYY-MM-DD."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def get_daily_token_limit() -> int:
    """Return configured daily token limit per user (0 means unlimited / tracking only)."""
    raw = os.getenv("DAILY_USER_TOKEN_LIMIT", "0")
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        logger.warning(f"Invalid DAILY_USER_TOKEN_LIMIT={raw!r}; treating as 0 (unlimited)")
        return 0


def _sanitize_model_key(provider: Optional[str], model_name: Optional[str]) -> str:
    """Build a MongoDB-safe key for `by_model.<key>` (dots replaced with underscores)."""
    raw_provider = (provider or "unknown").strip() or "unknown"
    raw_model = (model_name or "unknown").strip() or "unknown"
    return f"{raw_provider}:{raw_model}".replace(".", "_").replace("$", "_")


@dataclass
class TokenUsageAccumulator:
    """Thread-safe mutable per-request accumulator stored in a ContextVar."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    by_model: Dict[str, Dict[str, int]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(
        self,
        provider: Optional[str],
        model_name: Optional[str],
        input_tokens: int = 0,
        output_tokens: int = 0,
        total_tokens: Optional[int] = None,
    ) -> None:
        in_tok = max(0, int(input_tokens or 0))
        out_tok = max(0, int(output_tokens or 0))
        tot_tok = max(0, int(total_tokens)) if total_tokens is not None else (in_tok + out_tok)
        if tot_tok == 0 and (in_tok or out_tok):
            tot_tok = in_tok + out_tok

        model_key = _sanitize_model_key(provider, model_name)

        with self._lock:
            self.input_tokens += in_tok
            self.output_tokens += out_tok
            self.total_tokens += tot_tok
            self.llm_calls += 1

            bucket = self.by_model.setdefault(
                model_key,
                {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "llm_calls": 0},
            )
            bucket["input_tokens"] += in_tok
            bucket["output_tokens"] += out_tok
            bucket["total_tokens"] += tot_tok
            bucket["llm_calls"] += 1

    def snapshot(self) -> Dict[str, Any]:
        """Return a thread-safe copy of the accumulated counts."""
        with self._lock:
            return {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.total_tokens,
                "llm_calls": self.llm_calls,
                "by_model": {k: dict(v) for k, v in self.by_model.items()},
            }


_current_tracker: ContextVar[Optional[TokenUsageAccumulator]] = ContextVar(
    "current_token_tracker", default=None
)


def start_token_tracking() -> Tuple[TokenUsageAccumulator, Token]:
    """Activate a fresh TokenUsageAccumulator on the current context."""
    accumulator = TokenUsageAccumulator()
    token = _current_tracker.set(accumulator)
    return accumulator, token


def stop_token_tracking(token: Token) -> None:
    """Restore the previous tracker context."""
    _current_tracker.reset(token)


@contextmanager
def track_tokens() -> Iterator[TokenUsageAccumulator]:
    """Context manager scoping token accumulation to a block or request."""
    accumulator, token = start_token_tracking()
    try:
        yield accumulator
    finally:
        stop_token_tracking(token)


def get_current_tracker() -> Optional[TokenUsageAccumulator]:
    """Return the active request accumulator, if any."""
    return _current_tracker.get()


def record_llm_usage(
    provider: Optional[str],
    model_name: Optional[str],
    input_tokens: int = 0,
    output_tokens: int = 0,
    total_tokens: Optional[int] = None,
) -> None:
    """Record token counts into the active request accumulator (no-op if none)."""
    tracker = _current_tracker.get()
    if tracker is None:
        return
    tracker.add(
        provider=provider,
        model_name=model_name,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )


def _redis_token_key(user_id: str, date_str: str) -> str:
    return f"token_usage:{user_id}:{date_str}"


def check_daily_token_quota(
    user_id: str,
    date_str: Optional[str] = None,
) -> Tuple[bool, int, int]:
    """Check whether `user_id` is within `DAILY_USER_TOKEN_LIMIT`.

    Returns `(allowed, used_tokens, limit)`. When `limit == 0`, immediately
    returns `(True, 0, 0)` with zero I/O overhead. Fails open on store errors.
    """
    limit = get_daily_token_limit()
    if limit <= 0 or not user_id:
        return True, 0, 0

    day = date_str or utc_today()
    key = _redis_token_key(user_id, day)

    try:
        from app.storage.redis import redis_manager

        client = redis_manager.client
        if client is not None:
            cached = client.get(key)
            if cached is not None:
                used = int(cached)
                return used < limit, used, limit
    except Exception as e:
        logger.warning(f"Redis token quota check failed for user={user_id}: {e}")

    try:
        from app.storage.mongo_storage import mongo_db_manager

        daily = mongo_db_manager.get_daily_token_usage(user_id, day)
        used = int(daily.get("total_tokens", 0))
        try:
            from app.storage.redis import redis_manager

            client = redis_manager.client
            if client is not None:
                client.set(key, used, ex=_TOKEN_CACHE_TTL_SECONDS, nx=True)
        except Exception as e:
            logger.debug(f"Failed to seed Redis token cache for user={user_id}: {e}")
        return used < limit, used, limit
    except Exception as e:
        logger.warning(f"MongoDB token quota check failed for user={user_id}: {e}")
        return True, 0, limit


def persist_token_usage(
    user_id: str,
    usage: TokenUsageAccumulator,
    date_str: Optional[str] = None,
) -> None:
    """Persist accumulated request usage to MongoDB and update Redis cache if warm.

    Intended to run as a background task after the response has been sent.
    """
    if not user_id or usage is None:
        return

    snap = usage.snapshot()
    if snap["llm_calls"] == 0 and snap["total_tokens"] == 0:
        return

    day = date_str or utc_today()

    try:
        from app.storage.mongo_storage import mongo_db_manager

        mongo_db_manager.increment_token_usage(
            user_id=user_id,
            input_tokens=snap["input_tokens"],
            output_tokens=snap["output_tokens"],
            total_tokens=snap["total_tokens"],
            llm_calls=snap["llm_calls"],
            by_model=snap["by_model"],
            date_str=day,
        )
    except Exception as e:
        logger.warning(f"Failed to persist token usage to MongoDB for user={user_id}: {e}")

    if snap["total_tokens"] > 0:
        try:
            from app.storage.redis import redis_manager

            client = redis_manager.client
            if client is not None:
                client.eval(
                    _REDIS_INCR_IF_EXISTS_LUA,
                    1,
                    _redis_token_key(user_id, day),
                    snap["total_tokens"],
                    _TOKEN_CACHE_TTL_SECONDS,
                )
        except Exception as e:
            logger.debug(f"Failed to update Redis token cache for user={user_id}: {e}")

