"""Per-model RPM/TPM rate limiter and persistent daily quota counter."""

from __future__ import annotations

import collections
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_QUOTA_FILE = CODE_DIR / "logs" / "daily_quota.json"

# Exact verified model IDs from Gemini list-models endpoint + user's AI Studio free-tier limits
MODEL_LIMITS: dict[str, dict[str, int]] = {
    "gemini-3.5-flash-lite": {"rpd": 500, "rpm": 15, "tpm": 250_000},
    "gemini-3.1-flash-lite": {"rpd": 500, "rpm": 15, "tpm": 250_000},
    "gemini-3.8-flash": {"rpd": 20, "rpm": 5, "tpm": 250_000},
    "gemini-3.6-flash": {"rpd": 20, "rpm": 5, "tpm": 250_000},
    "gemini-3-flash-preview": {"rpd": 20, "rpm": 5, "tpm": 250_000},
    "gemini-4-hydrogen": {"rpd": 20, "rpm": 5, "tpm": 250_000},
}

DEFAULT_MAIN_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODELS = ["gemini-3.1-flash-lite"]


def _today_key() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class RateLimiter:
    """Thread-safe per-model rolling 60s RPM/TPM limiter with disk-persisted daily counter."""

    def __init__(self, quota_file: Path = DEFAULT_QUOTA_FILE) -> None:
        self.quota_file = quota_file
        self._lock = threading.Lock()
        self._req_times: dict[str, collections.deque[float]] = collections.defaultdict(collections.deque)
        self._tok_events: dict[str, collections.deque[tuple[float, int]]] = collections.defaultdict(collections.deque)
        self._daily: dict[str, dict[str, int]] = self._load_daily()

    def _load_daily(self) -> dict[str, dict[str, int]]:
        if self.quota_file.exists():
            try:
                return json.loads(self.quota_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def _save_daily(self) -> None:
        self.quota_file.parent.mkdir(parents=True, exist_ok=True)
        self.quota_file.write_text(json.dumps(self._daily, indent=2, sort_keys=True), encoding="utf-8")

    def get_daily_used(self, model: str) -> int:
        day = _today_key()
        with self._lock:
            return int(self._daily.get(day, {}).get(model, 0))

    def get_rpd_limit(self, model: str) -> int:
        return int(MODEL_LIMITS.get(model, {}).get("rpd", 500))

    def has_daily_quota(self, model: str) -> bool:
        return self.get_daily_used(model) < self.get_rpd_limit(model)

    def mark_exhausted_today(self, model: str) -> None:
        day = _today_key()
        with self._lock:
            self._daily.setdefault(day, {})[model] = max(
                int(self._daily.get(day, {}).get(model, 0)),
                self.get_rpd_limit(model),
            )
            self._save_daily()

    def record_call(self, model: str, total_tokens: int) -> None:
        now = time.monotonic()
        day = _today_key()
        with self._lock:
            self._req_times[model].append(now)
            self._tok_events[model].append((now, max(0, int(total_tokens))))
            day_map = self._daily.setdefault(day, {})
            day_map[model] = int(day_map.get(model, 0)) + 1
            self._save_daily()

    def _prune(self, model: str, now: float) -> None:
        cutoff = now - 60.0
        rt = self._req_times[model]
        while rt and rt[0] <= cutoff:
            rt.popleft()
        te = self._tok_events[model]
        while te and te[0][0] <= cutoff:
            te.popleft()

    def wait_for_slot(self, model: str, estimated_tokens: int = 4000) -> None:
        """Block only as long as needed to respect per-model RPM and TPM limits."""
        limits = MODEL_LIMITS.get(model, {"rpm": 15, "tpm": 250_000})
        rpm = limits["rpm"]
        tpm = limits["tpm"]
        while True:
            sleep_for = 0.0
            with self._lock:
                now = time.monotonic()
                self._prune(model, now)
                rt = self._req_times[model]
                te = self._tok_events[model]
                used_tok = sum(t for _, t in te)

                if len(rt) >= rpm:
                    sleep_for = max(sleep_for, 60.0 - (now - rt[0]) + 0.25)
                if te and used_tok + estimated_tokens > tpm:
                    sleep_for = max(sleep_for, 60.0 - (now - te[0][0]) + 0.25)

                if sleep_for <= 0.0:
                    return
            time.sleep(min(sleep_for, 15.0))

    def snapshot(self) -> dict[str, Any]:
        day = _today_key()
        with self._lock:
            used = dict(self._daily.get(day, {}))
        return {"date_utc": day, "used": used, "limits": MODEL_LIMITS}


_GLOBAL_LIMITER: RateLimiter | None = None


def get_rate_limiter() -> RateLimiter:
    global _GLOBAL_LIMITER
    if _GLOBAL_LIMITER is None:
        _GLOBAL_LIMITER = RateLimiter()
    return _GLOBAL_LIMITER
