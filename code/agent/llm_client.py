"""Zero-dependency Gemini REST client with disk caching, rate limiting, fallback, and JSONL token logging.

Reads GEMINI_API_KEY and MODEL (default: gemini-3.5-flash-lite) from environment or .env.
Never prints, logs, or caches API keys.
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from agent.rate_limiter import DEFAULT_FALLBACK_MODELS, DEFAULT_MAIN_MODEL, get_rate_limiter

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
DEFAULT_CACHE_DIR = CODE_DIR / "cache" / "llm_calls"
DEFAULT_TOKEN_LOG = CODE_DIR / "logs" / "token_usage.jsonl"

# Load repo .env without overriding already-set env vars
load_dotenv(REPO_ROOT / ".env", override=False)

_OFFLINE_MODE = False


class CacheMissError(RuntimeError):
    """Raised in --offline mode when a call is not present in the disk cache."""


def set_offline_mode(enabled: bool) -> None:
    global _OFFLINE_MODE
    _OFFLINE_MODE = bool(enabled)


def is_offline_mode() -> bool:
    return _OFFLINE_MODE


def get_model_name(override: str | None = None) -> str:
    return (override or os.getenv("MODEL") or DEFAULT_MAIN_MODEL).strip()


def _get_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment or .env")
    return key


def _hash_request(
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    response_schema: dict[str, Any] | None,
    file_paths: list[Path] | None,
) -> str:
    h = hashlib.sha256()
    payload = {
        "model": model,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "temperature": temperature,
        "response_schema": response_schema,
    }
    h.update(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    for fp in sorted(file_paths or [], key=lambda p: str(p)):
        h.update(str(fp.name).encode("utf-8"))
        if fp.exists():
            h.update(fp.read_bytes())
    return h.hexdigest()


def _append_token_log(log_path: Path, entry: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _mime_for_path(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    if ext == ".webp":
        return "image/webp"
    if ext == ".mp4":
        return "video/mp4"
    return "application/octet-stream"


def _is_daily_quota_error(err_body: str) -> bool:
    low = err_body.lower()
    return "per day" in low or "per_day" in low or "free_tier_requests" in low


def _single_model_call(
    *,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    stage: str,
    case_id: str | None,
    temperature: float,
    response_schema: dict[str, Any] | None,
    file_paths: list[Path] | None,
    cache_dir: Path,
    token_log: Path,
    max_retries: int,
    timeout_sec: int,
) -> dict[str, Any]:
    cache_key = _hash_request(
        model=model_name,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=temperature,
        response_schema=response_schema,
        file_paths=file_paths,
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{cache_key}.json"

    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        _append_token_log(
            token_log,
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "provider": "google-gemini",
                "model": cached.get("model", model_name),
                "stage": stage,
                "case_id": case_id,
                "cache_key": cache_key,
                "cached": True,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "latency_ms": 0,
            },
        )
        return cached

    if _OFFLINE_MODE:
        raise CacheMissError(f"Offline cache miss for stage={stage} case_id={case_id} model={model_name}")

    limiter = get_rate_limiter()
    if not limiter.has_daily_quota(model_name):
        raise RuntimeError(f"Daily quota reached locally for {model_name}")

    est_tokens = max(1000, (len(system_prompt) + len(user_prompt)) // 3)
    parts: list[dict[str, Any]] = []
    for fp in file_paths or []:
        if fp.exists():
            b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
            parts.append({"inline_data": {"mime_type": _mime_for_path(fp), "data": b64}})
    parts.append({"text": user_prompt})

    gen_config: dict[str, Any] = {
        "temperature": temperature,
        "responseMimeType": "application/json",
    }
    if response_schema is not None:
        gen_config["responseJsonSchema"] = response_schema

    body: dict[str, Any] = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": gen_config,
    }
    data_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")

    api_key = _get_api_key()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"

    last_err: Exception | None = None
    for attempt in range(max_retries):
        limiter.wait_for_slot(model_name, estimated_tokens=est_tokens)
        t0 = time.perf_counter()
        req = urllib.request.Request(
            url,
            data=data_bytes,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )
        try:
            def _do_http() -> str:
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    return resp.read().decode("utf-8")

            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            try:
                fut = pool.submit(_do_http)
                raw_text = fut.result(timeout=timeout_sec)
            except concurrent.futures.TimeoutError as te:
                raise TimeoutError(f"Hard overall API timeout ({timeout_sec}s) exceeded") from te
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

            latency_ms = int((time.perf_counter() - t0) * 1000)
            resp_json = json.loads(raw_text)

            candidates = resp_json.get("candidates") or []
            if not candidates:
                raise RuntimeError(f"Gemini returned no candidates: {resp_json.get('promptFeedback', {})}")
            content_parts = candidates[0].get("content", {}).get("parts", [])
            text_out = "".join(p.get("text", "") for p in content_parts).strip()
            parsed = json.loads(text_out)

            usage = resp_json.get("usageMetadata") or {}
            in_tok = int(usage.get("promptTokenCount") or 0)
            out_tok = int(usage.get("candidatesTokenCount") or 0)
            tot_tok = int(usage.get("totalTokenCount") or (in_tok + out_tok))

            limiter.record_call(model_name, tot_tok)

            result = {
                "cache_key": cache_key,
                "model": resp_json.get("modelVersion") or model_name,
                "stage": stage,
                "case_id": case_id,
                "parsed": parsed,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": tot_tok,
                "latency_ms": latency_ms,
            }
            cache_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            _append_token_log(
                token_log,
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "provider": "google-gemini",
                    "model": result["model"],
                    "stage": stage,
                    "case_id": case_id,
                    "cache_key": cache_key,
                    "cached": False,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "total_tokens": tot_tok,
                    "latency_ms": latency_ms,
                },
            )
            return result
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {e.code} from Gemini ({model_name}): {err_body}")
            if e.code == 429 and _is_daily_quota_error(err_body):
                limiter.mark_exhausted_today(model_name)
                raise last_err
            if e.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(min(2 ** attempt, 16))
                continue
            raise last_err
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
            last_err = e
            if attempt < max_retries - 1:
                time.sleep(min(2 ** attempt, 16))
                continue
            raise
    raise RuntimeError(f"Gemini call failed after {max_retries} retries: {last_err}")


def call_gemini_json(
    *,
    system_prompt: str,
    user_prompt: str,
    stage: str,
    case_id: str | None = None,
    model: str | None = None,
    fallback_models: list[str] | None = None,
    temperature: float = 0.0,
    response_schema: dict[str, Any] | None = None,
    file_paths: list[Path] | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    token_log: Path = DEFAULT_TOKEN_LOG,
    max_retries: int = 5,
    timeout_sec: int = 60,
) -> dict[str, Any]:
    """Call Gemini with automatic fallback across models if daily quota, 429, or 503 is hit."""
    primary = get_model_name(model)
    chain = [primary]
    for fb in (DEFAULT_FALLBACK_MODELS if fallback_models is None else fallback_models):
        if fb and fb not in chain:
            chain.append(fb)

    last_err: Exception | None = None
    for m in chain:
        try:
            return _single_model_call(
                model_name=m,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                stage=stage,
                case_id=case_id,
                temperature=temperature,
                response_schema=response_schema,
                file_paths=file_paths,
                cache_dir=cache_dir,
                token_log=token_log,
                max_retries=max_retries,
                timeout_sec=timeout_sec,
            )
        except CacheMissError as e:
            last_err = e
            continue
        except Exception as e:
            last_err = e
            msg = str(e)
            if any(k in msg for k in ("429", "503", "UNAVAILABLE", "Daily quota", "10054", "timed out", "Timeout", "getaddrinfo", "URLError", "ConnectionReset")):
                continue
            raise
    if isinstance(last_err, CacheMissError):
        raise last_err
    raise RuntimeError(f"All models exhausted/failed ({chain}): {last_err}")
