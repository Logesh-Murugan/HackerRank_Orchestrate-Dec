"""Multimodal creative inspector (1 cached Gemini Flash Lite call per unique media file)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.llm_client import call_gemini_json
from core.loader import Dataset, Row
from core.retrieval import get_candidate_ads

DEFAULT_CREATIVE_CACHE = CODE_DIR / "cache" / "creatives.json"


class VideoScene(BaseModel):
    start_mm_ss: str = Field(description="Start timestamp formatted MM:SS")
    end_mm_ss: str = Field(description="End timestamp formatted MM:SS")
    description: str
    on_screen_text: str = Field(default="not visible")
    product_or_demo_cue: str = Field(default="not visible")


class CreativeAnalysis(BaseModel):
    media_type: str = Field(description="'image' or 'video'")
    visible_text: list[str] = Field(default_factory=lambda: ["not visible"])
    product_and_unit_count: str = Field(default="not visible")
    framing: str = Field(default="not visible")
    market_or_store_named: str = Field(default="not visible")
    copy_language: str = Field(default="not visible")
    cta: str = Field(default="not visible")
    scenes: list[VideoScene] = Field(default_factory=list)
    key_visual_details: list[str] = Field(default_factory=list)


SYSTEM_PROMPT = """You are a precise marketing creative analyst inspecting one ad image or video.
Report ONLY what you can actually observe in the media file.
Rules:
1. If a detail is not clearly visible or audible, write "not visible" instead of guessing.
2. List exact on-screen/overlay text in visible_text.
3. Describe the exact product(s), color/variant, and visible unit count in product_and_unit_count.
4. Describe camera framing/angle/crop (e.g., side-profile close-up, front-facing outdoor shot, flat-lay, storefront crop).
5. Note any named market, city, store, or address in market_or_store_named.
6. Identify the language of visible text/audio in copy_language.
7. Record any visible call-to-action button/text in cta.
8. For VIDEO files, provide a chronological scene list with MM:SS timestamps (start_mm_ss, end_mm_ss). For IMAGE files, leave scenes as [].
9. Return valid JSON strictly conforming to the provided schema."""


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _load_cache(cache_path: Path) -> dict[str, Any]:
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def _save_cache(cache_path: Path, data: dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def analyze_media_file(
    dataset_dir: Path,
    media_rel_path: str,
    *,
    model: str | None = None,
    cache_path: Path = DEFAULT_CREATIVE_CACHE,
) -> tuple[CreativeAnalysis, dict[str, Any]]:
    """Inspect a single media asset (or newline-separated carousel images) once and cache."""
    rel_paths = [p.strip() for p in media_rel_path.splitlines() if p.strip()]
    full_paths = [dataset_dir / rp for rp in rel_paths]
    missing = [str(fp) for fp in full_paths if not fp.exists()]
    if not full_paths or missing:
        raise FileNotFoundError(f"Media file(s) not found: {missing or rel_paths}")

    fhash = hashlib.sha256(
        "|".join(_file_sha256(fp) for fp in full_paths).encode("utf-8")
    ).hexdigest()[:16]
    cache_key = f"{media_rel_path}::{fhash}"
    cache = _load_cache(cache_path)
    if cache_key in cache:
        entry = cache[cache_key]
        return CreativeAnalysis.model_validate(entry["analysis"]), {**entry.get("meta", {}), "cache_hit": True}

    is_video = any(fp.suffix.lower() == ".mp4" for fp in full_paths)
    user_prompt = (
        f"Inspect this {'video' if is_video else 'image'} ad asset: {media_rel_path}. "
        f"Extract all requested fields. Say 'not visible' instead of guessing."
    )
    resp = call_gemini_json(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        stage="creative_video" if is_video else "creative_image",
        case_id=rel_paths[0],
        model=model,
        temperature=0.0,
        response_schema=CreativeAnalysis.model_json_schema(),
        file_paths=full_paths,
    )
    analysis = CreativeAnalysis.model_validate(resp["parsed"])
    meta = {
        "model": resp["model"],
        "input_tokens": resp["input_tokens"],
        "output_tokens": resp["output_tokens"],
        "total_tokens": resp["total_tokens"],
        "cache_hit": False,
    }
    cache[cache_key] = {"media_path": media_rel_path, "sha256": fhash, "analysis": analysis.model_dump(), "meta": meta}
    _save_cache(cache_path, cache)
    return analysis, meta


def collect_needed_media_paths(ds: Dataset, requests: list[Row]) -> list[str]:
    """Return sorted unique non-empty media_path values actually used by candidate ads in requests."""
    needed: set[str] = set()
    for r in requests:
        for ad in get_candidate_ads(ds, r["case_id"], r["as_of"]):
            mp = (ad.get("media_path") or "").strip()
            if mp:
                needed.add(mp)
    return sorted(needed)


def analyze_needed_media(
    ds: Dataset,
    requests: list[Row],
    *,
    model: str | None = None,
    cache_path: Path = DEFAULT_CREATIVE_CACHE,
) -> dict[str, CreativeAnalysis]:
    """Analyze only the unique media files referenced by candidate ads in `requests`."""
    results: dict[str, CreativeAnalysis] = {}
    for mp in collect_needed_media_paths(ds, requests):
        analysis, _meta = analyze_media_file(ds.root, mp, model=model, cache_path=cache_path)
        results[mp] = analysis
    return results
