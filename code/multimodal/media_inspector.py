"""Multimodal creative inspector for images, carousels, and segmented videos."""

from __future__ import annotations

import base64
import io
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Optional

from PIL import Image

from config import DATASET_DIR
from data.repository import split_media_paths
from multimodal.media_cache import MediaCache, sha256_file


def extract_technical_metadata(full_path: Path) -> dict[str, Any]:
    """Read actual image dimensions/format or video duration/codec/fps via PIL/ffprobe."""
    if not full_path.exists():
        raise FileNotFoundError(f"Media file does not exist: {full_path}")
    ext = full_path.suffix.lower()
    if ext in (".jpg", ".jpeg", ".png", ".webp"):
        with Image.open(full_path) as im:
            return {
                "kind": "image",
                "format": im.format,
                "width": im.size[0],
                "height": im.size[1],
                "mode": im.mode,
                "bytes": full_path.stat().st_size,
            }
    if ext in (".mp4", ".mov", ".webm", ".mkv"):
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(full_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(res.stdout)
        vstreams = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
        astreams = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]
        vs = vstreams[0] if vstreams else {}
        fmt = data.get("format", {})
        return {
            "kind": "video",
            "format": fmt.get("format_name"),
            "video_codec": vs.get("codec_name"),
            "audio_codec": astreams[0].get("codec_name") if astreams else None,
            "width": vs.get("width"),
            "height": vs.get("height"),
            "duration_s": round(float(fmt.get("duration", 0.0)), 3),
            "fps": vs.get("r_frame_rate"),
            "bytes": full_path.stat().st_size,
        }
    return {"kind": "unknown", "bytes": full_path.stat().st_size}


def normalize_crop_top_pct(crop_top_pct: Optional[float]) -> Optional[float]:
    """
    Normalize a top-height crop percentage to (0.0, 100.0]:
    - 0 < val <= 1.0 is interpreted as a fraction and multiplied by 100 (e.g. 0.76 -> 76.0).
    - 1.0 < val <= 100.0 is treated as an existing percentage (e.g. 76.0 -> 76.0).
    - Values <= 0 or > 100 (or non-finite) raise ValueError.
    """
    if crop_top_pct is None:
        return None
    val = float(crop_top_pct)
    if not math.isfinite(val) or val <= 0.0 or val > 100.0:
        raise ValueError(f"Invalid crop_top_pct={crop_top_pct!r}: expected value in (0, 100].")
    if val <= 1.0:
        val *= 100.0
    return round(val, 4)


def encode_image_bytes(full_path: Path, crop_top_pct: Optional[float] = None) -> tuple[bytes, str]:
    """Load an image, optionally applying a top-fraction height crop (e.g., 76%)."""
    norm_pct = normalize_crop_top_pct(crop_top_pct)
    with Image.open(full_path) as im:
        rgb = im.convert("RGB")
        if norm_pct is not None and norm_pct < 100.0:
            new_h = max(1, int(round(rgb.height * (norm_pct / 100.0))))
            rgb = rgb.crop((0, 0, rgb.width, new_h))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
        return buf.getvalue(), "image/jpeg"


def extract_video_keyframes(
    full_path: Path,
    duration_s: float,
    segment_timestamps_s: list[float] | None = None,
    max_frames: int = 8,
) -> list[tuple[float, bytes, str]]:
    """Extract timestamped JPEG keyframes using ffmpeg at segment boundaries and regular intervals."""
    timestamps: list[float] = [0.5]
    if segment_timestamps_s:
        for t in segment_timestamps_s:
            if 0.0 <= t < max(0.2, duration_s - 0.1):
                timestamps.append(round(t, 2))
    # Fill uniform coverage points up to max_frames
    if duration_s > 1.0:
        for frac in (0.15, 0.35, 0.55, 0.75, 0.92):
            timestamps.append(round(min(duration_s - 0.15, max(0.2, duration_s * frac)), 2))
    # Deduplicate timestamps within 0.4s of each other while prioritizing segment points
    unique_ts: list[float] = []
    for t in sorted(set(timestamps)):
        if not unique_ts or (t - unique_ts[-1]) >= 0.45:
            unique_ts.append(t)
    unique_ts = unique_ts[:max_frames]

    frames: list[tuple[float, bytes, str]] = []
    for t in unique_ts:
        res = subprocess.run(
            [
                "ffmpeg",
                "-ss",
                f"{t:.2f}",
                "-i",
                str(full_path),
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "-q:v",
                "3",
                "pipe:1",
            ],
            capture_output=True,
        )
        if res.returncode == 0 and res.stdout:
            frames.append((t, res.stdout, "image/jpeg"))
    return frames


class MediaInspector:
    """Inspects ad images/videos using multimodal LLM and caches by content SHA-256."""

    def __init__(
        self,
        llm_client: Any = None,
        cache: MediaCache | None = None,
        dataset_dir: Path | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.cache = cache or MediaCache()
        self.dataset_dir = dataset_dir or DATASET_DIR

    def inspect_ad_media(
        self,
        ad: dict[str, Any],
        crop_top_pct: Optional[float] = None,
        video_segments: list[dict[str, Any]] | None = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """
        Inspect all visual media for an ad (single image, multiline carousel, or video).
        Never guesses visual content from filenames. Calls multimodal LLM if not cached.
        """
        rel_paths = ad.get("media_paths") or split_media_paths(ad.get("media_path"))
        if not rel_paths:
            return {
                "ad_id": ad["ad_id"],
                "media_type": "text_only",
                "files": [],
                "technical_metadata": [],
                "visual_analysis": {
                    "visual_summary": "Text-only ad with no attached image or video.",
                    "on_screen_text": [],
                    "timestamp_scenes": [],
                    "detected_language": None,
                    "detected_market_signals": [],
                    "detected_incentives_or_offers": [],
                    "crop_impact_notes": None,
                },
                "cached": True,
            }

        full_paths = [self.dataset_dir / rel for rel in rel_paths]
        file_hashes = [sha256_file(p) for p in full_paths]
        tech_meta = [extract_technical_metadata(p) for p in full_paths]

        seg_points_s: list[float] = []
        seg_labels: list[str] = []
        if video_segments:
            for seg in video_segments:
                s_ms = int(seg["segment_start_ms"])
                e_ms = int(seg["segment_end_ms"])
                seg_points_s.extend([s_ms / 1000.0 + 0.25, max(0.2, (s_ms + e_ms) / 2000.0)])
                seg_labels.append(f"{s_ms}-{e_ms}")

        norm_crop_pct = normalize_crop_top_pct(crop_top_pct)
        seg_sig = ",".join(sorted(set(seg_labels)))
        cache_key = MediaCache.make_key(file_hashes, crop_top_pct=norm_crop_pct, segment_signature=seg_sig)
        if use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return {
                    "ad_id": ad["ad_id"],
                    "media_type": self._classify_media_type(tech_meta),
                    "files": rel_paths,
                    "technical_metadata": tech_meta,
                    "visual_analysis": cached,
                    "cached": True,
                }

        if self.llm_client is None:
            raise RuntimeError(
                f"Multimodal LLM client is required to inspect uncached media for {ad['ad_id']} ({rel_paths})"
            )

        # Prepare actual visual payloads (images, cropped images, or video keyframes)
        attachments: list[dict[str, Any]] = []
        if tech_meta[0]["kind"] == "video":
            dur = float(tech_meta[0].get("duration_s") or 10.0)
            keyframes = extract_video_keyframes(full_paths[0], dur, segment_timestamps_s=seg_points_s)
            for ts, raw_bytes, mime in keyframes:
                attachments.append(
                    {
                        "label": f"Video frame at {ts:.2f}s (duration {dur:.2f}s)",
                        "mime_type": mime,
                        "base64_data": base64.b64encode(raw_bytes).decode("ascii"),
                    }
                )
        else:
            for idx, fp in enumerate(full_paths, start=1):
                raw_bytes, mime = encode_image_bytes(fp, crop_top_pct=norm_crop_pct)
                label = f"Image {idx} of {len(full_paths)}"
                if norm_crop_pct is not None:
                    label += f" (cropped to top {norm_crop_pct:.0f}% of height)"
                attachments.append(
                    {
                        "label": label,
                        "mime_type": mime,
                        "base64_data": base64.b64encode(raw_bytes).decode("ascii"),
                    }
                )

        analysis = self.llm_client.inspect_visual_media(
            ad_copy=ad.get("ad_copy") or "",
            cta=ad.get("cta") or "",
            media_type=self._classify_media_type(tech_meta),
            technical_metadata=tech_meta,
            attachments=attachments,
            crop_top_pct=norm_crop_pct,
            video_segments=video_segments or [],
        )
        if use_cache:
            self.cache.put(cache_key, analysis)

        return {
            "ad_id": ad["ad_id"],
            "media_type": self._classify_media_type(tech_meta),
            "files": rel_paths,
            "technical_metadata": tech_meta,
            "visual_analysis": analysis,
            "cached": False,
        }

    @staticmethod
    def _classify_media_type(tech_meta: list[dict[str, Any]]) -> str:
        if len(tech_meta) > 1:
            return "image_carousel"
        if tech_meta and tech_meta[0]["kind"] == "video":
            return "video"
        return "image"

