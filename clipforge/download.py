"""Video downloader wrapping yt-dlp."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def slugify(text: str, max_len: int = 48) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "clip").lower()).strip("-")
    if not cleaned:
        cleaned = "clip"
    return cleaned[:max_len].rstrip("-")


def download_video(url: str, inbox_dir: Path, ffmpeg_path: str | None = None) -> dict[str, Any]:
    """Download video up to 1080p into inbox_dir and return metadata + path."""
    import shutil
    import yt_dlp

    inbox_dir.mkdir(parents=True, exist_ok=True)
    opts: dict[str, Any] = {
        "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best[height<=1080]/best",
        "merge_output_format": "mp4",
        "outtmpl": str(inbox_dir / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 3,
    }
    if shutil.which("node"):
        opts["js_runtimes"] = {"node": {}}
        opts["remote_components"] = ["ejs:github"]
    if ffmpeg_path and Path(ffmpeg_path).exists():
        opts["ffmpeg_location"] = str(Path(ffmpeg_path).resolve())

    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if info is None:
            raise RuntimeError(f"yt-dlp returned no info for {url}")
        video_id = str(info.get("id") or "video")
        title = str(info.get("title") or video_id)
        uploader = str(info.get("uploader") or info.get("channel") or "Unknown")
        duration = float(info.get("duration") or 0.0)
        expected = Path(ydl.prepare_filename(info))

    # Account for merge_output_format switching extension to .mp4
    mp4_path = expected.with_suffix(".mp4")
    if mp4_path.exists():
        video_path = mp4_path
    elif expected.exists():
        video_path = expected
    else:
        matches = list(inbox_dir.glob(f"{video_id}.*"))
        if not matches:
            raise FileNotFoundError(f"Downloaded file not found for {video_id}")
        video_path = matches[0]

    return {
        "id": video_id,
        "title": title,
        "slug": slugify(title),
        "uploader": uploader,
        "url": url,
        "duration": duration,
        "path": str(video_path),
    }
