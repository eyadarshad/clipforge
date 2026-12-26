"""Configuration loader for ClipForge."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

import yaml


def get_app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


APP_ROOT = get_app_root()

DEFAULT_CONFIG: dict[str, Any] = {
    "ffmpeg_path": "",
    "whisper_model": "small",
    "whisper_compute_type": "int8",
    "whisper_language": None,
    "default_clip_count": 4,
    "min_clip_seconds": 25.0,
    "max_clip_seconds": 55.0,
    "target_width": 1080,
    "target_height": 1920,
    "face_sample_stride": 5,
    "face_ema_alpha": 0.18,
    "yunet_url": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    "models_dir": "models",
    "inbox_dir": "clips/inbox",
    "ready_dir": "clips/ready",
    "queue_file": "clips/queue.txt",
    "logs_dir": "logs",
    "delete_source_after_watch": True,
}


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    path = config_path or (APP_ROOT / "config.yaml")
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if isinstance(loaded, dict):
            cfg.update(loaded)

    # Resolve relative paths against APP_ROOT
    for key in ("models_dir", "inbox_dir", "ready_dir", "queue_file", "logs_dir"):
        p = Path(str(cfg[key]))
        if not p.is_absolute():
            cfg[key] = str((APP_ROOT / p).resolve())

    # Resolve ffmpeg binary
    ff = str(cfg.get("ffmpeg_path") or "").strip()
    if not ff or not Path(ff).exists():
        found = shutil.which("ffmpeg")
        if found:
            cfg["ffmpeg_path"] = found
        else:
            try:
                import imageio_ffmpeg

                cfg["ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                cfg["ffmpeg_path"] = "ffmpeg"

    return cfg
