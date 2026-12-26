"""CPU transcription with word timestamps using faster-whisper."""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np


def load_wav_float32(wav_path: Path) -> np.ndarray:
    """Load a 16-bit PCM mono WAV as a normalized float32 numpy array."""
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def extract_wav_16k(video_path: Path, wav_path: Path, ffmpeg_path: str) -> Path:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_path,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        "-f",
        "wav",
        str(wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not wav_path.exists():
        raise RuntimeError(f"ffmpeg wav extract failed: {proc.stderr[-400:]}")
    return wav_path


def transcribe_video(
    wav_path: Path,
    models_dir: Path,
    model_size: str = "small",
    compute_type: str = "int8",
    language: str | None = None,
    cache_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Transcribe a 16 kHz mono wav into segments with word-level timestamps."""
    if cache_path and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, list) and cached:
                return cached
        except (OSError, json.JSONDecodeError):
            pass

    models_dir.mkdir(parents=True, exist_ok=True)
    segments_out: list[dict[str, Any]] = []

    try:
        from faster_whisper import WhisperModel

        local_dir = models_dir / f"whisper-{model_size}"
        if (local_dir / "model.bin").exists():
            model = WhisperModel(
                str(local_dir),
                device="cpu",
                compute_type=compute_type,
            )
        else:
            model = WhisperModel(
                model_size,
                device="cpu",
                compute_type=compute_type,
                download_root=str(models_dir),
            )
        audio_np = load_wav_float32(wav_path)
        seg_iter, _info = model.transcribe(
            audio_np,
            language=language,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )
        for seg in seg_iter:
            words = []
            for w in seg.words or []:
                token = (w.word or "").strip()
                if not token:
                    continue
                words.append(
                    {
                        "start": round(float(w.start), 3),
                        "end": round(float(w.end), 3),
                        "word": token,
                    }
                )
            segments_out.append(
                {
                    "start": round(float(seg.start), 3),
                    "end": round(float(seg.end), 3),
                    "text": (seg.text or "").strip(),
                    "words": words,
                }
            )
    except ImportError:
        import whisper

        model = whisper.load_model(model_size, download_root=str(models_dir))
        res = model.transcribe(
            str(wav_path),
            language=language,
            word_timestamps=True,
            fp16=False,
        )
        for seg in res.get("segments", []):
            words = []
            for w in seg.get("words") or []:
                token = (w.get("word") or "").strip()
                if not token:
                    continue
                words.append(
                    {
                        "start": round(float(w["start"]), 3),
                        "end": round(float(w["end"]), 3),
                        "word": token,
                    }
                )
            segments_out.append(
                {
                    "start": round(float(seg["start"]), 3),
                    "end": round(float(seg["end"]), 3),
                    "text": (seg.get("text") or "").strip(),
                    "words": words,
                }
            )

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(segments_out, indent=1), encoding="utf-8")
    return segments_out
