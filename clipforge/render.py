"""Face-tracked 9:16 crop + word-grouped ASS captions + ffmpeg render."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests


def ensure_yunet_model(models_dir: Path, url: str) -> Path | None:
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "face_detection_yunet_2023mar.onnx"
    if model_path.exists() and model_path.stat().st_size > 100_000:
        return model_path
    try:
        resp = requests.get(url, timeout=45, stream=True)
        resp.raise_for_status()
        tmp = model_path.with_suffix(".part")
        with tmp.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
        tmp.replace(model_path)
        return model_path
    except Exception as exc:
        print(f"[warn] Could not download YuNet model ({exc}); using center crop.")
        return None


def probe_video_dimensions(video_path: Path) -> tuple[int, int, float, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open video: {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    cap.release()
    dur = frames / fps if fps > 0 else 0.0
    return w, h, fps, dur


def compute_crop_box(src_w: int, src_h: int, target_w: int, target_h: int) -> tuple[int, int]:
    target_ratio = target_w / target_h
    src_ratio = src_w / max(src_h, 1)
    if src_ratio > target_ratio:
        crop_h = src_h
        crop_w = int(round(src_h * target_ratio))
    else:
        crop_w = src_w
        crop_h = int(round(src_w / target_ratio))
    crop_w = max(2, min(src_w, crop_w - (crop_w % 2)))
    crop_h = max(2, min(src_h, crop_h - (crop_h % 2)))
    return crop_w, crop_h


def track_face_centers(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    yunet_path: Path | None,
    stride: int = 5,
    ema_alpha: float = 0.18,
) -> tuple[list[tuple[float, float]], int, int]:
    """Sample every `stride` frames and return smoothed [(rel_t, center_x_px)]."""
    cap = cv2.VideoCapture(str(video_path))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    default_cx = src_w / 2.0

    detector = None
    detect_w, detect_h = 320, max(180, int(round(320 * src_h / max(src_w, 1))))
    if yunet_path and yunet_path.exists() and hasattr(cv2, "FaceDetectorYN"):
        try:
            detector = cv2.FaceDetectorYN.create(
                str(yunet_path), "", (detect_w, detect_h), 0.7, 0.3, 5000
            )
        except Exception:
            detector = None

    if detector is None:
        cap.release()
        return [(0.0, default_cx)], src_w, src_h

    start_frame = max(0, int(round(start_sec * fps)))
    end_frame = int(round(end_sec * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    smoothed_cx = default_cx
    has_seen_face = False
    points: list[tuple[float, float]] = []
    scale_x = src_w / detect_w

    frame_idx = start_frame
    while frame_idx <= end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        if (frame_idx - start_frame) % max(1, stride) == 0:
            small = cv2.resize(frame, (detect_w, detect_h), interpolation=cv2.INTER_AREA)
            _ok, faces = detector.detect(small)
            if faces is not None and len(faces) > 0:
                # Pick largest face by box area
                best = max(faces, key=lambda f: float(f[2]) * float(f[3]))
                cx = (float(best[0]) + float(best[2]) / 2.0) * scale_x
                if not has_seen_face:
                    smoothed_cx = cx
                    has_seen_face = True
                else:
                    smoothed_cx = ema_alpha * cx + (1.0 - ema_alpha) * smoothed_cx
            rel_t = (frame_idx - start_frame) / max(fps, 1.0)
            points.append((round(rel_t, 3), smoothed_cx))
        frame_idx += 1

    cap.release()
    if not has_seen_face or not points:
        return [(0.0, default_cx)], src_w, src_h
    return points, src_w, src_h


def build_crop_x_expr(
    points: list[tuple[float, float]],
    src_w: int,
    crop_w: int,
) -> str:
    """Build an ffmpeg crop x expression (static if stable, piecewise linear if moving)."""
    max_x = max(0, src_w - crop_w)
    if max_x == 0:
        return "0"

    xs = [max(0.0, min(float(max_x), cx - crop_w / 2.0)) for _t, cx in points]
    if len(xs) <= 1 or (max(xs) - min(xs)) < src_w * 0.04:
        return str(int(round(float(np.median(xs)))))

    # Downsample to ~1.0s keyframes for a compact ffmpeg expression
    kfs: list[tuple[float, int]] = []
    last_t = -10.0
    for (t, _cx), x in zip(points, xs):
        if t - last_t >= 1.0:
            kfs.append((round(t, 2), int(round(x))))
            last_t = t
    if not kfs:
        return str(int(round(float(np.median(xs)))))
    if len(kfs) == 1:
        return str(kfs[0][1])

    # Nested if(lt(t, t1), lerp, ...)
    expr = str(kfs[-1][1])
    for idx in range(len(kfs) - 2, -1, -1):
        t0, x0 = kfs[idx]
        t1, x1 = kfs[idx + 1]
        dt = max(0.01, t1 - t0)
        if x1 == x0:
            seg = f"{x0}"
        else:
            seg = f"({x0}+({x1 - x0})*(t-{t0})/{dt:.2f})"
        expr = f"if(lt(t,{t1}),{seg},{expr})"
    return f"max(0,min({max_x},{expr}))"


def fmt_ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - int(sec)) * 100))
    if cs >= 100:
        cs -= 100
        s += 1
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def escape_ass_text(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")


def write_ass_captions(
    words: list[dict[str, Any]],
    clip_start: float,
    clip_end: float,
    ass_path: Path,
    target_w: int = 1080,
    target_h: int = 1920,
    group_size: int = 3,
) -> Path:
    """Group words into 2-4 word bold lower-third captions."""
    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {target_w}",
            f"PlayResY: {target_h}",
            "ScaledBorderAndShadow: yes",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
            "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            "Style: Default,Arial,74,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,6,2,2,80,80,260,1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )
    events: list[str] = []
    clip_words = [
        w for w in words if float(w["end"]) > clip_start and float(w["start"]) < clip_end
    ]
    i = 0
    while i < len(clip_words):
        chunk = clip_words[i : i + group_size]
        # Avoid leaving a dangling single word if possible
        if len(clip_words) - (i + group_size) == 1:
            chunk = clip_words[i : i + group_size + 1]
            i += group_size + 1
        else:
            i += group_size
        s = max(0.0, float(chunk[0]["start"]) - clip_start)
        e = min(clip_end - clip_start, max(s + 0.2, float(chunk[-1]["end"]) - clip_start))
        line_text = escape_ass_text(" ".join(w["word"] for w in chunk).strip().upper())
        if line_text:
            events.append(
                f"Dialogue: 0,{fmt_ass_time(s)},{fmt_ass_time(e)},Default,,0,0,0,,{line_text}"
            )

    ass_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path.write_text(header + "\n" + "\n".join(events) + "\n", encoding="utf-8")
    return ass_path


def _ffmpeg_escape_path(path: Path) -> str:
    # Escape Windows drive colon and backslashes for libass filter inside filter_script
    s = path.resolve().as_posix()
    return s.replace(":", r"\:").replace("'", r"\'")


def render_clip(
    video_path: Path,
    clip: dict[str, Any],
    out_mp4: Path,
    ffmpeg_path: str,
    models_dir: Path,
    yunet_url: str,
    target_w: int = 1080,
    target_h: int = 1920,
    stride: int = 5,
    ema_alpha: float = 0.18,
    work_dir: Path | None = None,
) -> Path:
    """Render a single 9:16 1080x1920 clip with face tracking and burned captions."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = work_dir or out_mp4.parent
    tmp_dir.mkdir(parents=True, exist_ok=True)

    start_sec = float(clip["start"])
    end_sec = float(clip["end"])
    duration = max(0.5, end_sec - start_sec)

    yunet_path = ensure_yunet_model(models_dir, yunet_url)
    points, src_w, src_h = track_face_centers(
        video_path, start_sec, end_sec, yunet_path, stride=stride, ema_alpha=ema_alpha
    )
    crop_w, crop_h = compute_crop_box(src_w, src_h, target_w, target_h)
    x_expr = build_crop_x_expr(points, src_w, crop_w)
    y_val = max(0, (src_h - crop_h) // 2)

    ass_path = tmp_dir / f"{out_mp4.stem}.ass"
    has_words = bool(clip.get("words"))
    if has_words:
        write_ass_captions(
            clip["words"], start_sec, end_sec, ass_path, target_w=target_w, target_h=target_h
        )
        vf = (
            f"crop={crop_w}:{crop_h}:'{x_expr}':{y_val},"
            f"scale={target_w}:{target_h}:flags=lanczos,"
            f"ass='{_ffmpeg_escape_path(ass_path)}'"
        )
    else:
        vf = f"crop={crop_w}:{crop_h}:'{x_expr}':{y_val},scale={target_w}:{target_h}:flags=lanczos"

    cmd = [
        ffmpeg_path,
        "-y",
        "-ss",
        f"{start_sec:.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{duration:.3f}",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)

    # Clean up temp ass file
    try:
        if ass_path.exists():
            ass_path.unlink()
    except OSError:
        pass

    if proc.returncode != 0 or not out_mp4.exists():
        raise RuntimeError(f"ffmpeg render failed: {proc.stderr[-600:]}")
    return out_mp4


def write_sidecar(out_txt: Path, meta: dict[str, Any], clip: dict[str, Any], index: int) -> Path:
    seed = (clip.get("title_seed") or f"Clip {index}").strip()
    title = seed if len(seed) <= 70 else seed[:67].rstrip() + "..."
    excerpt = (clip.get("text") or "").strip()
    if len(excerpt) > 220:
        excerpt = excerpt[:217].rstrip() + "..."
    lines = [
        f"Title: {title}",
        "",
        "Description:",
        excerpt or f"Highlight {index} from {meta.get('title', 'source video')}.",
        "",
        f"Source credit: {meta.get('title', 'Unknown')} by {meta.get('uploader', 'Unknown')} ({meta.get('url', '')})",
        f"Window: {clip['start']:.2f}s - {clip['end']:.2f}s ({clip['duration']:.1f}s) | Score: {clip['score']}",
        "",
    ]
    out_txt.write_text("\n".join(lines), encoding="utf-8")
    return out_txt
