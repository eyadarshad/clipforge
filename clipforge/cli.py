"""CLI entrypoint for ClipForge."""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path
from typing import Any

from .config import load_config
from .download import download_video, slugify
from .highlights import select_highlights
from .render import render_clip, write_sidecar
from .transcribe import extract_wav_16k, transcribe_video


def process_video(
    url: str,
    cfg: dict[str, Any],
    count: int | None = None,
    delete_source: bool = False,
    keep_local: Path | None = None,
    meta_override: dict[str, Any] | None = None,
) -> list[Path]:
    inbox_dir = Path(cfg["inbox_dir"])
    ready_dir = Path(cfg["ready_dir"])
    models_dir = Path(cfg["models_dir"])
    ffmpeg_path = str(cfg["ffmpeg_path"])
    clip_count = int(count if count is not None else cfg["default_clip_count"])

    if keep_local is not None:
        video_path = keep_local.resolve()
        meta = meta_override or {
            "id": video_path.stem,
            "title": video_path.stem,
            "slug": slugify(video_path.stem),
            "uploader": "Local source",
            "url": str(video_path),
        }
    else:
        print(f"[clipforge] downloading: {url}")
        meta = download_video(url, inbox_dir, ffmpeg_path=ffmpeg_path)
        video_path = Path(meta["path"])

    wav_path = inbox_dir / f"{meta['id']}.wav"
    cache_json = inbox_dir / f"{meta['id']}.transcript.json"

    try:
        print(f"[clipforge] extracting audio -> {wav_path.name}")
        extract_wav_16k(video_path, wav_path, ffmpeg_path)

        print(f"[clipforge] transcribing with whisper ({cfg['whisper_model']}, cpu/{cfg['whisper_compute_type']})")
        segments = transcribe_video(
            wav_path,
            models_dir=models_dir,
            model_size=str(cfg["whisper_model"]),
            compute_type=str(cfg["whisper_compute_type"]),
            language=cfg.get("whisper_language"),
            cache_path=cache_json,
        )

        print(f"[clipforge] scoring highlights (count={clip_count})")
        clips = select_highlights(
            segments,
            wav_path,
            count=clip_count,
            min_sec=float(cfg["min_clip_seconds"]),
            max_sec=float(cfg["max_clip_seconds"]),
        )
        print(f"[clipforge] selected {len(clips)} window(s)")

        rendered: list[Path] = []
        for idx, clip in enumerate(clips, start=1):
            out_mp4 = ready_dir / f"{meta['slug']}_{idx}.mp4"
            out_txt = ready_dir / f"{meta['slug']}_{idx}.txt"
            print(
                f"[clipforge] rendering {out_mp4.name} "
                f"({clip['start']:.1f}s -> {clip['end']:.1f}s, {clip['duration']:.1f}s)"
            )
            render_clip(
                video_path=video_path,
                clip=clip,
                out_mp4=out_mp4,
                ffmpeg_path=ffmpeg_path,
                models_dir=models_dir,
                yunet_url=str(cfg["yunet_url"]),
                target_w=int(cfg["target_width"]),
                target_h=int(cfg["target_height"]),
                stride=int(cfg["face_sample_stride"]),
                ema_alpha=float(cfg["face_ema_alpha"]),
                work_dir=inbox_dir,
            )
            write_sidecar(out_txt, meta, clip, idx)
            rendered.append(out_mp4)
        return rendered
    finally:
        for temp_file in (wav_path, cache_json):
            try:
                if temp_file.exists():
                    temp_file.unlink()
            except OSError:
                pass
        if delete_source and keep_local is None:
            try:
                if video_path.exists():
                    video_path.unlink()
                    print(f"[clipforge] deleted inbox source: {video_path.name}")
            except OSError:
                pass


def run_watch(cfg: dict[str, Any], count: int | None = None) -> int:
    queue_file = Path(cfg["queue_file"])
    queue_file.parent.mkdir(parents=True, exist_ok=True)
    if not queue_file.exists():
        queue_file.write_text(
            "# Add one allowed video URL per line.\n",
            encoding="utf-8",
        )
        print("[clipforge] queue.txt created (empty).")
        return 0

    lines = queue_file.read_text(encoding="utf-8").splitlines()
    updated_lines: list[str] = []
    processed = 0
    errors = 0

    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("[DONE]") or stripped.startswith("[FAILED]"):
            updated_lines.append(raw)
            continue
        url = stripped.split()[0]
        try:
            outputs = process_video(
                url=url,
                cfg=cfg,
                count=count,
                delete_source=bool(cfg.get("delete_source_after_watch", True)),
            )
            stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
            updated_lines.append(f"[DONE] {url} # {len(outputs)} clips ({stamp})")
            processed += 1
        except Exception as exc:
            stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
            print(f"[error] {url}: {exc}", file=sys.stderr)
            updated_lines.append(f"[FAILED] {url} # {exc} ({stamp})")
            errors += 1

    queue_file.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")
    print(f"[clipforge] watch finished: processed={processed} failed={errors}")
    return 0 if errors == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="clipforge", description="CPU-only short-form clip generator")
    p.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    sub = p.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Download and clip a single video URL")
    run_p.add_argument("--url", required=True, help="Video URL (paid campaign source or CC/public domain)")
    run_p.add_argument("--count", type=int, default=None, help="Number of clips to render")
    run_p.add_argument("--delete-source", action="store_true", help="Delete downloaded source after rendering")

    watch_p = sub.add_parser("watch", help="Process pending URLs in clips/queue.txt")
    watch_p.add_argument("--count", type=int, default=None, help="Number of clips per video")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "run":
        outputs = process_video(
            url=args.url,
            cfg=cfg,
            count=args.count,
            delete_source=bool(args.delete_source),
        )
        for p in outputs:
            print(f"[clipforge] ready: {p}")
        return 0
    if args.command == "watch":
        return run_watch(cfg, count=args.count)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
