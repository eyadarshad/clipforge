"""Deterministic highlight picker using speech density, RMS peaks, and hook words."""

from __future__ import annotations

import re
import wave
from pathlib import Path
from typing import Any

import numpy as np

HOOK_WORDS = {
    "nobody",
    "secret",
    "secrets",
    "mistake",
    "mistakes",
    "stop",
    "never",
    "always",
    "why",
    "how",
    "truth",
    "actually",
    "wait",
    "worst",
    "best",
    "weird",
    "crazy",
    "problem",
    "million",
    "billion",
    "money",
    "free",
    "trick",
    "hidden",
    "real",
    "biggest",
    "reason",
    "wrong",
    "first",
    "rule",
}

DIGIT_RE = re.compile(r"\d")


def compute_rms_bins(wav_path: Path, bin_sec: float = 0.5) -> tuple[np.ndarray, float]:
    """Return (rms_values_per_bin, bin_duration_sec) from a 16-bit mono WAV."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        return np.zeros(1, dtype=np.float32), bin_sec
    hop = max(1, int(sr * bin_sec))
    n_bins = max(1, int(np.ceil(samples.size / hop)))
    padded = np.zeros(n_bins * hop, dtype=np.float32)
    padded[: samples.size] = samples
    chunks = padded.reshape(n_bins, hop)
    rms = np.sqrt(np.mean(chunks * chunks, axis=1) + 1e-12)
    return rms, bin_sec


def flatten_words(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    for seg in segments:
        seg_words = seg.get("words") or []
        if seg_words:
            words.extend(seg_words)
        elif seg.get("text"):
            # Fallback if a segment lacks word timestamps
            tokens = seg["text"].split()
            if not tokens:
                continue
            dur = max(0.1, float(seg["end"]) - float(seg["start"]))
            step = dur / len(tokens)
            for i, tok in enumerate(tokens):
                ws = float(seg["start"]) + i * step
                words.append({"start": round(ws, 3), "end": round(ws + step, 3), "word": tok})
    return words


def build_sentences(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group words into sentence-like chunks split on punctuation or long pauses."""
    if not words:
        return []
    sentences: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []
    for i, w in enumerate(words):
        cur.append(w)
        tok = w["word"].strip()
        is_end_punct = tok.endswith((".", "?", "!"))
        next_gap = 0.0
        if i + 1 < len(words):
            next_gap = float(words[i + 1]["start"]) - float(w["end"])
        else:
            is_end_punct = True
        if is_end_punct or next_gap > 0.75:
            sentences.append(
                {
                    "start": float(cur[0]["start"]),
                    "end": float(cur[-1]["end"]),
                    "words": cur,
                    "text": " ".join(x["word"] for x in cur).strip(),
                }
            )
            cur = []
    if cur:
        sentences.append(
            {
                "start": float(cur[0]["start"]),
                "end": float(cur[-1]["end"]),
                "words": cur,
                "text": " ".join(x["word"] for x in cur).strip(),
            }
        )
    return sentences


def score_window(
    start: float,
    end: float,
    words: list[dict[str, Any]],
    rms: np.ndarray,
    bin_sec: float,
    rms_p75: float,
    rms_max: float,
) -> tuple[float, str]:
    dur = max(0.1, end - start)
    # Speech density (sweet spot ~2.0 to 3.8 words/sec)
    wps = len(words) / dur
    density_score = min(wps / 3.2, 1.35)

    # Loudness dynamics
    b0 = max(0, int(start / bin_sec))
    b1 = min(len(rms), max(b0 + 1, int(np.ceil(end / bin_sec))))
    win_rms = rms[b0:b1]
    peak_ratio = float(np.mean(win_rms >= rms_p75)) if win_rms.size else 0.0
    max_norm = float(np.max(win_rms) / max(rms_max, 1e-6)) if win_rms.size else 0.0
    loud_score = 0.6 * peak_ratio + 0.4 * max_norm

    # Hook words in first 3 seconds
    hook_cutoff = start + 3.0
    hook_tokens = [w["word"] for w in words if float(w["start"]) <= hook_cutoff]
    hook_text = " ".join(hook_tokens)
    hook_score = 0.0
    if "?" in hook_text:
        hook_score += 0.65
    if DIGIT_RE.search(hook_text):
        hook_score += 0.4
    clean_tokens = {re.sub(r"[^a-z]", "", t.lower()) for t in hook_tokens}
    hook_hits = len(clean_tokens & HOOK_WORDS)
    hook_score += min(hook_hits * 0.35, 1.05)

    # Slight preference for 32-48s clips
    ideal_bonus = 0.25 if 30.0 <= dur <= 48.0 else 0.0

    total = round(1.5 * density_score + 1.2 * loud_score + 1.3 * hook_score + ideal_bonus, 4)
    title_seed = " ".join(w["word"] for w in words[:9]).strip(" ,.;:-")
    return total, title_seed


def select_highlights(
    segments: list[dict[str, Any]],
    wav_path: Path,
    count: int = 4,
    min_sec: float = 25.0,
    max_sec: float = 55.0,
) -> list[dict[str, Any]]:
    """Return top `count` non-overlapping clip windows sorted chronologically."""
    words = flatten_words(segments)
    rms, bin_sec = compute_rms_bins(wav_path)
    total_dur = float(len(rms) * bin_sec)
    rms_p75 = float(np.percentile(rms, 75)) if rms.size else 0.0
    rms_max = float(np.max(rms)) if rms.size else 1.0

    sentences = build_sentences(words)
    candidates: list[dict[str, Any]] = []

    if sentences:
        for i in range(len(sentences)):
            start = sentences[i]["start"]
            win_words: list[dict[str, Any]] = []
            for j in range(i, len(sentences)):
                end = sentences[j]["end"]
                win_words.extend(sentences[j]["words"])
                dur = end - start
                if dur < min_sec:
                    continue
                if dur > max_sec:
                    break
                sc, seed = score_window(start, end, win_words, rms, bin_sec, rms_p75, rms_max)
                candidates.append(
                    {
                        "start": round(start, 3),
                        "end": round(end, 3),
                        "duration": round(dur, 3),
                        "score": sc,
                        "title_seed": seed,
                        "text": " ".join(w["word"] for w in win_words).strip(),
                        "words": list(win_words),
                    }
                )

    # Relax minimum duration if fewer than count candidates found
    if len(candidates) < count and sentences:
        relaxed_min = max(12.0, min_sec * 0.55)
        for i in range(len(sentences)):
            start = sentences[i]["start"]
            win_words = []
            for j in range(i, len(sentences)):
                end = sentences[j]["end"]
                win_words.extend(sentences[j]["words"])
                dur = end - start
                if dur < relaxed_min:
                    continue
                if dur > max_sec:
                    break
                sc, seed = score_window(start, end, win_words, rms, bin_sec, rms_p75, rms_max)
                candidates.append(
                    {
                        "start": round(start, 3),
                        "end": round(end, 3),
                        "duration": round(dur, 3),
                        "score": sc - 0.5,
                        "title_seed": seed,
                        "text": " ".join(w["word"] for w in win_words).strip(),
                        "words": list(win_words),
                    }
                )

    # Greedy non-overlapping selection
    candidates.sort(key=lambda c: -c["score"])
    picked: list[dict[str, Any]] = []
    for cand in candidates:
        if len(picked) >= count:
            break
        overlaps = any(
            not (cand["end"] <= p["start"] or cand["start"] >= p["end"]) for p in picked
        )
        if not overlaps:
            picked.append(cand)

    # Last-resort fallback for mostly-instrumental/short videos (e.g., short CC test clips)
    if not picked and total_dur > 5.0:
        clip_len = min(max_sec, max(10.0, total_dur / max(1, count)))
        pos = 0.0
        idx = 1
        while pos + 5.0 < total_dur and len(picked) < count:
            end = min(total_dur, pos + clip_len)
            slice_words = [w for w in words if w["start"] >= pos and w["end"] <= end]
            picked.append(
                {
                    "start": round(pos, 3),
                    "end": round(end, 3),
                    "duration": round(end - pos, 3),
                    "score": 0.0,
                    "title_seed": f"Clip {idx}",
                    "text": " ".join(w["word"] for w in slice_words).strip(),
                    "words": slice_words,
                }
            )
            pos = end
            idx += 1

    picked.sort(key=lambda c: c["start"])
    return picked
