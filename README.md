# ClipForge

Local CPU-only tool that turns long horizontal videos into vertical 9:16 clips with face tracking and burned captions. No API keys, no GPU required, no cloud uploads.

## What it does

- Downloads a video (up to 1080p) with `yt-dlp`.
- Transcribes speech with `faster-whisper` (`base` by default, CPU `int8`; switch to `small` in `config.yaml` for higher accuracy) and word-level timestamps.
- Picks non-overlapping 25 to 55 second windows by scoring speech density, audio loudness peaks, and hook words in the first 3 seconds (no LLM calls).
- Tracks the largest face with OpenCV YuNet (`cv2.FaceDetectorYN`), smooths the crop with an exponential moving average, and falls back to center crop when no face is visible.
- Burns 2 to 4 word bold ASS captions in the lower third and writes a `.txt` sidecar with title, description excerpt, and source credit.

![ClipForge demo](demo.gif)

## Get the Windows build

Download `ClipForge-win64.zip` from itch.io (pay what you want, $0 minimum): https://eyadinit.itch.io/clipforge

## Run from source

Python 3.10+ and ffmpeg (or `imageio-ffmpeg`) are required.

```bash
pip install yt-dlp faster-whisper opencv-python numpy pyyaml requests imageio-ffmpeg
python -m clipforge run --url "https://example.com/video" --count 4
```

To process a list of URLs automatically, add one URL per line to `clips/queue.txt` and run:

```bash
python -m clipforge watch
```

Processed lines are marked `[DONE]`, and watch mode deletes the downloaded source file after rendering to save disk space.

## Notes

- CPU-only: transcribing a 10-minute video on CPU with `base` (`int8`) takes a couple of minutes depending on your processor. Switch `whisper_model` to `small` in `config.yaml` if you want better accuracy at slower speed.
- Models (`faster-whisper` and OpenCV YuNet ONNX) download once into `models/` on first run.
- Only clip videos you own, have a Creative Commons license for, or have permission to clip under a campaign.

## License

MIT — Eyad Arshad
