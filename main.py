import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import List

import yt_dlp
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel
from pydantic import BaseModel

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OUTPUT_DIR = Path("clips")
TMP_DIR = Path("tmp")
OUTPUT_DIR.mkdir(exist_ok=True)
TMP_DIR.mkdir(exist_ok=True)

app.mount("/clips", StaticFiles(directory=str(OUTPUT_DIR)), name="clips")

# Load Whisper lazily to save RAM on Render free tier
_whisper_model = None

def get_whisper():
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = WhisperModel("tiny", device="cpu", compute_type="int8")
    return _whisper_model


class ClipRequest(BaseModel):
    url: str
    clip_duration: int = 30
    max_clips: int = 3


def get_cookie_file() -> str | None:
    """Copy read-only Render secret cookies to /tmp so yt-dlp can update them if needed."""
    for src in ("/etc/secrets/cookies.txt", "cookies.txt"):
        if os.path.exists(src) and os.path.getsize(src) > 0:
            writable_copy = "/tmp/yt_cookies.txt"
            shutil.copyfile(src, writable_copy)
            return writable_copy
    return None


@app.get("/")
def health():
    return {
        "status": "ok",
        "service": "ClipForge AI Backend",
        "cookies_loaded": bool(get_cookie_file()),
    }


@app.post("/api/clip")
def create_clips(req: ClipRequest):
    job_id = uuid.uuid4().hex[:8]
    raw_path = TMP_DIR / f"{job_id}.mp4"

    ydl_opts = {
        "format": "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best",
        "outtmpl": str(raw_path),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }

    cookie_file = get_cookie_file()
    if cookie_file:
        ydl_opts["cookiefile"] = cookie_file

    # 1. Download video
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(req.url, download=True)
            title = info.get("title", "Clip")
            duration = float(info.get("duration") or 0)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to download URL: {e}")

    if not raw_path.exists():
        raise HTTPException(status_code=500, detail="Video downloaded but file not found.")

    # 2. Build clips
    clip_len = max(5, min(req.clip_duration, 60))
    max_clips = max(1, min(req.max_clips, 5))
    results: List[dict] = []

    if duration <= 0:
        duration = clip_len

    num_clips = min(max_clips, max(1, int(duration // clip_len) or 1))
    model = get_whisper()

    try:
        for i in range(num_clips):
            start = i * clip_len
            end = min(start + clip_len, duration)
            if end - start < 2:
                continue

            clip_id = f"{job_id}_{i+1}"
            out_path = OUTPUT_DIR / f"{clip_id}.mp4"

            # Crop to 9:16 vertical MP4 with FFmpeg
            cmd = [
                "ffmpeg", "-y",
                "-ss", str(start),
                "-to", str(end),
                "-i", str(raw_path),
                "-vf", "crop='min(iw,ih*9/16)':'min(ih,iw*16/9)',scale=720:1280",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
                "-c:a", "aac", "-b:a", "128k",
                str(out_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0 or not out_path.exists():
                raise HTTPException(status_code=500, detail=f"FFmpeg failed: {proc.stderr[-300:]}")

            # Transcribe word-level timestamps
            segments, _ = model.transcribe(str(out_path), word_timestamps=True)
            words = []
            for seg in segments:
                for w in (seg.words or []):
                    words.append({
                        "word": w.word.strip(),
                        "start": round(w.start, 2),
                        "end": round(w.end, 2),
                    })

            results.append({
                "id": clip_id,
                "title": f"{title[:28]} — Part {i+1}",
                "start": round(start, 2),
                "end": round(end, 2),
                "video_url": f"/clips/{clip_id}.mp4",
                "words": words,
            })
    finally:
        if raw_path.exists():
            raw_path.unlink(missing_ok=True)

    return results
deo/mp4")
