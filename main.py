import os
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from faster_whisper import WhisperModel
import yt_dlp

app = FastAPI(title="ClipForge AI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OUTPUT_DIR = Path(tempfile.gettempdir()) / "clipforge_clips"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load tiny model so it fits comfortably on free-tier RAM (512 MB)
whisper_model = WhisperModel("tiny", device="cpu", compute_type="int8")


class ClipRequest(BaseModel):
    url: str
    clip_duration: int = 30
    max_clips: int = 3


class WordStamp(BaseModel):
    word: str
    start: float
    end: float


class ClipResult(BaseModel):
    id: str
    title: str
    start: float
    end: float
    video_url: str
    words: List[WordStamp]


def download_video(url: str, dest: Path) -> dict:
    ydl_opts = {
        "format": "mp4[height<=720]/best[height<=720]/best",
        "outtmpl": str(dest / "source.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info)
        return {"path": filename, "title": info.get("title", "Clip"), "duration": info.get("duration", 0)}


def cut_and_crop_vertical(input_path: str, start: float, end: float, out_path: Path):
    duration = max(1.0, end - start)
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-i", input_path,
        "-t", str(duration),
        "-vf", "crop=ih*9/16:ih:(iw-ih*9/16)/2:0,scale=720:1280",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
        "-c:a", "aac", "-b:a", "128k",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@app.get("/")
def health():
    return {"status": "ok", "service": "ClipForge AI Backend"}


@app.post("/api/clip", response_model=List[ClipResult])
def create_clips(req: ClipRequest):
    job_dir = OUTPUT_DIR / uuid.uuid4().hex
    job_dir.mkdir(parents=True, exist_ok=True)

    try:
        meta = download_video(req.url, job_dir)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to download URL: {e}")

    video_path = meta["path"]
    segments, _ = whisper_model.transcribe(video_path, word_timestamps=True)
    seg_list = list(segments)

    # Pick high-density speaking windows as hooks
    results: List[ClipResult] = []
    used_starts = []
    for seg in seg_list:
        if len(results) >= req.max_clips:
            break
        if any(abs(seg.start - s) < req.clip_duration for s in used_starts):
            continue
        start = max(0.0, seg.start)
        end = min(float(meta["duration"] or start + req.clip_duration), start + req.clip_duration)
        if end - start < 5:
            continue

        clip_id = uuid.uuid4().hex[:8]
        out_file = OUTPUT_DIR / f"{clip_id}.mp4"
        try:
            cut_and_crop_vertical(video_path, start, end, out_file)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"FFmpeg error: {e}")

        words: List[WordStamp] = []
        for s in seg_list:
            if s.end < start or s.start > end:
                continue
            for w in (s.words or []):
                if w.start >= start and w.end <= end:
                    words.append(WordStamp(
                        word=w.word.strip(),
                        start=round(w.start - start, 2),
                        end=round(w.end - start, 2),
                    ))

        used_starts.append(start)
        results.append(ClipResult(
            id=clip_id,
            title=f"{meta['title'][:36]} #{len(results)+1}",
            start=round(start, 2),
            end=round(end, 2),
            video_url=f"/api/clips/{clip_id}.mp4",
            words=words,
        ))

    return results


@app.get("/api/clips/{filename}")
def get_clip(filename: str):
    path = OUTPUT_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Clip not found")
    return FileResponse(path, media_type="video/mp4")
