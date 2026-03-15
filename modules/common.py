"""
common.py — Shared utilities for all modules
=============================================
Import from here instead of duplicating across modules:

    from common import find_tool, ytdlp_cmd, get_stream_url
    from common import extract_frame, frame_path, frames_dir
    from common import sanitize_json, BASE_DIR, CACHE_DIR, FRAMES_DIR

All modules use identical tool-finding logic, stream URL fetching,
and frame extraction. Centralising here means one fix fixes all.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Optional

# ── Paths ──────────────────────────────────────────────────────────────────────
# All modules live in ProgramFiles/, project root is one level up
BASE_DIR   = Path(__file__).resolve().parent.parent
CACHE_DIR  = BASE_DIR / "data" / "cache"
FRAMES_DIR = BASE_DIR / "data" / "frames"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

FRAME_W = 1280   # extraction width (720p-equivalent)


# ── Tool finders ───────────────────────────────────────────────────────────────

def find_tool(name: str) -> list:
    """
    Return a command list prefix for ffmpeg/ffprobe/any tool.
    Search order:
      1. imageio-ffmpeg bundled binary  (most reliable on Windows/conda)
      2. Same folder as Python executable  (conda / pip envs)
      3. Common Windows install paths  (C:/ffmpeg/bin etc.)
      4. shutil.which (system PATH)
      5. Bare name fallback (will raise FileNotFoundError if missing)
    """
    import shutil
    py = Path(sys.executable)
    candidates: list[Path] = []

    if name in ("ffmpeg", "ffprobe"):
        try:
            import imageio_ffmpeg
            ffmpeg_exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
            if name == "ffmpeg":
                candidates.append(ffmpeg_exe)
            else:
                candidates.append(ffmpeg_exe.parent / "ffprobe.exe")
                candidates.append(ffmpeg_exe.parent / "ffprobe")
        except Exception:
            pass

    for folder in [py.parent, py.parent / "Scripts", py.parent / "bin"]:
        candidates += [folder / name, folder / f"{name}.exe"]

    if name in ("ffmpeg", "ffprobe"):
        for base in [
            Path("C:/ffmpeg/bin"),
            Path("C:/Program Files/ffmpeg/bin"),
            Path("C:/Program Files (x86)/ffmpeg/bin"),
            Path.home() / "ffmpeg" / "bin",
        ]:
            candidates += [base / name, base / f"{name}.exe"]

    for c in candidates:
        if c.exists():
            return [str(c)]

    which = shutil.which(name)
    if which:
        return [which]

    return [name]


def ytdlp_cmd() -> list:
    """Return command list to invoke yt-dlp (works on conda/pip/Windows)."""
    py = Path(sys.executable)
    for c in [
        py.parent / "yt-dlp.exe",
        py.parent / "yt-dlp",
        py.parent / "Scripts" / "yt-dlp.exe",
        py.parent / "Scripts" / "yt-dlp",
    ]:
        if c.exists():
            return [str(c)]
    return [sys.executable, "-m", "yt_dlp"]


# ── YouTube stream URL ─────────────────────────────────────────────────────────

def get_stream_url(video_id: str, quality: str = "best[height<=720]") -> Optional[str]:
    """
    Return a direct streamable CDN URL for a YouTube video.
    Uses yt-dlp -g. URL is valid for ~6 hours.
    Returns None on failure (never raises).
    """
    print(f"[common] Getting stream URL for {video_id}…")
    cmd = ytdlp_cmd() + ["--no-warnings", "-g", "-f", quality,
                         f"https://www.youtube.com/watch?v={video_id}"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=40)
        if r.returncode == 0 and r.stdout.strip():
            url = r.stdout.strip().split("\n")[0]
            print("[common] Stream URL obtained")
            return url
        print(f"[common] yt-dlp error: {r.stderr[:300]}")
    except Exception as e:
        print(f"[common] get_stream_url error: {e}")
    return None


def get_video_duration(stream_url: str, fallback_s: float = 7200.0) -> float:
    """Return video duration in seconds by probing with ffmpeg. Falls back to fallback_s."""
    import re as _re
    try:
        cmd = find_tool("ffmpeg") + ["-i", stream_url]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        m = _re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", r.stderr)
        if m:
            h, mn, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
            dur = h * 3600 + mn * 60 + s
            if dur > 0:
                print(f"[common] Duration: {dur/60:.0f} min")
                return dur
    except Exception as e:
        print(f"[common] Duration probe failed: {e}")
    print(f"[common] Could not determine duration — using {fallback_s/3600:.0f}h fallback")
    return fallback_s


# ── Frame extraction ───────────────────────────────────────────────────────────

def frames_dir(video_id: str) -> Path:
    d = FRAMES_DIR / video_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def frame_path(video_id: str, ts_s: float) -> Path:
    return frames_dir(video_id) / f"{ts_s:.1f}.jpg"


def extract_frame(stream_url: str, ts_s: float, video_id: str,
                  timeout: int = 20) -> Optional[Path]:
    """
    Extract a single frame at ts_s from stream_url via ffmpeg.
    Saves to data/frames/{video_id}/{ts_s:.1f}.jpg
    Skips if file already exists and is valid.
    Returns Path on success, None on failure.
    """
    fp = frame_path(video_id, ts_s)
    if fp.exists() and fp.stat().st_size > 2000:
        return fp

    cmd = find_tool("ffmpeg") + [
        "-y",
        "-ss", f"{ts_s:.1f}",
        "-i", stream_url,
        "-frames:v", "1",
        "-vf", f"scale={FRAME_W}:-1",
        "-q:v", "3",
        str(fp),
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout)
        if r.returncode != 0:
            err = r.stderr.decode(errors="replace")[-300:] if r.stderr else ""
            print(f"[common] ffmpeg failed at {ts_s:.0f}s: {err}")
            return None
    except subprocess.TimeoutExpired:
        print(f"[common] ffmpeg timeout at {ts_s:.0f}s")
        return None
    except FileNotFoundError:
        print("[common] ffmpeg not found — run: pip install imageio-ffmpeg")
        return None
    except Exception as e:
        print(f"[common] ffmpeg error: {e}")
        return None

    return fp if (fp.exists() and fp.stat().st_size > 2000) else None


def extract_frame_to_array(stream_url: str, ts_s: float, timeout: int = 20):
    """
    Extract a frame directly into a numpy array (no file saved).
    Used by batch scanning where saving every frame would be wasteful.
    Returns np.ndarray (BGR) or None.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        print("[common] opencv-python not installed")
        return None

    cmd = find_tool("ffmpeg") + [
        "-y", "-ss", f"{ts_s:.2f}", "-i", stream_url,
        "-frames:v", "1",
        "-vf", f"scale={FRAME_W}:-1",
        "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout)
        if r.returncode != 0 or not r.stdout:
            return None
        arr = np.frombuffer(r.stdout, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


# ── JSON helpers ───────────────────────────────────────────────────────────────

def sanitize_json(obj):
    """Recursively convert numpy scalars/arrays/tuples to plain Python for JSON."""
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(i) for i in obj]
    if hasattr(obj, "item"):    # numpy scalar
        return obj.item()
    if hasattr(obj, "tolist"):  # numpy array
        return obj.tolist()
    return obj


def load_json(path: Path):
    """Load JSON from path, return None if missing."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save_json(path: Path, data, indent: int = 2):
    """Save data as JSON to path."""
    path.write_text(json.dumps(sanitize_json(data), indent=indent), encoding="utf-8")
