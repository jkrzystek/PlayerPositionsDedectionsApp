"""
Module 06 — Video Loader
=============================================================================
Single source of truth for every video-related operation across the project.

All other modules import from here instead of duplicating ffmpeg/yt-dlp logic.

PUBLIC API
──────────
  # Tool discovery
  find_tool(name)                 → list[str]   e.g. find_tool("ffmpeg")
  ytdlp_cmd()                     → list[str]
  check_tools()                   → dict        {ffmpeg, ffprobe, yt-dlp, …}

  # YouTube
  get_stream_url(video_id, quality, cache) → Optional[str]
  get_video_duration(stream_url)           → float  (seconds)

  # Single frame — to disk (cached)
  frame_path(video_id, ts_s, width)   → Path
  extract_frame(stream_url, ts_s,
                video_id, width,
                quality, timeout)    → Optional[Path]

  # Single frame — to numpy array (no disk I/O, good for fast pipelines)
  extract_frame_array(stream_url, ts_s,
                      width, timeout) → Optional[np.ndarray]

  # Frame streaming generator — yields (ts_s, np.ndarray) pairs
  # Processes faster than real-time: ffmpeg decodes only the requested frames.
  stream_frames(stream_url,
                start_ts, end_ts, step_s,
                width, timeout)      → Iterator[(float, np.ndarray)]

  # Cache helpers
  frames_dir(video_id)             → Path
  list_cached_frames(video_id)     → list[dict]  [{ts_s, path, url}]
  cached_frame_array(video_id, ts_s) → Optional[np.ndarray]

RESOLUTION PRESETS  (pass as width=)
  WIDTH_LOW    = 640    fast scan, small memory
  WIDTH_MEDIUM = 1280   default, good for OCR and overlay detection
  WIDTH_HIGH   = 1920   full HD — use when fine detail matters

USAGE EXAMPLES
──────────────
  from module_06_video_loader import (
      get_stream_url, get_video_duration,
      extract_frame, extract_frame_array,
      stream_frames, WIDTH_MEDIUM, WIDTH_LOW,
  )

  url = get_stream_url("dQw4w9WgXcQ")
  dur = get_video_duration(url)

  # Save one frame to disk (cached — won't re-extract on second call)
  fp  = extract_frame(url, 120.0, "dQw4w9WgXcQ")

  # Get a numpy array directly (no disk write)
  img = extract_frame_array(url, 120.0, width=WIDTH_LOW)

  # Stream every 30s from 0 to end-of-video
  for ts, frame in stream_frames(url, 0, dur, step_s=30, width=WIDTH_LOW):
      process(frame)
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Generator, Iterator, Optional

import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
CACHE_DIR  = BASE_DIR / "data" / "cache"
FRAMES_DIR = BASE_DIR / "data" / "frames"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

# ── Resolution presets ─────────────────────────────────────────────────────────
WIDTH_LOW    = 640    # fast scan, minimal memory, coarse detection
WIDTH_MEDIUM = 1280   # default — good for OCR + overlay detection
WIDTH_HIGH   = 1920   # full HD — fine detail, larger crops

_DEFAULT_WIDTH = WIDTH_MEDIUM


# ═══════════════════════════════════════════════════════════════════════════════
# Tool discovery
# ═══════════════════════════════════════════════════════════════════════════════

def find_tool(name: str) -> list[str]:
    """
    Locate an external binary (ffmpeg, ffprobe, …).

    Search order:
      1. imageio-ffmpeg bundled binary (pip install imageio-ffmpeg)
      2. Same directory as the Python executable (conda/pip envs)
      3. Scripts/ and bin/ sub-directories of the Python executable
      4. Common Windows paths for ffmpeg
      5. shutil.which (system PATH)
      6. Bare name fallback (will raise FileNotFoundError if missing)
    """
    import shutil
    py         = Path(sys.executable)
    candidates: list[Path] = []

    # 1. imageio-ffmpeg bundled binary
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

    # 2+3. Conda / pip environment directories
    for folder in [py.parent, py.parent / "Scripts", py.parent / "bin"]:
        candidates += [folder / name, folder / f"{name}.exe"]

    # 4. Common Windows installation paths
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

    # 5. shutil.which (system PATH)
    which = shutil.which(name)
    if which:
        return [which]

    return [name]   # 6. bare name fallback


def ytdlp_cmd() -> list[str]:
    """Return the yt-dlp command as a list ready for subprocess."""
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


_ffmpeg_dir_cache: Optional[str] = None

def ffmpeg_location() -> Optional[str]:
    """
    Return the directory containing ffmpeg, for use with yt-dlp's
    --ffmpeg-location flag.

    WHY THIS EXISTS
    ───────────────
    yt-dlp uses ffmpeg internally for --download-sections (even for
    video-only DASH streams — it needs ffmpeg to cut at keyframes).
    yt-dlp searches its own PATH for ffmpeg, which on Windows typically
    doesn't include the imageio-ffmpeg bundle directory.  Passing
    --ffmpeg-location tells yt-dlp exactly where to find ffmpeg so it
    never fails with "ffmpeg is not installed".

    Returns None if ffmpeg cannot be located (yt-dlp will use its own PATH).
    """
    global _ffmpeg_dir_cache
    if _ffmpeg_dir_cache is not None:
        return _ffmpeg_dir_cache

    ffmpeg_exe = find_tool("ffmpeg")
    if not ffmpeg_exe:
        return None

    # find_tool returns a list like ["/path/to/ffmpeg"] or ["ffmpeg"]
    # NOTE: pass the full exe path, NOT the parent directory.
    # yt-dlp accepts either a dir or full path via --ffmpeg-location.
    # Passing the dir fails when imageio-ffmpeg uses a versioned name like
    # ffmpeg-win-x86_64-v7.1.exe — yt-dlp searches for ffmpeg.exe and finds nothing.
    exe_path = Path(ffmpeg_exe[0])
    if exe_path.exists():
        _ffmpeg_dir_cache = str(exe_path)
        return _ffmpeg_dir_cache

    # Bare name fallback — let yt-dlp find it itself
    return None


def ytdlp_with_ffmpeg() -> list[str]:
    """
    Return yt-dlp command with --ffmpeg-location prepended if resolvable.
    Use for any yt-dlp call that may internally invoke ffmpeg
    (--download-sections, merging, post-processing).
    """
    base = ytdlp_cmd()
    loc  = ffmpeg_location()
    if loc:
        return base + ["--ffmpeg-location", loc]
    return base


def check_tools() -> dict:
    """
    Verify that ffmpeg, ffprobe and yt-dlp are reachable.

    Returns a dict:
      {
        "ffmpeg":         bool,
        "ffprobe":        bool,
        "yt-dlp":         bool,
        "imageio_ffmpeg": bool,
        "ffmpeg_path":    str | None,
        "errors":         [str, …],
      }
    """
    results: dict = {
        "ffmpeg": False, "ffprobe": False,
        "yt-dlp": False, "imageio_ffmpeg": False,
        "ffmpeg_path": None, "errors": [],
    }

    # imageio-ffmpeg
    try:
        import imageio_ffmpeg
        p = imageio_ffmpeg.get_ffmpeg_exe()
        results["imageio_ffmpeg"] = True
        results["ffmpeg_path"]    = str(p)
        print(f"[VideoLoader] imageio-ffmpeg: {p}")
    except Exception:
        results["errors"].append("imageio-ffmpeg not installed — run: pip install imageio-ffmpeg")

    # ffmpeg / ffprobe
    for tool in ("ffmpeg", "ffprobe"):
        cmd = find_tool(tool) + ["-version"]
        try:
            r  = subprocess.run(cmd, capture_output=True, timeout=8)
            ok = r.returncode == 0
        except Exception:
            ok = False
        results[tool] = ok
        if not ok:
            msg = (
                f"{tool} not found — "
                + ("install via: pip install imageio-ffmpeg" if tool == "ffmpeg"
                   else "optional, ffmpeg covers its role")
            )
            results["errors"].append(msg)
            print(f"[VideoLoader] ⚠  {msg}")

    # yt-dlp
    try:
        r = subprocess.run(ytdlp_cmd() + ["--version"], capture_output=True, timeout=8)
        results["yt-dlp"] = r.returncode == 0
    except Exception:
        results["yt-dlp"] = False
    if not results["yt-dlp"]:
        msg = "yt-dlp not found — run: pip install yt-dlp"
        results["errors"].append(msg)
        print(f"[VideoLoader] ⚠  {msg}")

    # ffmpeg-location — directory yt-dlp will use for --download-sections
    loc = ffmpeg_location()
    results["ffmpeg_location"] = loc
    if not loc:
        msg = ("ffmpeg directory not found for yt-dlp — chunk downloads will fail. "
               "Run: pip install imageio-ffmpeg  or add ffmpeg to PATH")
        results["errors"].append(msg)
        print(f"[VideoLoader] ⚠  {msg}")
    else:
        print(f"[VideoLoader] ffmpeg location for yt-dlp: {loc}")

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# YouTube helpers
# ═══════════════════════════════════════════════════════════════════════════════

# In-process cache so we don't call yt-dlp twice per server request
_stream_url_cache: dict[str, str] = {}


def get_stream_url(
    video_id: str,
    quality: str = "best[height<=720]",
    use_cache: bool = True,
) -> Optional[str]:
    """
    Return a direct streamable URL for a YouTube video (valid ~6h).

    Args:
      video_id  : YouTube video ID (e.g. "dQw4w9WgXcQ")
      quality   : yt-dlp format selector — see yt-dlp docs
      use_cache : if True, reuse the URL obtained in the same process run

    Common quality strings:
      "best[height<=720]"   default — 720p
      "best[height<=480]"   lower bandwidth
      "best[height<=1080]"  full HD (large file, slower extraction)
      "bestaudio"           audio only — not useful for frame extraction
    """
    cache_key = f"{video_id}|{quality}"
    if use_cache and cache_key in _stream_url_cache:
        return _stream_url_cache[cache_key]

    print(f"[VideoLoader] Getting stream URL for {video_id} ({quality})…")
    url_yt = f"https://www.youtube.com/watch?v={video_id}"
    cmd    = ytdlp_cmd() + ["--no-warnings", "-g", "-f", quality, url_yt]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=40)
        if r.returncode == 0 and r.stdout.strip():
            url = r.stdout.strip().splitlines()[0]
            if use_cache:
                _stream_url_cache[cache_key] = url
            print("[VideoLoader] Stream URL obtained")
            return url
        print(f"[VideoLoader] yt-dlp error: {r.stderr[:300]}")
    except Exception as e:
        print(f"[VideoLoader] get_stream_url failed: {e}")
    return None


# Preferred quality order for scan operations — lowest bitrate that is still
# decodable and large enough for scoreboard OCR (we scale to WIDTH_LOW anyway)
_SCAN_QUALITY_PREFS = [
    "best[height<=360][ext=mp4]",
    "best[height<=360]",
    "best[height<=480][ext=mp4]",
    "best[height<=480]",
    "worst[ext=mp4]",
    "worst",
    "best[height<=720]",
]


def get_stream_url_scan(video_id: str) -> Optional[str]:
    """
    Return the lowest-bitrate stream URL suitable for frame scanning.

    WHY THIS EXISTS
    ───────────────
    Each `extract_frame_array` call opens a new TCP connection to the CDN and
    must download enough compressed video data to decode one keyframe.

    At 720p (~3 Mbps) that is ~1–2 MB per random seek → ~1–2s of download
    before ffmpeg produces a single frame.

    At 360p (~400 kbps) the same seek costs ~100–200 KB → ~100–200ms.

    For scan operations (phase 2 binary search, phase 3 boundary detection)
    we scale the frame down to WIDTH_LOW=640px anyway, so a 360p source gives
    the same OCR quality at 8–15× less download per seek.

    The URL is cached in-process exactly like get_stream_url().
    Falls back through quality levels until one succeeds, then falls back to
    the standard 720p URL if nothing lower is available.
    """
    for quality in _SCAN_QUALITY_PREFS:
        url = get_stream_url(video_id, quality)
        if url:
            print(f"[VideoLoader] Scan URL: {quality}")
            return url
    print("[VideoLoader] get_stream_url_scan: falling back to 720p")
    return get_stream_url(video_id)


# ═══════════════════════════════════════════════════════════════════════════════
# VideoChunkBuffer — pipelined chunk download + fast local frame extraction
# ═══════════════════════════════════════════════════════════════════════════════
#
# WHY CHUNKS BEAT STREAM SEEKING AT ANY RESOLUTION
# ─────────────────────────────────────────────────
# ffmpeg -ss X -i YOUTUBE_URL  (old approach — random seek into stream):
#   Must download compressed video from the nearest GOP keyframe all the way
#   to position X before decoding one frame.  For a 2-hour 1080p stream this
#   is typically 5–20 MB per seek → 5–15s per frame.
#
# VideoChunkBuffer (new approach):
#   1. yt-dlp --download-sections "*start-end" fetches ONLY the bytes for
#      a known time window using HTTP range requests — sequential, predictable.
#   2. Once a chunk is local, ANY frame inside it costs ~5ms (local ffmpeg seek).
#   3. Multiple chunks download in parallel (download_workers).
#   4. OCR of one batch overlaps with download of the next (pipeline).
#
#   At 1080p, a 60s chunk ≈ 30 MB → 3–6s download.
#   Local extraction from that chunk: 0.005s per frame.
#   Binary search within the chunk (5 steps): 5 × 0.005s = 0.025s.
#   Compare: old binary search (5 steps): 5 × 8s = 40s.
#
# CONFIGURATION
# ─────────────
#   chunk_duration_s  — seconds of video per downloaded chunk
#     30s  = ~15 MB at 1080p  good for tight binary search
#     60s  = ~30 MB           good balance for phase 2 (default)
#    120s  = ~60 MB           good for dense scans (phase 4)
#   download_workers  — how many yt-dlp processes to run in parallel
#     4 = default, good for typical broadband
#     8 = faster if bandwidth allows

import tempfile     as _tempfile
import threading    as _threading
import queue        as _queue
from collections   import OrderedDict

# Default quality — use best ≤1080p mp4 for compatibility; override for 1440p
SEGMENT_QUALITY_DEFAULT = (
    "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]"
    "/best[height<=1080][ext=mp4]"
    "/best[height<=1080]"
    "/best[ext=mp4]"
    "/best"
)

# ── OCR chunk quality — VIDEO-ONLY, no audio, no DASH merge ──────────────────
#
# WHY VIDEO-ONLY (no "+bestaudio"):
#   Audio is never used for frame extraction. Skipping it halves the download
#   size at 720p (video-only ≈ 1.5 Mbps vs combined ≈ 3 Mbps) AND eliminates
#   the ffmpeg merge step. SEGMENT_QUALITY_DEFAULT uses "bestvideo+bestaudio"
#   which writes temp files before merging — if the merge fails the expected
#   output file never appears → ok=False → every probe returns None silently.
#
#   "bestvideo[height<=720]" = video-only DASH stream.  One file, no merge.
#
# RESOLUTION PRESETS — import and use whichever you need:
#   OCR_CHUNK_QUALITY_720  720p video-only  ← default, best OCR accuracy
#   OCR_CHUNK_QUALITY_480  480p video-only  ← faster download, still fine for OCR
#   OCR_CHUNK_QUALITY_360  360p video-only  ← fastest, may blur small scoreboard text
#
# To change the default globally, edit the OCR_CHUNK_QUALITY alias at the end.
# To override per-call: VideoChunkBuffer(video_id, quality=OCR_CHUNK_QUALITY_480)

OCR_CHUNK_QUALITY_720 = (
    "bestvideo[height<=720][ext=mp4]"   # 720p video-only DASH mp4  ← preferred
    "/bestvideo[height<=720]"           # 720p video-only, any container
    "/best[height<=720][ext=mp4]"       # 720p pre-merged (rare fallback, no separate audio)
    "/best[height<=720]"
    "/best[ext=mp4]"
    "/best"
)

OCR_CHUNK_QUALITY_480 = (
    "bestvideo[height<=480][ext=mp4]"
    "/bestvideo[height<=480]"
    "/best[height<=480][ext=mp4]"
    "/best[height<=480]"
    "/best[ext=mp4]"
    "/best"
)

OCR_CHUNK_QUALITY_360 = (
    "bestvideo[height<=360][ext=mp4]"
    "/bestvideo[height<=360]"
    "/best[height<=360][ext=mp4]"
    "/best[height<=360]"
    "/best[ext=mp4]"
    "/best"
)

# ── Change this one line to switch the default resolution globally ────────────
OCR_CHUNK_QUALITY = OCR_CHUNK_QUALITY_720

SEGMENT_CLIP_DURATION = 8   # kept for backward compat with extract_frame_via_segment


class VideoChunkBuffer:
    """
    Download video chunks in parallel and provide fast local frame extraction.

    Usage
    ─────
        buf = VideoChunkBuffer(video_id, quality="best[height<=1080][ext=mp4]",
                               chunk_duration_s=60, download_workers=4)

        # Pre-request chunks for a list of timestamps
        buf.prefetch([1800.0, 2400.0, 3600.0, 4200.0])

        # Extract a frame (blocks until the chunk is ready)
        img = buf.extract_frame(1800.0, width=640)

        # Extract many frames from timestamps — downloads in parallel,
        # returns {ts: np.ndarray | None}
        frames = buf.extract_frames([1800.0, 2400.0, 3600.0], width=640)

        # Always close when done to free temp files
        buf.close()

        # Or use as context manager
        with VideoChunkBuffer(video_id) as buf:
            frames = buf.extract_frames(timestamps)

    Attributes
    ──────────
    chunk_duration_s : float
        Seconds of video in each downloaded chunk.  Larger = fewer downloads
        (better for dense sequential access), more RAM/disk per chunk.
        Default 60s.  Recommended: 30–120s.

    download_workers : int
        Maximum number of parallel yt-dlp download processes.
        Default 4.  Set to 1 to disable parallelism.

    max_cached_chunks : int
        Maximum number of chunk files to keep on disk simultaneously.
        Oldest chunks are deleted when the cache is full.
        Default 12.  Increase if you have plenty of disk space.

    quality : str
        yt-dlp format selector.  Default: best ≤1080p mp4.
        Set to "best[height<=1440][ext=mp4]/best[height<=1440]" for 1440p.
    """

    def __init__(
        self,
        video_id: str,
        quality:          str   = SEGMENT_QUALITY_DEFAULT,
        chunk_duration_s: float = 60.0,
        download_workers: int   = 4,
        max_cached_chunks: int  = 12,
    ):
        self.video_id          = video_id
        self.quality           = quality
        self.chunk_duration_s  = chunk_duration_s
        self.download_workers  = download_workers
        self.max_cached_chunks = max_cached_chunks

        # chunk_key → Path of downloaded .mp4  (OrderedDict for LRU)
        self._cache: OrderedDict[float, Path] = OrderedDict()
        self._lock        = _threading.Lock()

        # Pending downloads: set of chunk_keys currently being downloaded
        self._in_flight: set[float] = set()
        self._done_events: dict[float, _threading.Event] = {}

        self._executor    = None   # created lazily
        self._tmpdir      = Path(_tempfile.mkdtemp(prefix="vcb_"))
        self._closed      = False

    # ── Public API ──────────────────────────────────────────────────────────

    def ts_to_chunk_key(self, ts: float) -> float:
        """Return the start timestamp of the chunk that contains ts."""
        return float(int(ts / self.chunk_duration_s) * self.chunk_duration_s)

    def chunk_contains(self, chunk_key: float, ts: float) -> bool:
        return chunk_key <= ts < chunk_key + self.chunk_duration_s

    def prefetch(self, timestamps: list, progress_cb=None) -> None:
        """
        Start downloading all chunks needed to cover timestamps.
        Returns immediately; downloads run in background threads.

        progress_cb(done, total, chunk_key) — optional, called as each chunk
        download completes.
        """
        keys = sorted(set(self.ts_to_chunk_key(ts) for ts in timestamps))
        self._ensure_executor()
        for key in keys:
            self._submit_download(key, progress_cb)

    def extract_frame(self, ts: float, width: int = WIDTH_LOW,
                      progress_cb=None) -> Optional[np.ndarray]:
        """
        Return the frame at ts as a numpy BGR array.
        Downloads the chunk if not already cached (blocks until done).
        """
        import cv2 as _cv2
        chunk_key = self.ts_to_chunk_key(ts)
        chunk_path = self._get_chunk(chunk_key, progress_cb)
        if chunk_path is None:
            return None

        offset = ts - chunk_key
        cmd = find_tool("ffmpeg") + [
            "-y", "-ss", f"{offset:.3f}", "-i", str(chunk_path),
            "-frames:v", "1", "-vf", f"scale={width}:-1",
            "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=15)
            if r.returncode != 0 or not r.stdout:
                return None
            arr = np.frombuffer(r.stdout, dtype=np.uint8)
            return _cv2.imdecode(arr, _cv2.IMREAD_COLOR)
        except Exception as e:
            print(f"[VCB] extract_frame error at {ts:.1f}s: {e}")
            return None

    def extract_frames(self, timestamps: list, width: int = WIDTH_LOW,
                       progress_cb=None) -> dict:
        """
        Extract frames for all timestamps in parallel.
        Downloads missing chunks in parallel first, then extracts locally.

        Returns {ts: np.ndarray | None}.

        progress_cb(done, total, ts, got_frame) — called as each frame resolves.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        # Kick off all chunk downloads in parallel
        self.prefetch(timestamps, progress_cb=None)

        results = {}
        total   = len(timestamps)
        done_n  = [0]

        def _get_one(ts):
            img = self.extract_frame(ts, width, progress_cb=None)
            return ts, img

        with ThreadPoolExecutor(max_workers=min(self.download_workers * 2, 16)) as ex:
            futs = {ex.submit(_get_one, float(ts)): ts for ts in timestamps}
            for fut in as_completed(futs):
                ts_val = futs[fut]
                try:
                    ts_r, img = fut.result()
                    results[ts_r] = img
                except Exception:
                    results[ts_val] = None
                done_n[0] += 1
                if progress_cb:
                    progress_cb(done_n[0], total, ts_val, results.get(ts_val) is not None)

        return results

    def is_cached(self, ts: float) -> bool:
        """Return True if the chunk covering ts is already downloaded."""
        key = self.ts_to_chunk_key(ts)
        with self._lock:
            return key in self._cache

    def close(self) -> None:
        """Delete all temp files and shut down the executor."""
        if self._closed:
            return
        self._closed = True
        if self._executor:
            self._executor.shutdown(wait=False)
        try:
            import shutil
            shutil.rmtree(self._tmpdir, ignore_errors=True)
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # ── Internal ────────────────────────────────────────────────────────────

    def _ensure_executor(self):
        if self._executor is None:
            from concurrent.futures import ThreadPoolExecutor
            self._executor = ThreadPoolExecutor(
                max_workers=self.download_workers,
                thread_name_prefix="vcb_dl")

    def _submit_download(self, chunk_key: float, progress_cb=None):
        """Queue a chunk download if not already cached or in-flight."""
        with self._lock:
            if chunk_key in self._cache:
                return
            if chunk_key in self._in_flight:
                return
            self._in_flight.add(chunk_key)
            evt = _threading.Event()
            self._done_events[chunk_key] = evt

        self._ensure_executor()
        self._executor.submit(self._download_chunk, chunk_key, progress_cb)

    def _download_chunk(self, chunk_key: float, progress_cb=None):
        """Worker: download one chunk and add to cache."""
        chunk_start = chunk_key
        chunk_end   = chunk_key + self.chunk_duration_s
        out_path    = self._tmpdir / f"chunk_{int(chunk_key)}.mp4"

        ok = False
        tried_qualities = [self.quality]

        # If the configured quality contains "+" (DASH merge), add a
        # single-stream fallback so we never silently produce no file.
        if "+" in self.quality:
            tried_qualities.append(OCR_CHUNK_QUALITY)

        for attempt, quality in enumerate(tried_qualities):
            try:
                cmd = ytdlp_with_ffmpeg() + [
                    f"https://www.youtube.com/watch?v={self.video_id}",
                    "-f",                  quality,
                    "--download-sections", f"*{chunk_start:.1f}-{chunk_end:.1f}",
                    # NOTE: --force-keyframes-at-cuts removed intentionally.
                    # It requires ffmpeg to re-encode the cut point — without it
                    # yt-dlp returns rc=0 but writes an empty file.
                    # For OCR we only need a frame near the timestamp, not a
                    # frame-perfect cut, so imprecise keyframe alignment is fine.
                    "-o",                  str(out_path),
                    "--no-warnings",
                    "--no-playlist",
                ]
                r = subprocess.run(cmd, capture_output=True, timeout=120)

                # yt-dlp with merged formats may write a temp file with a
                # different extension before merging.  Detect that case.
                if r.returncode != 0:
                    err_snippet = r.stderr.decode(errors='replace')[-400:]
                    print(f"[VCB] chunk@{chunk_key:.0f}s attempt {attempt+1} "
                          f"failed (rc={r.returncode}): {err_snippet}")
                    continue

                # Check expected output file
                if out_path.exists() and out_path.stat().st_size > 2000:
                    ok = True
                    break

                # Merged-format fallback: look for yt-dlp temp files and
                # rename the largest one to out_path
                pattern = f"chunk_{int(chunk_key)}"
                candidates = [
                    p for p in self._tmpdir.iterdir()
                    if p.stem.startswith(pattern) and p.suffix in ('.mp4', '.mkv', '.webm')
                    and p != out_path and p.stat().st_size > 2000
                ]
                if candidates:
                    best = max(candidates, key=lambda p: p.stat().st_size)
                    best.rename(out_path)
                    print(f"[VCB] chunk@{chunk_key:.0f}s: renamed {best.name} → {out_path.name}")
                    ok = True
                    break

                print(f"[VCB] chunk@{chunk_key:.0f}s attempt {attempt+1}: "
                      f"output file missing or too small after rc=0 "
                      f"(quality={quality[:40]})")

            except subprocess.TimeoutExpired:
                print(f"[VCB] chunk@{chunk_key:.0f}s: download timeout (attempt {attempt+1})")
            except Exception as e:
                print(f"[VCB] chunk@{chunk_key:.0f}s: download error: {e}")

        if not ok:
            print(f"[VCB] chunk@{chunk_key:.0f}s: ALL {len(tried_qualities)} quality "
                  f"attempt(s) failed — this timestamp will return no-clock")

        with self._lock:
            self._in_flight.discard(chunk_key)
            evt = self._done_events.pop(chunk_key, None)
            if ok:
                self._cache[chunk_key] = out_path
                self._cache.move_to_end(chunk_key)
                self._evict_if_needed()
            if evt:
                evt.set()

        if ok and progress_cb:
            try:
                progress_cb(chunk_key)
            except Exception:
                pass

    def _get_chunk(self, chunk_key: float, progress_cb=None) -> Optional[Path]:
        """Return cached path, or block until download completes."""
        with self._lock:
            if chunk_key in self._cache:
                self._cache.move_to_end(chunk_key)
                return self._cache[chunk_key]
            evt = self._done_events.get(chunk_key)

        if evt is None:
            # Not in-flight — start it now (synchronous path)
            self._submit_download(chunk_key, progress_cb)
            with self._lock:
                evt = self._done_events.get(chunk_key)

        if evt:
            evt.wait(timeout=120)

        with self._lock:
            return self._cache.get(chunk_key)

    def _evict_if_needed(self):
        """Delete oldest chunks when cache is full. Must hold self._lock."""
        while len(self._cache) > self.max_cached_chunks:
            old_key, old_path = self._cache.popitem(last=False)
            try:
                old_path.unlink(missing_ok=True)
            except Exception:
                pass


# ── Convenience function — backward-compatible single-frame download ─────────

def extract_frame_via_segment(
    video_id: str,
    ts_s: float,
    width: int = _DEFAULT_WIDTH,
    quality: str = SEGMENT_QUALITY_DEFAULT,
    clip_duration: float = SEGMENT_CLIP_DURATION,
    timeout: int = 40,
) -> Optional[np.ndarray]:
    """
    Extract one frame at ts_s by downloading only the surrounding clip.

    Thin wrapper around VideoChunkBuffer for one-off use.  For batch or
    repeated access, create a VideoChunkBuffer directly so chunks are reused.
    """
    with VideoChunkBuffer(video_id, quality=quality,
                          chunk_duration_s=max(clip_duration, 15.0),
                          download_workers=1) as buf:
        return buf.extract_frame(ts_s, width=width)


def get_video_duration(stream_url: str) -> float:
    """
    Return video duration in seconds by probing the stream with ffmpeg.

    Parses the 'Duration: HH:MM:SS.ss' line from ffmpeg stderr.
    Falls back to 7200s (2 hours) if parsing fails.
    """
    try:
        cmd = find_tool("ffmpeg") + ["-i", stream_url]
        r   = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        # Duration line appears in stderr even when ffmpeg exits with error
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", r.stderr)
        if m:
            h, mn, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
            dur = h * 3600 + mn * 60 + s
            if dur > 0:
                print(f"[VideoLoader] Duration: {dur/60:.1f}min")
                return dur
    except Exception as e:
        print(f"[VideoLoader] duration probe failed: {e}")
    print("[VideoLoader] Could not determine duration — assuming 2h")
    return 7200.0


# ═══════════════════════════════════════════════════════════════════════════════
# Frame cache helpers
# ═══════════════════════════════════════════════════════════════════════════════

def frames_dir(video_id: str) -> Path:
    """Return (and create) the directory that holds saved frames for a video."""
    d = FRAMES_DIR / video_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def frame_path(video_id: str, ts_s: float, width: int = _DEFAULT_WIDTH) -> Path:
    """
    Canonical path for a cached frame file.

    Width is encoded in the filename so frames at different resolutions
    don't collide:  data/frames/<video_id>/<ts_s>_w<width>.jpg
    Default width (WIDTH_MEDIUM = 1280) omits the suffix for backwards
    compatibility with frames saved by earlier module versions.
    """
    if width == _DEFAULT_WIDTH:
        return frames_dir(video_id) / f"{ts_s:.1f}.jpg"
    return frames_dir(video_id) / f"{ts_s:.1f}_w{width}.jpg"


def list_cached_frames(video_id: str) -> list[dict]:
    """
    Return metadata for every cached frame belonging to video_id.

    Each entry:  {ts_s, path, url, width}
    Sorted by timestamp ascending.
    """
    fd = frames_dir(video_id)
    results = []
    for f in sorted(fd.glob("*.jpg")):
        # Parse stem: "120.0" or "120.0_w640"
        stem = f.stem
        m    = re.fullmatch(r"(\d+\.\d+)(?:_w(\d+))?", stem)
        if not m:
            continue
        try:
            ts_s  = float(m.group(1))
            width = int(m.group(2)) if m.group(2) else _DEFAULT_WIDTH
            results.append({
                "ts_s":  ts_s,
                "width": width,
                "path":  str(f),
                "url":   f"/data/frames/{video_id}/{f.name}",
            })
        except ValueError:
            continue
    return results


def cached_frame_array(video_id: str, ts_s: float,
                       width: int = _DEFAULT_WIDTH) -> Optional[np.ndarray]:
    """
    Load a previously cached frame from disk into a numpy BGR array.
    Returns None if the frame has not been saved yet.
    """
    import cv2
    fp = frame_path(video_id, ts_s, width)
    if not fp.exists() or fp.stat().st_size < 500:
        return None
    img = cv2.imread(str(fp))
    return img   # may still be None if file is corrupt


# ═══════════════════════════════════════════════════════════════════════════════
# Single-frame extraction
# ═══════════════════════════════════════════════════════════════════════════════

def extract_frame(
    stream_url: str,
    ts_s: float,
    video_id: str,
    width: int = _DEFAULT_WIDTH,
    jpeg_quality: int = 3,   # ffmpeg -q:v  (1=best, 31=worst)
    timeout: int = 20,
) -> Optional[Path]:
    """
    Extract a single frame at ts_s and save it to disk as JPEG.

    Returns the Path of the saved file, or None on failure.
    The call is idempotent: if the file already exists and looks valid
    (> 2 KB) it is returned immediately without re-running ffmpeg.

    Args:
      stream_url    : direct URL returned by get_stream_url()
      ts_s          : timestamp in seconds
      video_id      : used to build the cache directory path
      width         : output width in pixels (height auto-scaled, aspect kept)
      jpeg_quality  : ffmpeg -q:v value — lower = better quality / larger file
      timeout       : subprocess timeout in seconds
    """
    fp = frame_path(video_id, ts_s, width)
    if fp.exists() and fp.stat().st_size > 2000:
        return fp   # cache hit

    cmd = find_tool("ffmpeg") + [
        "-y",
        "-ss", f"{ts_s:.2f}",
        "-i",  stream_url,
        "-frames:v", "1",
        "-vf", f"scale={width}:-1",
        "-q:v", str(jpeg_quality),
        str(fp),
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout)
        if r.returncode != 0:
            err = r.stderr.decode(errors="replace")[-400:]
            print(f"[VideoLoader] ffmpeg failed at {ts_s:.1f}s: {err}")
            return None
    except subprocess.TimeoutExpired:
        print(f"[VideoLoader] ffmpeg timeout at {ts_s:.1f}s")
        return None
    except FileNotFoundError:
        print("[VideoLoader] ✗ ffmpeg not found — pip install imageio-ffmpeg")
        return None
    except Exception as e:
        print(f"[VideoLoader] extract_frame error: {e}")
        return None

    return fp if (fp.exists() and fp.stat().st_size > 2000) else None


def extract_frame_array(
    stream_url: str,
    ts_s: float,
    width: int = _DEFAULT_WIDTH,
    timeout: int = 20,
) -> Optional[np.ndarray]:
    """
    Extract a single frame directly into a numpy BGR array — no disk I/O.

    Faster than extract_frame() for pipelines that don't need persistent
    files. Uses ffmpeg's image2pipe/mjpeg output to avoid temp files.

    HTTP keep-alive flags (-multiple_requests 1, -reconnect 1) are passed
    so the underlying TCP connection to the CDN can be reused between calls
    when the OS/CDN permits it, reducing per-frame connection overhead.

    Returns None on any failure.
    """
    import cv2

    # Detect whether stream_url is an HTTP(S) source so we only add the
    # network flags when they are relevant (they are harmless for local files
    # but clutter the command for non-HTTP sources).
    is_http = stream_url.startswith("http://") or stream_url.startswith("https://")
    http_opts = [
        "-reconnect",          "1",
        "-reconnect_streamed", "1",
        "-reconnect_delay_max","5",
        "-multiple_requests",  "1",
    ] if is_http else []

    cmd = find_tool("ffmpeg") + http_opts + [
        "-y",
        "-ss", f"{ts_s:.2f}",
        "-i",  stream_url,
        "-frames:v", "1",
        "-vf", f"scale={width}:-1",
        "-f",  "image2pipe",
        "-vcodec", "mjpeg",
        "pipe:1",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout)
        if r.returncode != 0 or not r.stdout:
            return None
        arr = np.frombuffer(r.stdout, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img
    except subprocess.TimeoutExpired:
        print(f"[VideoLoader] extract_frame_array timeout at {ts_s:.1f}s")
        return None
    except Exception as e:
        print(f"[VideoLoader] extract_frame_array error: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# Frame streaming — faster-than-realtime batch extraction
# ═══════════════════════════════════════════════════════════════════════════════

def stream_frames(
    stream_url: str,
    start_ts: float = 0.0,
    end_ts:   float = 7200.0,
    step_s:   float = 30.0,
    width:    int   = _DEFAULT_WIDTH,
    timeout:  int   = 20,
    save_to_video_id: Optional[str] = None,
) -> Generator[tuple[float, np.ndarray], None, None]:
    """
    Yield (ts_s, frame_array) pairs for every step_s seconds in [start_ts, end_ts].

    This is the backbone for all scan loops — it replaces manual while-loops
    in module_04/module_05 with a clean iterator.

    Each frame is extracted by a fresh ffmpeg call so the order is guaranteed
    and seeking is exact (no drift). Multiple frames can be in-flight via the
    caller's own loop; there is no internal threading here — keep it simple.

    Args:
      stream_url        : direct stream URL (from get_stream_url)
      start_ts          : first frame timestamp (seconds)
      end_ts            : last frame timestamp (seconds, inclusive)
      step_s            : interval between frames (seconds)
      width             : output frame width in pixels
      timeout           : per-frame ffmpeg timeout (seconds)
      save_to_video_id  : if set, also save each frame to disk under this ID

    Yields:
      (ts_s, np.ndarray)  — ts_s is the requested timestamp, array is BGR

    On extraction failure the frame is skipped (nothing yielded for that ts).

    Example:
      for ts, frame in stream_frames(url, 0, duration, step_s=30, width=WIDTH_LOW):
          result = detect_overlay_region(frame)
    """
    ts = start_ts
    while ts <= end_ts:
        if save_to_video_id:
            # Save to disk and load back — ensures cache is populated
            fp = extract_frame(stream_url, ts, save_to_video_id, width, timeout=timeout)
            if fp is not None:
                img = cached_frame_array(save_to_video_id, ts, width)
                if img is not None:
                    yield ts, img
        else:
            img = extract_frame_array(stream_url, ts, width, timeout=timeout)
            if img is not None:
                yield ts, img
        ts = round(ts + step_s, 3)  # round avoids float drift


def stream_frames_batch(
    stream_url: str,
    timestamps: list[float],
    width:  int = _DEFAULT_WIDTH,
    timeout: int = 20,
    save_to_video_id: Optional[str] = None,
) -> Generator[tuple[float, np.ndarray], None, None]:
    """
    Like stream_frames() but for an explicit list of timestamps instead of
    a regular interval.  Useful for PBP-guided sampling where timestamps are
    irregular.

    Yields (ts_s, np.ndarray) for each timestamp that extracts successfully.
    """
    for ts in timestamps:
        if save_to_video_id:
            fp = extract_frame(stream_url, ts, save_to_video_id, width, timeout=timeout)
            if fp is not None:
                img = cached_frame_array(save_to_video_id, ts, width)
                if img is not None:
                    yield ts, img
        else:
            img = extract_frame_array(stream_url, ts, width, timeout=timeout)
            if img is not None:
                yield ts, img


# ═══════════════════════════════════════════════════════════════════════════════
# Convenience wrapper: get stream URL + duration in one call
# ═══════════════════════════════════════════════════════════════════════════════

def open_video(
    video_id: str,
    quality: str = "best[height<=720]",
) -> tuple[Optional[str], float]:
    """
    Convenience: return (stream_url, duration_s) in one call.

    Returns (None, 0.0) if the stream URL cannot be obtained.

    Example:
      url, dur = open_video("dQw4w9WgXcQ")
      if not url:
          raise RuntimeError("Could not open video")
      for ts, frame in stream_frames(url, 0, dur, step_s=30):
          ...
    """
    url = get_stream_url(video_id, quality)
    if not url:
        return None, 0.0
    dur = get_video_duration(url)
    return url, dur
