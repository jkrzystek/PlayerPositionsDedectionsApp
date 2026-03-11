"""
Module 04 - Video Synchronisation  (Smart Edition)
==========================================================================

ALGORITHM OVERVIEW
──────────────────
Old approach: scan every 4 seconds → 1836 frame extractions for 2h video.
New approach: 3 targeted phases → ~80-150 extractions total.

Phase 1  Find game area  (~10 frames)
  Skip to 25%, 35%, 45%, 55%, 65%, 75% of video.
  At each point try to read a clock. Stop when we find one.
  Result: rough video timestamp where the game is active.
  Handles pre-game streams that can start 30-60 min before tip-off.

Phase 2  Pinpoint each quarter start  (~40 frames)
  From the first clock hit, binary-search backward to find exact Q1 start.
  Then step forward ~12 min (600s game + stoppages) to find Q2, Q3, Q4.
  Each step uses binary search → quarter starts to ±15s accuracy.

Phase 3  PBP-guided precision sampling  (~3-5 frames per PBP anchor)
  For each PBP scoring event: compute expected video_ts from Phase 2 offset.
  Extract 3-5 frames around that timestamp, pick closest clock reading.
  Compute refined per-quarter offset using median of all matches.

OCR ROBUSTNESS
──────────────
Instead of OCR on the full frame (clock is tiny, ~3% of width):
  1. Try 4 strips: top-20%, bottom-20%, top-right-quadrant, bottom-right-quadrant
  2. Apply CLAHE contrast enhancement
  3. Try both normal and inverted (handles white-on-dark and dark-on-white clocks)
  4. Accept conf >= 0.15 (very permissive — MM:SS pattern itself validates the reading)

BATCH SAFETY
──────────────
All cache files keyed by video_id or game_id. Thread-safe: no shared mutable state.

OUTPUT FRAMES
──────────────
Selected frames saved to: data/frames/{video_id}/{ts_s:.1f}.jpg
Frame metadata saved to: data/cache/sync_{video_id}_frames.json

REQUIREMENTS
──────────────
  ffmpeg (in PATH) — reliable frame extraction from streaming URLs
  easyocr          — pip install easyocr
  GPU: conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia
"""

import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np

BASE_DIR   = Path(__file__).resolve().parent.parent
CACHE_DIR  = BASE_DIR / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ── constants ─────────────────────────────────────────────────────────────────
CLOCK_RE           = re.compile(r"\b(\d{1,2}):([0-5]\d)\b")
QUARTER_DURATION_S = 600   # 10-minute quarters
QUARTER_WITH_STOPS = 750   # typical time between quarter starts including stoppages
MAX_CLOCK_S        = 601
CLOCK_MIN_ACTIVE   = 5     # ignore 0:00-0:05 (pure end-of-quarter)
QUARTER_NEAR_START = 560   # remaining >= this = near start of quarter
OCR_CONF_MIN       = 0.12  # low — MM:SS regex filters false positives anyway
BINARY_DEPTH       = 7     # binary search: 2^7 = 128s initial range → 1s precision
ANCHOR_HALF_WIN    = 40    # ±40s search window per PBP anchor
ANCHOR_SAMPLES     = 5     # frames per anchor window
FRAME_W            = 1280  # ffmpeg output width (1280 = proper 720p, better OCR)


# ─── Tool path helpers ───────────────────────────────────────────────────────

def _find_tool(name: str) -> list:
    """
    Find ffmpeg/ffprobe executable. Search order:
      1. imageio-ffmpeg bundled binary  (pip install imageio-ffmpeg)
      2. Same dir as Python / Scripts / bin  (conda / pip envs)
      3. Common Windows paths  (C:/ffmpeg/bin etc.)
      4. shutil.which  (system PATH)
      5. Bare name fallback
    """
    import shutil
    py = Path(sys.executable)
    candidates: list[Path] = []

    # ── 1. imageio-ffmpeg ─────────────────────────────────────────────────────
    if name in ("ffmpeg", "ffprobe"):
        try:
            import imageio_ffmpeg
            ffmpeg_exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
            if name == "ffmpeg":
                candidates.append(ffmpeg_exe)
            else:
                # ffprobe lives next to ffmpeg in the same dir
                candidates.append(ffmpeg_exe.parent / "ffprobe.exe")
                candidates.append(ffmpeg_exe.parent / "ffprobe")
        except Exception:
            pass

    # ── 2. Conda / pip environment ────────────────────────────────────────────
    for folder in [py.parent, py.parent / "Scripts", py.parent / "bin"]:
        candidates += [folder / name, folder / f"{name}.exe"]

    # ── 3. Common Windows paths ───────────────────────────────────────────────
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

    # ── 4. shutil.which (system PATH) ────────────────────────────────────────
    which = shutil.which(name)
    if which:
        return [which]

    return [name]   # last resort — will raise FileNotFoundError if absent


def _ytdlp_cmd():
    py = Path(sys.executable)
    for c in [py.parent/"yt-dlp.exe", py.parent/"yt-dlp",
              py.parent/"Scripts"/"yt-dlp.exe", py.parent/"Scripts"/"yt-dlp"]:
        if c.exists():
            return [str(c)]
    return [sys.executable, "-m", "yt_dlp"]


def check_tools() -> dict:
    """
    Check availability of ffmpeg, ffprobe, yt-dlp and imageio-ffmpeg.
    Returns dict with bool per tool plus install hints.
    """
    import shutil
    results: dict = {"imageio_ffmpeg": False, "ffmpeg_path": None}

    # ── imageio-ffmpeg ────────────────────────────────────────────────────────
    try:
        import imageio_ffmpeg
        p = imageio_ffmpeg.get_ffmpeg_exe()
        results["imageio_ffmpeg"] = True
        results["ffmpeg_path"]    = str(p)
        print(f"[Sync] imageio-ffmpeg binary: {p}")
    except Exception:
        print("[Sync] imageio-ffmpeg not installed. Run: pip install imageio-ffmpeg")

    # ── ffmpeg (required) / ffprobe (optional — ffmpeg covers its role) ────────
    for tool in ("ffmpeg", "ffprobe"):
        cmd = _find_tool(tool) + ["-version"]
        try:
            r  = subprocess.run(cmd, capture_output=True, timeout=8)
            ok = r.returncode == 0
        except Exception:
            ok = False
        results[tool] = ok
        if not ok and tool == "ffmpeg":
            print(f"[Sync] ⚠  ffmpeg NOT FOUND.\n"
                  f"       Fix: pip install imageio-ffmpeg   ← installs binary automatically\n"
                  f"       Or download: https://ffmpeg.org/download.html → add bin/ to PATH")
        elif not ok and tool == "ffprobe":
            print(f"[Sync] ffprobe not found (optional — ffmpeg will be used instead)")
            results["ffprobe"] = False  # not fatal

    # ── yt-dlp ────────────────────────────────────────────────────────────────
    ytdlp = _ytdlp_cmd()
    try:
        r = subprocess.run(ytdlp + ["--version"], capture_output=True, timeout=8)
        results["yt-dlp"] = r.returncode == 0
    except Exception:
        results["yt-dlp"] = False
    if not results["yt-dlp"]:
        print("[Sync] ⚠  yt-dlp NOT FOUND. Run: pip install yt-dlp")

    return results




def get_stream_url(video_id: str, quality: str = "best[height<=720]") -> Optional[str]:
    """Return a direct streamable URL for a YouTube video (valid ~6h)."""
    print(f"[Sync] Getting stream URL for {video_id}...")
    cmd = _ytdlp_cmd() + ["--no-warnings", "-g", "-f", quality,
                          f"https://www.youtube.com/watch?v={video_id}"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=40)
        if r.returncode == 0 and r.stdout.strip():
            url = r.stdout.strip().split("\n")[0]
            print("[Sync] Stream URL obtained")
            return url
        print(f"[Sync] yt-dlp error: {r.stderr[:200]}")
    except Exception as e:
        print(f"[Sync] Stream URL error: {e}")
    return None


def get_video_duration(stream_url: str) -> float:
    """
    Return video duration in seconds.
    Uses ffmpeg -i (no ffprobe needed) — parses 'Duration: HH:MM:SS.ss' from stderr.
    Falls back to 7200s (2h) if parsing fails.
    """
    import re as _re
    try:
        # ffmpeg prints stream info to stderr; -f null /dev/null discards output quickly
        cmd = _find_tool("ffmpeg") + [
            "-v", "quiet", "-print_format", "json",
            # Actually use ffmpeg's format demuxer to get duration as JSON
            "-i", stream_url,
            "-f", "null", "-"
        ]
        # Simpler: just run ffmpeg -i and parse stderr Duration line
        cmd2 = _find_tool("ffmpeg") + ["-i", stream_url]
        r = subprocess.run(cmd2, capture_output=True, text=True, timeout=30)
        # Duration appears in stderr even on "error" exit
        m = _re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", r.stderr)
        if m:
            h, mn, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
            dur = h * 3600 + mn * 60 + s
            if dur > 0:
                print(f"[Sync] Video duration: {dur/60:.0f}min")
                return dur
    except Exception as e:
        print(f"[Sync] Duration probe failed: {e}")
    print("[Sync] Could not determine duration — assuming 2h")
    return 7200.0



# ─── Frame extraction ─────────────────────────────────────────────────────────

def frames_dir(video_id: str) -> Path:
    d = BASE_DIR / "data" / "frames" / video_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def frame_path(video_id: str, ts_s: float) -> Path:
    return frames_dir(video_id) / f"{ts_s:.1f}.jpg"


def extract_frame(stream_url: str, ts_s: float, video_id: str,
                  timeout: int = 20) -> Optional[Path]:
    """
    Extract a single frame at ts_s from stream_url via ffmpeg.
    Returns path to saved JPEG or None on failure.
    Skips extraction if file already exists.
    """
    fp = frame_path(video_id, ts_s)
    if fp.exists() and fp.stat().st_size > 2000:
        return fp
    cmd = _find_tool("ffmpeg") + [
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
            err = r.stderr.decode(errors='replace')[-300:] if r.stderr else ''
            print(f"[Sync] ffmpeg failed at {ts_s:.0f}s: {err}")
            return None
    except subprocess.TimeoutExpired:
        print(f"[Sync] ffmpeg timeout at {ts_s:.0f}s")
        return None
    except FileNotFoundError:
        print("[Sync] ✗ ffmpeg not found! Install ffmpeg and add to PATH.\n"
              "  Windows: download from https://ffmpeg.org/download.html\n"
              "  Then add C:/ffmpeg/bin to your system PATH.")
        return None
    except Exception as e:
        print(f"[Sync] ffmpeg error: {e}")
        return None
    return fp if (fp.exists() and fp.stat().st_size > 2000) else None


# ─── OCR ─────────────────────────────────────────────────────────────────────

_ocr_reader = None


def _get_ocr():
    global _ocr_reader
    if _ocr_reader is None:
        try:
            import easyocr
            print("[Sync] Loading EasyOCR model (first time ~10s)...")
            _ocr_reader = easyocr.Reader(["en"], gpu=True, verbose=False)
            print("[Sync] EasyOCR ready")
        except ImportError:
            print("[Sync] EasyOCR not installed. Run:  pip install easyocr")
            raise
    return _ocr_reader


def _parse_clock(text: str) -> Optional[int]:
    """Parse 'M:SS' or 'MM:SS' -> remaining seconds. Returns None if invalid."""
    m = CLOCK_RE.search(text.strip())
    if not m:
        return None
    total = int(m.group(1)) * 60 + int(m.group(2))
    if total > MAX_CLOCK_S:
        return None
    return total


def _preprocess_strip(strip_bgr):
    """
    Return list of image variants to try for OCR.
    Each variant is a numpy array (BGR or grayscale as 3-ch).
    """
    import cv2
    variants = []

    # 1. Original upscaled 3x
    h, w = strip_bgr.shape[:2]
    up = cv2.resize(strip_bgr, (w*3, h*3), interpolation=cv2.INTER_CUBIC)
    variants.append(up)

    # 2. Grayscale + CLAHE contrast enhancement
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(gray)
    variants.append(cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR))

    # 3. Inverted (handles white text on dark background)
    variants.append(cv2.bitwise_not(up))

    # 4. Binary threshold (sharp black/white)
    _, bw = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    variants.append(cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR))

    return variants


# ─── Overlay region detection ─────────────────────────────────────────────────

# ─── Overlay region detection ─────────────────────────────────────────────────

def detect_overlay_region(img_bgr: np.ndarray) -> Optional[dict]:
    """
    Detect broadcast graphics overlays by finding PERFECT RECTANGLES.

    Key insight: overlays have laser-straight edges that don't occur in real
    video frames (walls, players, floors all have irregular boundaries).
    Color/brightness is irrelevant — overlays can be black, white, red, etc.

    Algorithm:
      1. Canny edge detection
      2. HoughLinesP → find all long straight line segments
      3. Separate into horizontal / vertical groups
      4. Pair horizontal lines → candidate rectangle tops/bottoms
      5. Score each candidate by:
           - Total length of straight edges at top + bottom
           - Interior colour uniformity (solid-colour bg = overlay)
           - Vertical edge support at left/right boundaries
           - Position (frame edges score higher — most overlays touch an edge)
      6. Return best rectangle or None

    Returns:
      position    : rough position label ('bottom','top','bottom-center', etc.)
      bbox        : (x, y, w, h) pixels
      nbbox       : (nx, ny, nw, nh) normalised 0–1
      confidence  : 0–1
      all_rects   : list of all scored candidates for UI debug
    """
    import cv2

    H, W = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # ── 1. Canny edges ────────────────────────────────────────────────────────
    # Blur first to reduce noise; use fairly low thresholds so overlay edges
    # are definitely caught even if they're low-contrast.
    blur   = cv2.GaussianBlur(gray, (3, 3), 0)
    edges  = cv2.Canny(blur, 30, 90)

    # ── 2. Hough lines ────────────────────────────────────────────────────────
    # min_line_length: at least 6% of frame width — catches even small overlays
    # max_line_gap:    15px — allows a single edge with small breaks
    MIN_LINE = int(W * 0.06)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                            threshold=40,
                            minLineLength=MIN_LINE,
                            maxLineGap=15)
    if lines is None:
        return None

    # ── 3. Separate horizontal / vertical lines ───────────────────────────────
    h_lines: list = []   # (x1, y1, x2, y2, length, y_mean)
    v_lines: list = []

    for seg in lines[:, 0]:
        x1, y1, x2, y2 = seg
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        length = np.sqrt(dx*dx + dy*dy)
        angle  = np.degrees(np.arctan2(dy, dx))

        if angle < 10:           # horizontal (within 10°)
            y_m = (y1 + y2) / 2.0
            h_lines.append((min(x1,x2), y_m, max(x1,x2), y_m, length))
        elif angle > 80:         # vertical (within 10° of 90°)
            x_m = (x1 + x2) / 2.0
            v_lines.append((x_m, min(y1,y2), x_m, max(y1,y2), length))

    if len(h_lines) < 2:
        return None

    # ── 4. Cluster nearby horizontal lines into single edge bands ─────────────
    h_lines.sort(key=lambda l: l[1])   # sort by y

    def _cluster_h(lines, gap=8):
        """Merge lines within `gap` pixels vertically into one band."""
        bands: list = []
        cur_y, cur_segs = lines[0][1], [lines[0]]
        for seg in lines[1:]:
            if abs(seg[1] - cur_y) <= gap:
                cur_segs.append(seg)
            else:
                bands.append(cur_segs)
                cur_y, cur_segs = seg[1], [seg]
        bands.append(cur_segs)
        return bands

    h_bands = _cluster_h(h_lines)

    def _band_info(segs):
        """Summarise a band of co-linear horizontal segments."""
        y_m      = np.mean([s[1] for s in segs])
        total_px = sum(s[4] for s in segs)          # total covered px
        # Merged coverage along x axis
        spans = sorted([(s[0], s[2]) for s in segs])
        cov = 0; cx0, cx1 = spans[0]
        for a, b in spans[1:]:
            if a <= cx1 + 15:
                cx1 = max(cx1, b)
            else:
                cov += cx1 - cx0; cx0, cx1 = a, b
        cov += cx1 - cx0
        return {'y': y_m, 'total_px': total_px, 'cov': cov,
                'x_min': spans[0][0], 'x_max': cx1}

    bands = [_band_info(b) for b in h_bands]

    # ── 5. Pair bands to form candidate rectangles ────────────────────────────
    candidates = []

    # Score a rectangle
    def _score_rect(x0, y0, x1, y1, top_cov, bot_cov):
        bw, bh = x1 - x0, y1 - y0
        if bw < W * 0.05 or bh < 10 or bh > H * 0.50:
            return 0.0

        # ── a. Edge coverage (how much of top+bottom is a straight line)
        max_cov     = max(top_cov, bot_cov)
        edge_score  = min(1.0, max_cov / bw)

        # ── b. Interior uniformity (solid bg → low std dev per channel)
        crop = img_bgr[int(y0):int(y1), int(x0):int(x1)]
        if crop.size < 100:
            return 0.0
        # Sample a central strip (avoid logos at edges)
        cx0i = max(0, bw//4);  cx1i = min(bw, 3*bw//4)
        strip = crop[:, cx0i:cx1i]
        if strip.size == 0:
            return 0.0
        std_b = float(np.std(strip[:,:,0]))
        std_g = float(np.std(strip[:,:,1]))
        std_r = float(np.std(strip[:,:,2]))
        mean_std = (std_b + std_g + std_r) / 3.0
        # Lower std = more uniform bg = more likely overlay
        # Typical overlay bg: std < 40.  Court floor: std > 15 but less uniform
        # Walls/audience: std can be high
        unif_score = max(0.0, 1.0 - mean_std / 80.0)

        # ── c. Vertical edge support (left / right boundary lines exist)
        PAD = int(W * 0.03)
        v_left  = sum(1 for v in v_lines
                      if abs(v[0] - x0) < PAD
                      and v[1] <= y0 + bh * 0.3
                      and v[2] >= y1 - bh * 0.3)
        v_right = sum(1 for v in v_lines
                      if abs(v[0] - x1) < PAD
                      and v[1] <= y0 + bh * 0.3
                      and v[2] >= y1 - bh * 0.3)
        v_score = min(1.0, (v_left + v_right) * 0.5)

        # ── d. Text presence: interior must have SOME edge activity (text)
        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        interior_edges = float(np.mean(cv2.Canny(gray_crop, 40, 120) > 0))
        # Expect 2–30% edge pixels inside (text without full noise)
        text_score = 1.0 if 0.01 < interior_edges < 0.35 else 0.3

        # ── e. Position bonus (touching frame edge = likely overlay)
        edge_bonus = 0.0
        if y0 <= H * 0.12:            edge_bonus = 0.3   # top edge
        elif y1 >= H * 0.85:          edge_bonus = 0.3   # bottom edge
        elif x0 <= W * 0.05:          edge_bonus = 0.2   # left edge
        elif x1 >= W * 0.95:          edge_bonus = 0.2   # right edge

        # ── f. Aspect ratio bonus (overlays are wide bars)
        ar = bw / max(bh, 1)
        ar_score = min(1.0, ar / 8.0) if ar >= 1.5 else 0.3

        score = (edge_score  * 0.35 +
                 unif_score  * 0.25 +
                 text_score  * 0.15 +
                 v_score     * 0.10 +
                 ar_score    * 0.10 +
                 edge_bonus  * 0.05)

        return score

    for i, b1 in enumerate(bands):
        for b2 in bands[i+1:]:
            y_top = b1['y'];  y_bot = b2['y']
            rect_h = y_bot - y_top
            if rect_h < 12 or rect_h > H * 0.45:
                continue

            # x range = intersection of both bands' extents
            x_left  = max(b1['x_min'], b2['x_min'])
            x_right = min(b1['x_max'], b2['x_max'])
            if x_right - x_left < W * 0.04:
                # Bands don't overlap — try union (partial coverage is OK)
                x_left  = min(b1['x_min'], b2['x_min'])
                x_right = max(b1['x_max'], b2['x_max'])
                if x_right - x_left < W * 0.04:
                    continue

            sc = _score_rect(x_left, y_top, x_right, y_bot,
                             b1['cov'], b2['cov'])
            if sc > 0.20:
                candidates.append({
                    'x0': x_left, 'y0': y_top,
                    'x1': x_right, 'y1': y_bot,
                    'score': sc,
                    'top_cov': b1['cov'], 'bot_cov': b2['cov'],
                })

    if not candidates:
        return None

    # ── 6. Pick best, compute position label and return ───────────────────────
    best = max(candidates, key=lambda c: c['score'])

    x0i, y0i = int(best['x0']), int(best['y0'])
    x1i, y1i = int(best['x1']), int(best['y1'])

    # Small padding
    PAD = 4
    x0i = max(0, x0i - PAD);  y0i = max(0, y0i - PAD)
    x1i = min(W, x1i + PAD);  y1i = min(H, y1i + PAD)
    bw_out = x1i - x0i;  bh_out = y1i - y0i

    # Position label
    cx_n = (x0i + x1i) / 2.0 / W
    cy_n = (y0i + y1i) / 2.0 / H
    if cy_n < 0.20:        pos = 'top'
    elif cy_n > 0.80:      pos = 'bottom'
    elif cx_n < 0.25:      pos = 'left'
    elif cx_n > 0.75:      pos = 'right'
    else:                  pos = 'center'
    if cy_n > 0.60:        pos = 'bottom-' + pos if pos == 'center' else pos
    elif cy_n < 0.40:      pos = 'top-' + pos if pos == 'center' else pos

    # All candidates sorted (for UI debug) — convert numpy types to plain Python
    def _to_py(v):
        """Recursively convert numpy scalars → plain Python."""
        if isinstance(v, dict):
            return {k: _to_py(vv) for k, vv in v.items()}
        if isinstance(v, (list, tuple)):
            return [_to_py(i) for i in v]
        if hasattr(v, 'item'):          # any numpy scalar
            return v.item()
        return v

    all_rects = _to_py(sorted(candidates, key=lambda c: -c['score'])[:6])

    print(f"[Sync] Overlay detected: pos={pos} "
          f"bbox=({x0i},{y0i},{bw_out},{bh_out}) "
          f"score={best['score']:.2f}")

    return {
        'position':   pos,
        'bbox':       (int(x0i), int(y0i), int(bw_out), int(bh_out)),
        'nbbox':      (round(x0i/W, 4), round(y0i/H, 4),
                       round(bw_out/W, 4), round(bh_out/H, 4)),
        'confidence': round(float(min(1.0, best['score'])), 3),
        'all_rects':  all_rects,
    }


def ocr_overlay_region(img_bgr: np.ndarray, bbox: tuple) -> list:
    """
    Run OCR on the detected overlay crop.
    Returns list of {text, conf, nx, ny, nw, nh} normalised to full image.
    Tries original + inverted to handle both dark-on-light and light-on-dark text.
    """
    import cv2
    H, W      = img_bgr.shape[:2]
    bx, by, bw, bh = bbox

    crop = img_bgr[by:by+bh, bx:bx+bw]
    if crop.size < 100:
        return []

    # Scale up — aim for ~150px height for good OCR accuracy
    scale = max(1, int(np.ceil(120 / max(bh, 1))))
    up    = cv2.resize(crop, (bw * scale, bh * scale), interpolation=cv2.INTER_CUBIC)

    reader = _get_ocr()
    seen: dict = {}   # text_lower → best entry (dedup)

    for variant in [up, cv2.bitwise_not(up)]:
        try:
            for box, text, conf in reader.readtext(variant, detail=1, paragraph=False):
                text = text.strip()
                if conf < 0.08 or not text:
                    continue
                xs  = [p[0] for p in box]; ys = [p[1] for p in box]
                # Map bbox-crop coords back to full-image normalised coords
                tx  = (bx + min(xs) / scale) / W
                ty  = (by + min(ys) / scale) / H
                tw  = (max(xs) - min(xs)) / (scale * W)
                th  = (max(ys) - min(ys)) / (scale * H)
                entry = {
                    'text': text, 'conf': round(conf, 3),
                    'nx': round(tx, 4), 'ny': round(ty, 4),
                    'nw': round(tw, 4), 'nh': round(th, 4),
                }
                k = text.lower()
                if k not in seen or conf > seen[k]['conf']:
                    seen[k] = entry
        except Exception:
            continue

    return list(seen.values())


# ─── OCR for clock (overlay-aware) ────────────────────────────────────────────

def ocr_for_clock(img_path: Path) -> Optional[dict]:
    """
    Detect overlay region first, then OCR only that crop for the game clock.

    Flow:
      1. detect_overlay_region()  — finds dark bar at top/bottom/side
      2. ocr_overlay_region()     — OCR on just that crop (2 variants)
      3. parse MM:SS from results
      4. Fallback to full-strip scan if overlay not detected

    Returns dict with clock info + overlay metadata, or None.
    """
    import cv2
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    H, W = img.shape[:2]

    # ── Step 1: Detect overlay region ────────────────────────────────────────
    overlay = detect_overlay_region(img)

    if overlay:
        texts = ocr_overlay_region(img, overlay['bbox'])

        # Find best clock match in detected texts
        best_clock = None
        best_conf  = -1.0
        for t in texts:
            rem = _parse_clock(t['text'])
            if rem is None or rem < CLOCK_MIN_ACTIVE:
                continue
            if t['conf'] > best_conf:
                best_conf  = t['conf']
                best_clock = {
                    'remaining_s':   rem,
                    'clock_str':     t['text'],
                    'conf':          t['conf'],
                    'strip':         overlay['position'],
                    'nx': t['nx'], 'ny': t['ny'],
                    'nw': t['nw'], 'nh': t['nh'],
                    'overlay_nbbox': overlay['nbbox'],
                    'overlay_texts': texts,
                    'overlay_conf':  overlay['confidence'],
                }

        if best_clock:
            return best_clock

        # Overlay found but no clock — return overlay info for debug/UI
        if texts:
            return {
                'remaining_s':   None,
                'clock_str':     None,
                'conf':          0.0,
                'strip':         overlay['position'],
                'nx': 0.0, 'ny': 0.0, 'nw': 0.0, 'nh': 0.0,
                'overlay_nbbox': overlay['nbbox'],
                'overlay_texts': texts,
                'overlay_conf':  overlay['confidence'],
            }

    # ── Step 2: Fallback — strip-based scan ───────────────────────────────────
    # Used when overlay not detected (semi-transparent, unusual layout, halftime).
    strips = [
        ("top",    0.00, 0.20, 0.00, 1.00),
        ("bottom", 0.78, 1.00, 0.00, 1.00),
        ("topR",   0.00, 0.20, 0.55, 1.00),
        ("topL",   0.00, 0.20, 0.00, 0.45),
        ("botR",   0.78, 1.00, 0.55, 1.00),
    ]

    best_clock = None
    best_conf  = -1.0
    reader     = _get_ocr()

    for (name, y0f, y1f, x0f, x1f) in strips:
        y0, y1 = int(H*y0f), int(H*y1f)
        x0, x1 = int(W*x0f), int(W*x1f)
        strip   = img[y0:y1, x0:x1]
        if strip.size == 0:
            continue

        for variant in _preprocess_strip(strip):
            try:
                results = reader.readtext(variant, detail=1, paragraph=False)
            except Exception:
                continue
            for box, text, conf in results:
                if conf < OCR_CONF_MIN:
                    continue
                rem = _parse_clock(text)
                if rem is None or rem < CLOCK_MIN_ACTIVE:
                    continue
                if conf > best_conf:
                    best_conf = conf
                    xs = [p[0] for p in box]; ys = [p[1] for p in box]
                    fx = (x0 + (min(xs)/3)) / W
                    fy = (y0 + (min(ys)/3)) / H
                    fw = (max(xs) - min(xs)) / (3 * W)
                    fh = (max(ys) - min(ys)) / (3 * H)
                    best_clock = {
                        'remaining_s':   rem,
                        'clock_str':     text.strip(),
                        'conf':          round(conf, 3),
                        'strip':         name,
                        'nx': round(fx, 4), 'ny': round(fy, 4),
                        'nw': round(fw, 4), 'nh': round(fh, 4),
                        'overlay_nbbox': None,
                        'overlay_texts': [],
                        'overlay_conf':  0.0,
                    }

    return best_clock


def probe_timestamp(stream_url: str, ts_s: float, video_id: str) -> Optional[dict]:
    """
    Extract frame at ts_s, run overlay detection + OCR, return clock info.
    Saves per-frame metadata (overlay bbox, all texts) for UI visualization.

    Returns dict or None if no clock found.
    """
    fp = extract_frame(stream_url, ts_s, video_id)
    if fp is None:
        return None
    clk = ocr_for_clock(fp)

    # Build metadata even when no clock found — overlay info useful for UI
    if clk is not None:
        meta = {
            "video_ts_s":    round(ts_s, 1),
            "remaining_s":   clk.get("remaining_s"),
            "clock_str":     clk.get("clock_str"),
            "conf":          clk.get("conf", 0.0),
            "strip":         clk.get("strip"),
            "frame_path":    str(fp.relative_to(BASE_DIR)),
            "clock_pos":     ({"x": clk["nx"], "y": clk["ny"],
                               "w": clk["nw"], "h": clk["nh"]}
                              if clk.get("nx") is not None else None),
            "overlay_bbox":  clk.get("overlay_nbbox"),
            "overlay_texts": clk.get("overlay_texts", []),
            "overlay_conf":  clk.get("overlay_conf", 0.0),
        }
        save_frame_meta(video_id, ts_s, meta)

        # Return None if actual clock value wasn't parsed
        if meta["remaining_s"] is None:
            return None
        return meta

    return None


# ─── Phase 1: Find the game area ─────────────────────────────────────────────

# Percentage marks to probe for initial game detection
_PROBE_FRACTIONS = [0.30, 0.40, 0.50, 0.60, 0.70, 0.20, 0.80, 0.10, 0.85]


def find_game_area(video_id: str, stream_url: str, duration: float,
                   force: bool = False,
                   progress_cb: Callable = None) -> Optional[float]:
    """
    Phase 1: Probe a handful of strategic timestamps to find where the game is.
    Returns a video_ts_s where a valid game clock was found, or None.

    Cached in sync_{video_id}_game_area.json.
    """
    cache_file = CACHE_DIR / f"sync_{video_id}_game_area.json"
    if cache_file.exists() and not force:
        d = json.loads(cache_file.read_text())
        ts = d.get("first_clock_ts")
        print(f"[Sync] Game area (cached): clock found at {ts/60:.1f}min")
        return ts

    print(f"[Sync] Phase 1: Probing {len(_PROBE_FRACTIONS)} timestamps to find game...")
    for i, frac in enumerate(_PROBE_FRACTIONS):
        ts = duration * frac
        if progress_cb:
            progress_cb("phase1", i / len(_PROBE_FRACTIONS),
                        f"Probing {frac*100:.0f}% of video ({ts/60:.1f}min)")
        result = probe_timestamp(stream_url, ts, video_id)
        if result:
            print(f"[Sync] Phase 1: Clock found at {ts/60:.1f}min "
                  f"({result['clock_str']} on {result['strip']} strip)")
            data = {"first_clock_ts": round(ts, 1), "sample": result}
            cache_file.write_text(json.dumps(data, indent=2))
            return round(ts, 1)

    print("[Sync] Phase 1: No clock found in any probe — check video / easyocr install")
    return None


# ─── Phase 2: Find exact quarter starts via binary search ────────────────────

def _binary_search_transition(stream_url: str, ts_lo: float, ts_hi: float,
                               video_id: str, find_high: bool = True,
                               progress_cb: Callable = None,
                               phase_name: str = "binary") -> Optional[float]:
    """
    Binary-search between ts_lo and ts_hi.
    If find_high=True: find the earliest timestamp where remaining_s >= QUARTER_NEAR_START.
    If find_high=False: find the latest timestamp where remaining_s is high (near 10:00).
    Returns the transition timestamp or None.
    """
    lo, hi = ts_lo, ts_hi
    found = None

    for step in range(BINARY_DEPTH):
        mid = (lo + hi) / 2.0
        if progress_cb:
            progress_cb(phase_name, step / BINARY_DEPTH,
                        f"Binary search step {step+1}/{BINARY_DEPTH} "
                        f"@ {mid/60:.1f}min")
        result = probe_timestamp(stream_url, mid, video_id)

        if result and result["remaining_s"] >= QUARTER_NEAR_START:
            found = mid
            if find_high:
                hi = mid   # still near start → search earlier
            else:
                lo = mid
        elif result:
            if find_high:
                lo = mid   # mid-quarter → start is before this
            else:
                hi = mid
        else:
            # No clock → pre-game or halftime
            if find_high:
                lo = mid
            else:
                hi = mid

        if hi - lo < 10:
            break

    return round(found, 1) if found is not None else None


def find_quarter_starts(video_id: str, stream_url: str, duration: float,
                        first_clock_ts: float,
                        force: bool = False,
                        progress_cb: Callable = None) -> list:
    """
    Phase 2: Find exact quarter start timestamps via binary search.

    Strategy:
    1. Binary-search backward from first_clock_ts to find Q1 start.
    2. Step forward by QUARTER_WITH_STOPS to estimate Q2/Q3/Q4 starts.
    3. Binary-search around each estimate to confirm.

    Returns sorted list of video_ts_s for each quarter start.
    Cached in sync_{video_id}_qstarts.json.
    """
    cache_file = CACHE_DIR / f"sync_{video_id}_qstarts.json"
    if cache_file.exists() and not force:
        d = json.loads(cache_file.read_text())
        qs = d.get("q_starts", [])
        print(f"[Sync] Quarter starts (cached): "
              f"{[f'Q{i+1}@{t/60:.1f}m' for i,t in enumerate(qs)]}")
        return qs

    print(f"[Sync] Phase 2: Finding quarter starts "
          f"(first clock @ {first_clock_ts/60:.1f}min)...")

    q_starts = []

    # --- Find Q1: binary search backward from first_clock_ts ---
    search_lo = max(0, first_clock_ts - 30 * 60)  # search up to 30 min before first hit
    search_hi = first_clock_ts + 60

    if progress_cb:
        progress_cb("phase2", 0.0, "Finding Q1 start...")
    q1 = _binary_search_transition(stream_url, search_lo, search_hi, video_id,
                                    find_high=True, progress_cb=progress_cb,
                                    phase_name="phase2_q1")
    if q1 is None:
        # Fallback: use first_clock_ts as Q1 start
        q1 = first_clock_ts
        print(f"[Sync] Q1 binary search inconclusive, using {q1/60:.1f}min")
    else:
        print(f"[Sync] Q1 start: {q1/60:.1f}min")
    q_starts.append(q1)

    # --- Estimate and confirm Q2, Q3, Q4 ---
    for qi in range(1, 4):
        est = q_starts[-1] + QUARTER_WITH_STOPS
        if est >= duration * 0.98:
            break
        if progress_cb:
            progress_cb("phase2", 0.25 * qi, f"Finding Q{qi+1} start near {est/60:.1f}min...")

        # Probe the estimate first
        probe = probe_timestamp(stream_url, est, video_id)
        lo = est - 8 * 60
        hi = est + 8 * 60

        qs = _binary_search_transition(stream_url, lo, hi, video_id,
                                        find_high=True, progress_cb=progress_cb,
                                        phase_name=f"phase2_q{qi+1}")
        if qs and abs(qs - q_starts[-1]) > 300:  # must be >5min after previous quarter
            print(f"[Sync] Q{qi+1} start: {qs/60:.1f}min")
            q_starts.append(qs)
        else:
            print(f"[Sync] Q{qi+1} not found at {est/60:.1f}min — skipping")

    print(f"[Sync] Found {len(q_starts)} quarter start(s): "
          f"{[f'{t/60:.1f}min' for t in q_starts]}")

    cache_file.write_text(json.dumps({
        "video_id": video_id,
        "q_starts": [round(t, 1) for t in q_starts],
        "detected_at": datetime.now().isoformat(),
    }, indent=2))
    return [round(t, 1) for t in q_starts]


# ─── Phase 3: PBP-guided anchor sampling ─────────────────────────────────────

def sample_pbp_anchor(video_id: str, stream_url: str,
                      anchor: dict, q_offset: float) -> Optional[dict]:
    """
    Sample ANCHOR_SAMPLES frames around the expected video_ts for one PBP anchor.
    Returns the best match {video_ts_s, remaining_s, offset_sample, ...} or None.
    """
    q          = anchor.get("quarter", 0)
    ela        = anchor.get("game_elapsed_s", 0)
    ela_in_q   = ela - (q - 1) * QUARTER_DURATION_S
    exp_rem    = QUARTER_DURATION_S - ela_in_q
    exp_vts    = q_offset + ela_in_q

    timestamps = np.linspace(max(0, exp_vts - ANCHOR_HALF_WIN),
                             exp_vts + ANCHOR_HALF_WIN,
                             ANCHOR_SAMPLES)
    best = None
    best_diff = float("inf")

    for ts in timestamps:
        r = probe_timestamp(stream_url, float(ts), video_id)
        if r is None:
            continue
        diff = abs(r["remaining_s"] - exp_rem)
        if diff < best_diff:
            best_diff = diff
            best = {**r, "expected_rem": exp_rem,
                    "offset_sample": round(r["video_ts_s"] - ela_in_q, 2),
                    "clock_diff_s":  round(diff, 1)}

    # Reject if best match is too far off (likely wrong quarter / OCR error)
    if best and best_diff > 50:
        return None
    return best


def sample_all_anchors(video_id: str, stream_url: str,
                       sync_anchors: list, q_starts: list,
                       force: bool = False,
                       progress_cb: Callable = None) -> dict:
    """
    Phase 3: For every PBP anchor, sample frames around expected timestamp.
    Uses rolling median refinement: each confirmed anchor tightens the offset
    for subsequent anchors in the same quarter.

    Returns {quarter_str: [sample_dicts...]}
    Cached in sync_{video_id}_anchor_samples.json.
    """
    cache_file = CACHE_DIR / f"sync_{video_id}_anchor_samples.json"
    if cache_file.exists() and not force:
        d = json.loads(cache_file.read_text())
        total = sum(len(v) for v in d["by_quarter"].values())
        print(f"[Sync] Anchor samples (cached): {total} confirmed")
        return d["by_quarter"]

    # Initial offsets from Phase 2 quarter starts
    initial_offsets = {i + 1: qs for i, qs in enumerate(q_starts)}
    by_quarter: dict = {}

    print(f"[Sync] Phase 3: PBP-guided sampling "
          f"({len(sync_anchors)} anchors, {len(q_starts)} quarters)...")

    # Only use one anchor per 30 seconds of game time to avoid over-sampling
    last_sampled_ela: dict = {}

    for i, anchor in enumerate(sync_anchors):
        q = anchor.get("quarter", 0)
        if q <= 0 or q not in initial_offsets:
            continue

        ela = anchor.get("game_elapsed_s", 0)
        # Skip if we sampled this quarter very recently (< 20s ago game time)
        last = last_sampled_ela.get(q, -999)
        if ela - last < 20:
            continue

        if progress_cb:
            progress_cb("phase3", i / len(sync_anchors),
                        f"Sampling Q{q} anchor {i+1}/{len(sync_anchors)} "
                        f"— {anchor.get('score_string', '')} @ {anchor.get('game_clock', '')}")

        sample = sample_pbp_anchor(video_id, stream_url, anchor, initial_offsets[q])
        if sample is None:
            continue

        last_sampled_ela[q] = ela
        by_quarter.setdefault(str(q), []).append(sample)

        # Refine offset using rolling median
        offsets = [s["offset_sample"] for s in by_quarter[str(q)]]
        initial_offsets[q] = float(np.median(offsets))

        print(f"[Sync]   Q{q} @ {ela/60:.1f}min: "
              f"clock={sample['clock_str']} Δ={sample['clock_diff_s']}s "
              f"offset={initial_offsets[q]:.1f}s")

    total = sum(len(v) for v in by_quarter.values())
    print(f"[Sync] Phase 3 done: {total} confirmed anchor samples")

    cache_file.write_text(json.dumps({
        "video_id":   video_id,
        "sampled_at": datetime.now().isoformat(),
        "by_quarter": by_quarter,
    }, indent=2))
    return by_quarter


# ─── Phase 4: Calibration ────────────────────────────────────────────────────

def calibrate(game_id: str, video_id: str,
              sync_anchors: list, q_starts: list,
              force: bool = False) -> Optional[dict]:
    """
    Phase 4: Compute final per-quarter offsets from anchor samples.
    Uses median (robust to OCR outliers).
    Cached in sync_{game_id}_calibration.json.
    """
    cache_file = CACHE_DIR / f"sync_{game_id}_calibration.json"
    if cache_file.exists() and not force:
        cal = json.loads(cache_file.read_text())
        print(f"[Sync] Calibration (cached): RMS={cal.get('rms_error_s','?')}s")
        return cal

    samples_file = CACHE_DIR / f"sync_{video_id}_anchor_samples.json"
    if not samples_file.exists():
        # Fall back to q_starts-only calibration (less precise but works)
        if not q_starts:
            print("[Sync] No anchor samples and no quarter starts — cannot calibrate")
            return None
        print("[Sync] No anchor samples — using quarter starts only (rough calibration)")
        final = {i + 1: round(ts, 2) for i, ts in enumerate(q_starts)}
        rms = 15.0  # expected accuracy without anchor refinement
    else:
        by_q = json.loads(samples_file.read_text())["by_quarter"]
        if not by_q:
            print("[Sync] Empty anchor samples — cannot calibrate")
            return None

        final = {}
        for q_str, samples in by_q.items():
            offsets = [s["offset_sample"] for s in samples if "offset_sample" in s]
            if offsets:
                final[int(q_str)] = round(float(np.median(offsets)), 2)

        # Compute RMS error
        errors = []
        for q_str, samples in by_q.items():
            off = final.get(int(q_str))
            if off is None:
                continue
            for s in samples:
                err = s.get("clock_diff_s", 0)
                errors.append(err)
        rms = round(float(np.sqrt(np.mean([e**2 for e in errors]))), 2) if errors else 999.0

    if not final:
        print("[Sync] No quarters calibrated")
        return None

    # Attach video timestamps to all PBP anchors
    anchors_with_ts = []
    for anchor in sync_anchors:
        q   = anchor.get("quarter", 0)
        ela = anchor.get("game_elapsed_s", 0)
        off = final.get(q)
        if off is None:
            anchors_with_ts.append({**anchor, "video_ts_s": None, "frame_path": None})
            continue
        ela_q = ela - (q - 1) * QUARTER_DURATION_S
        vts   = round(off + ela_q, 1)
        fp    = frame_path(video_id, vts)
        anchors_with_ts.append({
            **anchor,
            "video_ts_s": vts,
            "frame_path": str(fp.relative_to(BASE_DIR)) if fp.exists() else None,
        })

    cal = {
        "game_id":          game_id,
        "video_id":         video_id,
        "calibrated_at":    datetime.now().isoformat(),
        "quarter_offsets":  final,
        "game_start_vts":   final.get(1),
        "q_starts_vts":     [round(t, 1) for t in q_starts],
        "rms_error_s":      rms,
        "quarters_found":   sorted(final.keys()),
        "anchors_with_ts":  anchors_with_ts,
    }

    print(f"[Sync] Calibration done: "
          f"quarters={sorted(final.keys())}  RMS={rms:.1f}s")
    for q, off in sorted(final.items()):
        print(f"  Q{q}: offset={off:.1f}s  "
              f"(game starts at video {off/60:.1f}min)")

    cache_file.write_text(json.dumps(cal, indent=2))
    return cal


# ─── Conversion helpers ───────────────────────────────────────────────────────

def game_elapsed_to_video_ts(game_elapsed_s: float, cal: dict) -> Optional[float]:
    """Convert PBP game_elapsed_s → video timestamp."""
    q   = int(game_elapsed_s // QUARTER_DURATION_S) + 1
    ela = game_elapsed_s - (q - 1) * QUARTER_DURATION_S
    off = cal.get("quarter_offsets", {}).get(q) \
          or cal.get("quarter_offsets", {}).get(str(q))
    return round(off + ela, 1) if off is not None else None


def video_ts_to_game_state(video_ts_s: float, cal: dict) -> Optional[dict]:
    """Convert video timestamp → game state dict."""
    offsets = cal.get("quarter_offsets", {})
    best = None
    for q_key, off in offsets.items():
        q   = int(q_key)
        ela = video_ts_s - off
        if not (-30 <= ela <= QUARTER_DURATION_S + 120):
            continue
        rem  = max(0.0, QUARTER_DURATION_S - ela)
        game = (q - 1) * QUARTER_DURATION_S + ela
        if best is None or abs(ela - 300) < abs(best["elapsed_in_q"] - 300):
            best = {"quarter": q, "elapsed_in_q": round(ela, 1),
                    "remaining_s": round(rem, 1),
                    "game_elapsed_s": round(game, 1),
                    "clock_str": f"{int(rem)//60}:{int(rem)%60:02d}"}
    return best


def _sanitize_json(obj):
    """Recursively convert numpy scalars/arrays to plain Python for JSON."""
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(i) for i in obj]
    if hasattr(obj, 'item'):    # numpy scalar (int32, intc, float32, …)
        return obj.item()
    if hasattr(obj, 'tolist'):  # numpy array
        return obj.tolist()
    return obj


def save_frame_meta(video_id: str, ts_s: float, meta: dict):
    """
    Persist frame detection metadata (overlay bbox, texts) for UI visualization.
    Keyed by timestamp string. Also writes a 'latest_probe' file for live UI updates.
    """
    cache = CACHE_DIR / f"sync_{video_id}_frame_meta.json"
    data: dict = {}
    if cache.exists():
        try:
            data = json.loads(cache.read_text())
        except Exception:
            pass
    safe_meta = _sanitize_json(meta)
    data[f"{ts_s:.1f}"] = safe_meta
    try:
        cache.write_text(json.dumps(data))
        (CACHE_DIR / f"sync_{video_id}_latest_probe.json").write_text(
            json.dumps(safe_meta))
    except Exception:
        pass


def load_frame_meta(video_id: str, ts_s: float = None) -> Optional[dict]:
    """
    Load frame detection metadata.
    Pass ts_s for a specific frame, None to get all frames as a dict.
    """
    cache = CACHE_DIR / f"sync_{video_id}_frame_meta.json"
    if not cache.exists():
        return None
    try:
        data = json.loads(cache.read_text())
        if ts_s is not None:
            return data.get(f"{ts_s:.1f}")
        return data
    except Exception:
        return None


def probe_frame_test(video_id: str, ts_s: float) -> dict:
    """
    Test overlay detection on a single frame without running full sync.
    Gets stream URL, extracts frame, runs detection, returns result dict.
    Always returns frame_url if frame was successfully extracted.
    """
    result = {
        "video_id":      video_id,
        "ts_s":          ts_s,
        "status":        "error",
        "error":         None,
        "frame_url":     None,
        "frame_path":    None,
        "clock_str":     None,
        "remaining_s":   None,
        "overlay_bbox":  None,
        "overlay_texts": [],
        "overlay_conf":  0.0,
        "clock_pos":     None,
        "strip":         None,
        "tools":         check_tools(),
    }

    if not result["tools"].get("ffmpeg"):
        result["error"] = ("ffmpeg not found — install ffmpeg and add to PATH.\n"
                           "Windows: download https://ffmpeg.org/download.html "
                           "→ extract to C:\\ffmpeg → add C:\\ffmpeg\\bin to system PATH")
        return result

    if not result["tools"].get("yt-dlp"):
        result["error"] = "yt-dlp not found — run: pip install yt-dlp"
        return result

    stream_url = get_stream_url(video_id)
    if not stream_url:
        result["error"] = "Could not get YouTube stream URL — check yt-dlp and video ID"
        return result

    fp = extract_frame(stream_url, ts_s, video_id)
    if fp is None:
        result["error"] = (f"ffmpeg could not extract frame at {ts_s:.1f}s — "
                           "check that ffmpeg is installed and the video ID is valid")
        return result

    # Frame extracted — always populate frame URL from here on
    result["frame_path"] = str(fp.relative_to(BASE_DIR))
    result["frame_url"]  = f"/data/frames/{video_id}/{fp.name}"
    result["status"]     = "frame_only"   # default until detection runs

    # Run overlay detection + OCR
    import cv2
    img = cv2.imread(str(fp))
    if img is None:
        result["error"] = "Frame file corrupt — try a different timestamp"
        return result

    iH, iW = img.shape[:2]
    result["img_w"] = iW
    result["img_h"] = iH

    # Always run overlay detection even if OCR fails
    ov = detect_overlay_region(img)
    if ov:
        result["overlay_bbox"]  = ov["nbbox"]
        result["overlay_conf"]  = ov["confidence"]
        result["strip"]         = ov["position"]
        result["all_rects"]     = ov.get("all_rects", [])
        result["overlay_texts"] = ocr_overlay_region(img, ov["bbox"])

    # Try full clock OCR
    clk = ocr_for_clock(fp)
    if clk and clk.get("remaining_s") is not None:
        result["status"]       = "ok"
        result["clock_str"]    = clk.get("clock_str")
        result["remaining_s"]  = clk.get("remaining_s")
        result["clock_pos"]    = ({"x": clk["nx"], "y": clk["ny"],
                                   "w": clk["nw"], "h": clk["nh"]}
                                  if clk.get("nx") is not None else None)
        # Use richer overlay info from clk if available
        if clk.get("overlay_nbbox"):
            result["overlay_bbox"]  = clk["overlay_nbbox"]
            result["overlay_texts"] = clk.get("overlay_texts", result["overlay_texts"])
            result["overlay_conf"]  = clk.get("overlay_conf", result["overlay_conf"])
        if clk.get("strip"):
            result["strip"] = clk["strip"]
    elif ov and result["overlay_texts"]:
        result["status"] = "overlay_only"
        result["error"]  = "Overlay detected but no game clock found in it"
    else:
        result["status"] = "no_detection"
        result["error"]  = "Frame extracted but no scoreboard overlay detected"

    # Always save to frame_meta so canvas draw works
    save_frame_meta(video_id, ts_s, result)
    return result


def load_calibration(game_id: str) -> Optional[dict]:
    f = CACHE_DIR / f"sync_{game_id}_calibration.json"
    return json.loads(f.read_text()) if f.exists() else None


def sync_status(game_id: str, video_id: Optional[str] = None) -> dict:
    """Return full sync status for the UI."""
    area_ok    = bool(video_id and (CACHE_DIR / f"sync_{video_id}_game_area.json").exists())
    qstarts_ok = bool(video_id and (CACHE_DIR / f"sync_{video_id}_qstarts.json").exists())
    samples_ok = bool(video_id and (CACHE_DIR / f"sync_{video_id}_anchor_samples.json").exists())
    cal        = load_calibration(game_id)

    q_starts = []
    if qstarts_ok:
        try:
            q_starts = json.loads(
                (CACHE_DIR / f"sync_{video_id}_qstarts.json").read_text())["q_starts"]
        except Exception:
            pass

    status = {
        "game_id":        game_id,
        "video_id":       video_id,
        "phase1_done":    area_ok,
        "phase2_done":    qstarts_ok,
        "phase3_done":    samples_ok,
        "calibrated":     cal is not None,
        "q_starts_vts":   q_starts,
        "rms_error_s":    cal.get("rms_error_s") if cal else None,
        "quarters_found": cal.get("quarters_found", []) if cal else [],
        "game_start_vts": cal.get("game_start_vts") if cal else None,
        "quarter_offsets": cal.get("quarter_offsets", {}) if cal else {},
    }

    # Include latest probe result for live visualization during sync
    if video_id:
        latest_f = CACHE_DIR / f"sync_{video_id}_latest_probe.json"
        if latest_f.exists():
            try:
                status["last_probe"] = json.loads(latest_f.read_text())
            except Exception:
                pass

    return status


# ─── Full pipeline ────────────────────────────────────────────────────────────

def run_sync(game_id: str, video_id: str, sync_anchors: list,
             force: bool = False,
             progress_cb: Callable = None) -> Optional[dict]:
    """
    Full smart sync pipeline.
    progress_cb(phase: str, progress: float 0-1, message: str)
    All intermediate results are cached — safe to re-run and run in parallel
    for different game_id/video_id pairs.
    """
    print(f"\n[Sync] ═══ game={game_id}  video={video_id} ═══")

    def _cb(phase, pct, msg):
        if progress_cb:
            progress_cb(phase, pct, msg)

    # Check tools first — give clear error early
    tools = check_tools()
    if not tools.get("ffmpeg"):
        _cb("error", 0, "ffmpeg not found — install ffmpeg and add to PATH")
        return None
    if not tools.get("yt-dlp"):
        _cb("error", 0, "yt-dlp not found — run: pip install yt-dlp")
        return None

    _cb("init", 0.02, "Getting stream URL...")
    stream_url = get_stream_url(video_id)
    if not stream_url:
        _cb("error", 0, "Failed to get stream URL")
        return None

    _cb("init", 0.05, "Getting video duration...")
    duration = get_video_duration(stream_url)
    print(f"[Sync] Video duration: {duration/60:.0f}min")

    # Phase 1 — find game area
    _cb("phase1", 0.0, "Phase 1: Searching for game clock...")
    first_ts = find_game_area(video_id, stream_url, duration,
                               force=force, progress_cb=_cb)
    if first_ts is None:
        _cb("error", 0.1, "Phase 1 failed: clock not found in video")
        return None

    _cb("phase1", 1.0, f"Phase 1 done — clock found at {first_ts/60:.1f}min")

    # Phase 2 — find quarter starts
    _cb("phase2", 0.0, "Phase 2: Finding quarter starts...")
    q_starts = find_quarter_starts(video_id, stream_url, duration, first_ts,
                                    force=force, progress_cb=_cb)

    _cb("phase2", 1.0, f"Phase 2 done — {len(q_starts)} quarter(s) found")

    # Phase 3 — PBP-guided anchor sampling
    _cb("phase3", 0.0, "Phase 3: PBP-guided precision sampling...")
    by_q = sample_all_anchors(video_id, stream_url, sync_anchors, q_starts,
                               force=force, progress_cb=_cb)

    _cb("phase3", 1.0, f"Phase 3 done — "
        f"{sum(len(v) for v in by_q.values())} samples")

    # Phase 4 — calibration
    _cb("phase4", 0.0, "Phase 4: Computing calibration...")
    cal = calibrate(game_id, video_id, sync_anchors, q_starts, force=force)

    if cal:
        _cb("done", 1.0, f"Sync complete — RMS={cal['rms_error_s']:.1f}s")
    else:
        _cb("error", 1.0, "Calibration failed")

    return cal


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Module 04 - Smart Video Sync")
    sub = p.add_subparsers(dest="cmd")

    s = sub.add_parser("run", help="Full sync pipeline")
    s.add_argument("game_id"); s.add_argument("video_id")
    s.add_argument("--force", action="store_true")

    s = sub.add_parser("probe", help="Probe a single timestamp")
    s.add_argument("video_id"); s.add_argument("ts_s", type=float)

    s = sub.add_parser("find", help="Phase 1: find game area")
    s.add_argument("video_id"); s.add_argument("--force", action="store_true")

    s = sub.add_parser("status", help="Show sync status for a game")
    s.add_argument("game_id"); s.add_argument("--video_id", default=None)

    args = p.parse_args()
    sys.path.insert(0, str(BASE_DIR / "modules"))

    def _cli_progress(phase, pct, msg):
        print(f"  [{phase:12s}] {pct*100:5.1f}%  {msg}")

    if args.cmd == "run":
        from module_02_pzkosz_connector import load_game
        game = load_game(args.game_id)
        if not game:
            print(f"Game {args.game_id} not fetched yet"); sys.exit(1)
        cal = run_sync(args.game_id, args.video_id,
                       game.get("sync_anchors", []),
                       force=args.force, progress_cb=_cli_progress)
        print(json.dumps(cal, indent=2) if cal else "FAILED")

    elif args.cmd == "probe":
        url = get_stream_url(args.video_id)
        if url:
            r = probe_timestamp(url, args.ts_s, args.video_id)
            print(json.dumps(r, indent=2) if r else "No clock found")

    elif args.cmd == "find":
        url = get_stream_url(args.video_id)
        if url:
            dur = get_video_duration(url)
            ts = find_game_area(args.video_id, url, dur,
                                 force=args.force, progress_cb=_cli_progress)
            print(f"Game area found at: {ts/60:.1f}min" if ts else "Not found")

    elif args.cmd == "status":
        print(json.dumps(sync_status(args.game_id, args.video_id), indent=2))

    else:
        p.print_help()
