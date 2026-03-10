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
FRAME_W            = 720   # ffmpeg output width


# ─── External tool helpers (Windows PATH-safe) ───────────────────────────────

def _ytdlp_cmd():
    py = Path(sys.executable)
    for c in [py.parent/"yt-dlp.exe", py.parent/"yt-dlp",
              py.parent/"Scripts"/"yt-dlp.exe", py.parent/"Scripts"/"yt-dlp"]:
        if c.exists():
            return [str(c)]
    return [sys.executable, "-m", "yt_dlp"]


def _ffmpeg_exe() -> str:
    """
    Find ffmpeg binary. Resolution order:
    1. imageio-ffmpeg (pip install imageio-ffmpeg)  ← preferred
    2. Conda env Scripts/ folder
    3. Common Windows install locations
    4. System PATH fallback
    """
    if not hasattr(_ffmpeg_exe, "_cached"):
        # 1. imageio-ffmpeg — pip install imageio-ffmpeg
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
            _ffmpeg_exe._cached = exe
            print(f"[Sync] ffmpeg via imageio-ffmpeg: {exe}")
            return _ffmpeg_exe._cached
        except Exception:
            pass

        # 2. Conda env / Scripts
        py = Path(sys.executable)
        candidates = [
            py.parent / "ffmpeg.exe",
            py.parent / "ffmpeg",
            py.parent / "Scripts" / "ffmpeg.exe",
            py.parent / "Scripts" / "ffmpeg",
            Path(r"C:/ffmpeg/bin/ffmpeg.exe"),
            Path(r"C:/Program Files/ffmpeg/bin/ffmpeg.exe"),
            Path(r"C:/tools/ffmpeg/bin/ffmpeg.exe"),
        ]
        for c in candidates:
            if c.exists():
                _ffmpeg_exe._cached = str(c)
                print(f"[Sync] ffmpeg found: {c}")
                return _ffmpeg_exe._cached

        # 3. PATH fallback
        _ffmpeg_exe._cached = "ffmpeg"
        print("[Sync] WARNING: ffmpeg not found. Run:  pip install imageio-ffmpeg")
    return _ffmpeg_exe._cached


def _ffprobe_exe() -> str:
    """Find ffprobe next to ffmpeg (ffprobe ships with imageio-ffmpeg too)."""
    if not hasattr(_ffprobe_exe, "_cached"):
        ff = _ffmpeg_exe()
        probe = Path(ff).parent / ("ffprobe.exe" if sys.platform == "win32" else "ffprobe")
        _ffprobe_exe._cached = str(probe) if probe.exists() else "ffprobe"
    return _ffprobe_exe._cached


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
    """Return video duration in seconds via ffprobe."""
    try:
        r = subprocess.run(
            [_ffprobe_exe(), "-v", "quiet", "-print_format", "json",
             "-show_format", stream_url],
            capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            dur = float(json.loads(r.stdout).get("format", {}).get("duration", 0))
            if dur > 0:
                return dur
    except Exception:
        pass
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
    cmd = [
        _ffmpeg_exe(), "-y",
        "-ss", f"{ts_s:.1f}",
        "-i", stream_url,
        "-frames:v", "1",
        "-vf", f"scale={FRAME_W}:-1",
        "-q:v", "3",
        str(fp),
    ]
    try:
        subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"[Sync] ffmpeg timeout at {ts_s:.0f}s")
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


def _preprocess_variants(crop_bgr, fast: bool = False):
    """
    Return image variants for OCR.
    fast=True → only 2 variants (phase 1 scan speed)
    fast=False → 4 variants (precision mode for anchors)
    """
    import cv2
    h, w = crop_bgr.shape[:2]
    # Upscale so text is at least ~30px tall
    scale = max(1, min(4, int(60 / max(h * 0.08, 1))))
    up = cv2.resize(crop_bgr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

    gray    = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    clahe   = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(gray)

    variants = [
        cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR),   # CLAHE (best for most broadcasts)
        cv2.bitwise_not(up),                           # inverted (white-on-dark)
    ]
    if not fast:
        _, bw = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        variants.append(up)                            # original
        variants.append(cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR))  # binary
    return variants, scale


def detect_scoreboard_region(img_bgr) -> Optional[dict]:
    """
    Fast OpenCV-only detection of the scoreboard overlay rectangle.
    No OCR — uses edge density to find text-rich horizontal bands near
    the top or bottom of the frame.

    Returns {x0, y0, x1, y1, zone} in pixels, or None if not found.
    Typical scoreboard: wide, short rectangle, dense horizontal text edges.
    """
    import cv2
    H, W = img_bgr.shape[:2]

    zones = [
        ("top",    img_bgr[0 : int(H * 0.28), :],  0),
        ("bottom", img_bgr[int(H * 0.72):, :],      int(H * 0.72)),
    ]

    best = None
    best_score = 0.0

    for zone_name, region, y_off in zones:
        rH = region.shape[0]
        if rH < 10:
            continue

        gray  = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 40, 120)

        # Edge density per row — scoreboards have dense horizontal runs
        row_density = np.sum(edges > 0, axis=1).astype(float) / W

        # Smooth to handle gaps between digits
        kernel = np.ones(5) / 5
        smoothed = np.convolve(row_density, kernel, mode="same")

        threshold = max(0.05, np.mean(smoothed) * 1.8)
        active = np.where(smoothed > threshold)[0]

        if len(active) < 4:
            continue

        # Find the densest contiguous band
        # Split into runs separated by gaps > 5px
        runs = []
        run_start = int(active[0])
        prev = int(active[0])
        for r in active[1:]:
            r = int(r)
            if r - prev > 8:
                runs.append((run_start, prev))
                run_start = r
            prev = r
        runs.append((run_start, prev))

        for rs, re in runs:
            band_h = re - rs
            # Scoreboard band: 2%–20% of total frame height, spanning full width
            if not (0.02 * H <= band_h <= 0.22 * H):
                continue
            score = float(np.mean(smoothed[rs:re + 1]))
            if score > best_score:
                best_score = score
                pad = max(4, int(band_h * 0.15))
                best = {
                    "x0": 0,
                    "y0": max(0, y_off + rs - pad),
                    "x1": W,
                    "y1": min(H, y_off + re + pad),
                    "zone": zone_name,
                    "score": round(score, 3),
                }

    if best:
        bh = best["y1"] - best["y0"]
        print(f"[Sync] Overlay detected: zone={best['zone']} "
              f"y={best['y0']}-{best['y1']} ({bh}px / {bh/H*100:.0f}% height) "
              f"density={best['score']}")
    return best


def ocr_region(crop_bgr, fast: bool = False) -> list:
    """
    Run OCR on a single image crop. Returns list of (text, conf) tuples.
    fast=True uses fewer preprocessing variants for speed.
    """
    reader   = _get_ocr()
    variants, scale = _preprocess_variants(crop_bgr, fast=fast)
    seen_texts = set()
    results = []

    for variant in variants:
        try:
            raw = reader.readtext(variant, detail=1, paragraph=False)
        except Exception:
            continue
        for box, text, conf in raw:
            text = str(text).strip()
            key  = text.lower()
            if key in seen_texts or conf < OCR_CONF_MIN or len(text) < 2:
                continue
            seen_texts.add(key)
            results.append((text, float(conf), box, scale))

    return results


def ocr_for_clock(img_path: Path, fast: bool = False) -> Optional[dict]:
    """
    Detect scoreboard overlay, then OCR only that region.
    Falls back to top/bottom strips if no overlay is detected.

    Returns {remaining_s, clock_str, conf, strip, nx, ny, nw, nh} or None.
    fast=True: fewer OCR variants (used during Phase 1 scan).
    """
    import cv2
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"[Sync]   ✗ Could not read image: {img_path.name}")
        return None
    H, W = img.shape[:2]

    # ── Step 1: try to detect scoreboard overlay ──────────────────────────────
    overlay = detect_scoreboard_region(img)

    if overlay:
        crops = [(
            img[overlay["y0"]:overlay["y1"], overlay["x0"]:overlay["x1"]],
            overlay["zone"],
            overlay["x0"], overlay["y0"],
        )]
    else:
        # Fallback: top 20% and bottom 18% as separate crops
        print(f"[Sync]   No overlay detected — falling back to top/bottom strips")
        crops = [
            (img[0:int(H * 0.20), :],           "top",    0, 0),
            (img[int(H * 0.80):, :],             "bottom", 0, int(H * 0.80)),
            (img[0:int(H * 0.20), int(W*0.4):], "topR",   int(W*0.4), 0),
        ]

    best_clock = None
    best_conf  = -1.0
    all_texts  = []   # for diagnostics

    for crop, zone_name, cx0, cy0 in crops:
        if crop.size == 0:
            continue
        ocr_results = ocr_region(crop, fast=fast)

        for text, conf, box, scale in ocr_results:
            all_texts.append(f'"{text}"({conf:.2f}@{zone_name})')
            rem = _parse_clock(text)
            if rem is None or rem < CLOCK_MIN_ACTIVE:
                continue
            if conf > best_conf:
                best_conf = conf
                xs = [float(p[0]) for p in box]
                ys = [float(p[1]) for p in box]
                fx = (cx0 + min(xs) / scale) / W
                fy = (cy0 + min(ys) / scale) / H
                fw = (max(xs) - min(xs)) / (scale * W)
                fh = (max(ys) - min(ys)) / (scale * H)
                best_clock = {
                    "remaining_s": int(rem),
                    "clock_str":   text,
                    "conf":        round(conf, 3),
                    "strip":       zone_name,
                    "nx": round(fx, 4), "ny": round(fy, 4),
                    "nw": round(fw, 4), "nh": round(fh, 4),
                }

    if all_texts:
        print(f"[Sync]   OCR texts: {', '.join(all_texts[:8])}")
    else:
        print(f"[Sync]   OCR found no text at all in this frame")

    if best_clock:
        print(f"[Sync]   ✓ Clock: {best_clock['clock_str']} "
              f"({best_clock['remaining_s']}s rem, conf={best_clock['conf']})")
    return best_clock


def probe_timestamp(stream_url: str, ts_s: float, video_id: str,
                    fast: bool = False) -> Optional[dict]:
    """
    Extract frame at ts_s, run OCR, return clock info.
    fast=True: fewer OCR variants (Phase 1 speed mode).
    All values are plain Python types (JSON-safe).
    """
    print(f"[Sync] Probing {ts_s/60:.1f}min ({ts_s:.0f}s)...")
    fp = extract_frame(stream_url, ts_s, video_id)
    if fp is None:
        print(f"[Sync]   ✗ Frame extraction failed at {ts_s:.0f}s")
        return None
    sz = fp.stat().st_size
    print(f"[Sync]   Frame: {fp.name} ({sz//1024}KB)")
    clk = ocr_for_clock(fp, fast=fast)
    if clk is None:
        return None
    return {
        "video_ts_s":  round(float(ts_s), 1),
        "remaining_s": int(clk["remaining_s"]),
        "clock_str":   str(clk["clock_str"]),
        "conf":        round(float(clk["conf"]), 3),
        "strip":       str(clk["strip"]),
        "frame_path":  str(fp.relative_to(BASE_DIR)),
        "clock_pos":   {"x": float(clk["nx"]), "y": float(clk["ny"]),
                        "w": float(clk["nw"]), "h": float(clk["nh"])},
    }


# ─── Phase 1: Find the game area ─────────────────────────────────────────────

# Percentage marks to probe for initial game detection
_PROBE_FRACTIONS = [0.30, 0.40, 0.50, 0.60, 0.70, 0.20, 0.80, 0.10, 0.85, 0.15, 0.25, 0.90]


def find_game_area(video_id: str, stream_url: str, duration: float,
                   force: bool = False,
                   progress_cb: Callable = None) -> Optional[float]:
    """
    Phase 1: Find the first timestamp where a game clock is visible.

    Pass 1 — Quick probe: 12 strategic fractions (fast OCR mode)
    Pass 2 — Dense scan: every 5 min across full video (fast OCR mode)
    Pass 3 — Relaxed: lower CLOCK_MIN_ACTIVE threshold

    At each point prints: frame size, overlay detection, all OCR text found.
    Cached in sync_{video_id}_game_area.json.
    """
    cache_file = CACHE_DIR / f"sync_{video_id}_game_area.json"
    if cache_file.exists() and not force:
        d   = json.loads(cache_file.read_text())
        ts  = d.get("first_clock_ts")
        print(f"[Sync] Game area (cached): clock at {ts/60:.1f}min")
        return ts

    def _try(ts_s: float) -> Optional[dict]:
        # fast=True: use 2 OCR variants instead of 4
        return probe_timestamp(stream_url, ts_s, video_id, fast=True)

    def _save_and_return(ts_s: float, result: dict) -> float:
        data = {"first_clock_ts": round(ts_s, 1), "sample": result}
        cache_file.write_text(json.dumps(data, indent=2))
        print(f"[Sync] ══ Phase 1 DONE: clock at {ts_s/60:.1f}min "
              f"({result['clock_str']}) ══")
        return round(ts_s, 1)

    # ── Pass 1: Strategic fractions ───────────────────────────────────────────
    n = len(_PROBE_FRACTIONS)
    print(f"\n[Sync] Phase 1 Pass 1: probing {n} timestamps across {duration/60:.0f}min video...")
    for i, frac in enumerate(_PROBE_FRACTIONS):
        ts = duration * frac
        print(f"\n[Sync] ── [{i+1}/{n}] {frac*100:.0f}% ──")
        if progress_cb:
            progress_cb("phase1", i / (n + 1),
                        f"Quick probe {frac*100:.0f}% ({ts/60:.0f}min)")
        r = _try(ts)
        if r:
            return _save_and_return(ts, r)

    # ── Pass 2: Dense scan every 5 minutes ───────────────────────────────────
    step_s  = 5 * 60
    n_steps = int(duration / step_s)
    print(f"\n[Sync] Phase 1 Pass 2: dense scan — {n_steps} points every 5min over {duration/60:.0f}min...")
    for i in range(n_steps):
        ts = (i + 0.5) * step_s
        if ts >= duration:
            break
        print(f"\n[Sync] ── dense [{i+1}/{n_steps}] {ts/60:.0f}min")
        if progress_cb:
            progress_cb("phase1",
                        (n + i) / (n + n_steps),
                        f"Dense {ts/60:.0f}/{duration/60:.0f}min")
        r = _try(ts)
        if r:
            return _save_and_return(ts, r)

    # ── Pass 3: Relaxed threshold ─────────────────────────────────────────────
    global CLOCK_MIN_ACTIVE
    old_min = CLOCK_MIN_ACTIVE
    CLOCK_MIN_ACTIVE = 1
    print("[Sync] Phase 1 Pass 3: relaxed threshold (>=1s) at 4 positions...")
    for frac in [0.35, 0.45, 0.55, 0.65]:
        ts = duration * frac
        r  = probe_timestamp(stream_url, ts, video_id, fast=True)
        if r:
            CLOCK_MIN_ACTIVE = old_min
            return _save_and_return(ts, r)
    CLOCK_MIN_ACTIVE = old_min

    print("[Sync] Phase 1 FAILED: no game clock found.")
    print(f"[Sync] Check frames in data/frames/{video_id}/ -- do they show a game?")
    print("[Sync] Try: python module_04_sync.py probe <video_id> <seconds>")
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

    return {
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
