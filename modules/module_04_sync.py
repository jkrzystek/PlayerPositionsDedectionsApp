"""
Module 04 — Video Synchronisation  (PaddleOCR Edition)
==========================================================================

WHAT THIS DOES
──────────────
Maps every play-by-play event (e.g. "3-point shot at 3:00 Q3") to an exact
YouTube video timestamp by scanning the on-screen game clock with PaddleOCR.

KEY OUTPUT
──────────
run_segment_sync() → data/cache/sync_segments_{game_id}.json
  {
    quarters:      [{q, vts_start}]          ← video timestamp when each quarter starts
    play_segments: [{q, clock_start, clock_end, vts_start, vts_end}]
    stop_events:   [{q, clock_at_stop, vts_resume_minus5}]
  }

  lookup_video_ts(segment_map, quarter=3, clock_remaining_s=180) → float (seconds)

ALGORITHM (3 phases)
──────────────────────
  Phase 1 (~10 frames)  — probe 9 strategic timestamps, find first clock
  Phase 2 (~50 frames)  — binary-search to pinpoint all 4 quarter starts
  Phase 3 (~300 frames) — dense parallel scan, every SCAN_STEP_S seconds per quarter

OCR STRATEGY (fast path → slow fallback)
────────────────────────────────────────
  1. scoreboard_zones_{slug}.json  → direct crop of 'time' + 'quarter' zones
     (pre-configured per arena — most reliable, <5ms per frame on GPU)
  2. module_05 Hough overlay bbox  → OCR the whole scoreboard strip
  3. Full strip scan               → top/bottom 20% of frame

SPEED  (<5 min for a 2-hour game)
────────────────────────────────
  • BATCH GPU inference: frames extracted in parallel, then OCR'd in one GPU batch
  • WIDTH_LOW=640px for dense scan (clock is still readable, loads 2× faster)
  • SCAN_STEP_S=10s: 4 quarters × ~110 probes = ~440 frames total
  • 8 concurrent ffmpeg workers for I/O, PaddleOCR GPU batch for compute
  • Expected: ~2-4 min on GPU, ~4-8 min on CPU-only

REQUIREMENTS
────────────
  pip install paddlepaddle-gpu paddleocr imageio-ffmpeg yt-dlp opencv-python numpy
  GPU install: see README / instructions below

ZONE FILE FORMAT  (data/cache/scoreboard_zones_{slug}.json)
────────────────────────────────────────────────────────────
  {
    "home_team": "Legia Warszawa",
    "zones": {
      "time":    {"nbbox": [0.41, 0.01, 0.18, 0.05]},   ← [nx, ny, nw, nh]
      "quarter": {"nbbox": [0.48, 0.05, 0.06, 0.04]},
      "home":    {"nbbox": [0.30, 0.01, 0.10, 0.05]},
      "away":    {"nbbox": [0.60, 0.01, 0.10, 0.05]}
    }
  }
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator, Optional

import numpy as np

# ── Paths ───────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ── Video loader ────────────────────────────────────────────────────────────────
from module_06_video_loader import (
    find_tool       as _find_tool,
    ytdlp_cmd       as _ytdlp_cmd,
    ytdlp_with_ffmpeg,
    ffmpeg_location,
    check_tools,
    get_stream_url,
    get_stream_url_scan,
    get_video_duration,
    frames_dir,
    frame_path,
    extract_frame,
    extract_frame_array,
    extract_frame_via_segment,
    VideoChunkBuffer,
    SEGMENT_QUALITY_DEFAULT,
    OCR_CHUNK_QUALITY,
    OCR_CHUNK_QUALITY_720,
    OCR_CHUNK_QUALITY_480,
    OCR_CHUNK_QUALITY_360,
    stream_frames,
    WIDTH_LOW,
    WIDTH_MEDIUM    as FRAME_W,
)

# module_05 (Hough overlay detection) is intentionally NOT imported here.
# Sync uses configured scoreboard zones exclusively.
# Overlay detection is available in the Zone Detection tab (module_05 directly).

# ── Constants ───────────────────────────────────────────────────────────────────
CLOCK_RE             = re.compile(r"\b(\d{1,2}):([0-5]\d)\b")
# Last-minute tenths: "59:8" "07:3" "42:1" → read as SS (ignore the tenths digit)
# Matches only when the full MM:SS pattern does NOT match (tried first).
CLOCK_SUBSEC_RE      = re.compile(r"\b([0-5]\d):(\d)\b")
QUARTER_RE           = re.compile(r"\b([1-4])\b|([1-4])(?:st|nd|rd|th)\b|Q([1-4])\b",
                                  re.IGNORECASE)
QUARTER_DURATION_S   = 600    # 10-minute quarters
QUARTER_WITH_STOPS   = 750    # typical video gap between quarter starts
MAX_CLOCK_S          = 601
CLOCK_MIN_ACTIVE     = 5      # ignore 0:00–0:05 (end-of-quarter noise)
QUARTER_NEAR_START   = 560    # remaining ≥ this → near start of quarter
OCR_CONF_MIN         = 0.12
OCR_BATCH_SIZE       = 16     # crops per GPU batch

# Phase 1 — live zone detection
LIVE_ZONE_PROBES     = 15     # timestamps to scan across full video
DEAD_ZONE_MISSES     = 3      # consecutive OCR misses = dead zone

# Phase 2 — PBP anchor pinning
ANCHOR_SEARCH_DEPTH  = 8      # binary search depth (~2s precision)

# ── Game-clock display helper ────────────────────────────────────────────────

def _fmt_game_clock(clk_str: str) -> str:
    """
    Normalise PZKosz game_clock string for human display.
    Input formats:  "07:58:00"  (MM:SS:CC)  →  "7:58"
                    "00:53:14"  (MM:SS:CC)  →  "0:53"
                    "7:58"      (MM:SS)     →  "7:58"  (unchanged)
    """
    if not clk_str:
        return '?'
    parts = clk_str.strip().split(':')
    try:
        if len(parts) >= 2:
            m, s = int(parts[0]), int(parts[1])
            return f"{m}:{s:02d}"
    except ValueError:
        pass
    return clk_str

# Phase 3 — quarter boundary detection
BOUNDARY_DEPTH       = 7      # binary search depth (~5s precision)

# Phase 4 — running/stopped detection
SCAN_STEP_S          = 15     # seconds between dual-frame probes (default)
SCAN_WORKERS         = 8      # parallel ffmpeg threads
DELTA_FRAME_S        = 5      # seconds between paired frames
RUNNING_TOL          = 3      # tolerance for "clock running" classification
UNCERTAIN_DEAD_THRESH = 4     # consecutive uncertain = dead zone (break/ads)

# State labels
_RUN  = 'running'
_STOP = 'stopped'
_UNC  = 'uncertain'
_DEAD = 'dead'


# ══════════════════════════════════════════════════════════════════════════════
# OCR backend — PaddleOCR (preferred) with EasyOCR fallback
# ══════════════════════════════════════════════════════════════════════════════

_paddle_ocr:      Optional[object] = None
_easy_reader:     Optional[object] = None
_ocr_backend:     Optional[str]    = None   # 'paddle' | 'easyocr'
_ocr_on_gpu:      Optional[bool]   = None   # True = GPU confirmed, False = CPU, None = unknown
_ocr_warmup_ms:   Optional[int]    = None   # cached warm-up timing (ms), set once after first inference


def _detect_paddle_gpu() -> dict:
    """
    Check whether PaddlePaddle can actually use a GPU.
    Returns:
      {
        'cuda_compiled': bool,   # paddle built with CUDA support
        'gpu_count':     int,    # number of visible CUDA devices
        'gpu_name':      str,    # name of device 0, or ''
        'usable':        bool,   # True only when compiled + at least 1 device
      }
    """
    result = {'cuda_compiled': False, 'gpu_count': 0, 'gpu_name': '', 'usable': False}
    try:
        import paddle
        result['cuda_compiled'] = paddle.device.is_compiled_with_cuda()
        if result['cuda_compiled']:
            try:
                result['gpu_count'] = paddle.device.cuda.device_count()
            except Exception:
                result['gpu_count'] = 0
            if result['gpu_count'] > 0:
                try:
                    props = paddle.device.cuda.get_device_properties(0)
                    result['gpu_name'] = getattr(props, 'name', '')
                except Exception:
                    result['gpu_name'] = 'unknown'
        result['usable'] = result['cuda_compiled'] and result['gpu_count'] > 0
    except ImportError:
        pass
    return result


def check_ocr_backend() -> dict:
    """
    Return full OCR status including whether inference is on GPU or CPU.
    Safe to call repeatedly — uses only cached module-level state, no inference.
    If the engine hasn't loaded yet, triggers a lazy load (happens once).

    Returns dict:
      {
        'backend':      'paddle' | 'easyocr' | None,
        'gpu':          True | False,         # actual device used
        'gpu_name':     str,                  # GPU device name or ''
        'cuda_compiled':bool,
        'gpu_count':    int,
        'warmup_ms':    int | None,           # cached from first load, no re-inference
        'loaded':       bool,
        'warning':      str | None,           # non-empty when on CPU unexpectedly
        'error':        str | None,
      }
    """
    gpu_info = _detect_paddle_gpu()
    out = {
        'backend':       _ocr_backend,
        'gpu':           _ocr_on_gpu,
        'gpu_name':      gpu_info['gpu_name'],
        'cuda_compiled': gpu_info['cuda_compiled'],
        'gpu_count':     gpu_info['gpu_count'],
        'warmup_ms':     _ocr_warmup_ms,   # set once during _get_ocr() init
        'loaded':        _ocr_backend is not None,
        'warning':       None,
        'error':         None,
    }

    # Lazy load — only runs on first call; subsequent calls return immediately
    if _ocr_backend is None:
        try:
            _get_ocr()
            out['backend']   = _ocr_backend
            out['gpu']       = _ocr_on_gpu
            out['warmup_ms'] = _ocr_warmup_ms
            out['loaded']    = True
        except Exception as e:
            out['error'] = str(e)
            return out

    # Build warning if confirmed on CPU
    if out['gpu'] is False:
        if not gpu_info['cuda_compiled']:
            out['warning'] = (
                'PaddlePaddle is NOT compiled with CUDA — CPU only. '
                'Install the GPU build: pip install paddlepaddle-gpu'
            )
        elif gpu_info['gpu_count'] == 0:
            out['warning'] = (
                'PaddlePaddle has CUDA support but no GPU detected. '
                'Check your CUDA/driver installation.'
            )
        else:
            out['warning'] = (
                'GPU detected but PaddleOCR is running on CPU. '
                'This will be very slow (~8s/crop). '
                'Try reinstalling: pip install paddlepaddle-gpu paddleocr --force-reinstall'
            )

    return out


def _get_ocr():
    """
    Return OCR engine. Tries PaddleOCR first (faster, better digits).
    Falls back to EasyOCR only if PaddleOCR is not installed.
    Cached after first call. Sets _ocr_on_gpu after confirming device.
    """
    global _paddle_ocr, _easy_reader, _ocr_backend, _ocr_on_gpu, _ocr_warmup_ms
    if _ocr_backend is not None:
        return _paddle_ocr if _ocr_backend == 'paddle' else _easy_reader

    # ── Check GPU availability before init ────────────────────────────────────
    gpu_info  = _detect_paddle_gpu()
    want_gpu  = gpu_info['usable']
    if not want_gpu:
        if not gpu_info['cuda_compiled']:
            print("[Sync] ⚠  PaddlePaddle not compiled with CUDA — will run on CPU "
                  "(very slow, ~8s/crop). Install: pip install paddlepaddle-gpu")
        elif gpu_info['gpu_count'] == 0:
            print("[Sync] ⚠  No CUDA GPU detected — will run on CPU "
                  "(very slow). Check nvidia-smi.")
        else:
            print("[Sync] ⚠  GPU info unclear — attempting GPU init anyway")
            want_gpu = True   # let PaddleOCR try

    # ── PaddleOCR ──────────────────────────────────────────────────────────────
    try:
        from paddleocr import PaddleOCR
        device_label = f"GPU ({gpu_info['gpu_name']})" if gpu_info['usable'] else "CPU"
        print(f"[Sync] Loading PaddleOCR on {device_label}…")
        _paddle_ocr = PaddleOCR(
            use_angle_cls=False,   # scoreboard text is always upright
            lang='en',
            use_gpu=want_gpu,
            enable_mkldnn=not want_gpu,   # MKLDNN only helps on CPU; skip on GPU
            show_log=False,
        )
        _ocr_backend = 'paddle'

        # Confirm actual device using the public API
        # paddle.device.get_device() returns e.g. 'gpu:0' or 'cpu'
        try:
            import paddle
            device_str = paddle.device.get_device()
            on_gpu = device_str.startswith('gpu') or device_str.startswith('cuda')
        except Exception:
            on_gpu = gpu_info['usable']   # best guess if API unavailable

        _ocr_on_gpu = on_gpu
        device_actual = f"GPU ✓ ({gpu_info['gpu_name']})" if on_gpu else "CPU ⚠"
        print(f"[Sync] PaddleOCR ready — device: {device_actual}")
        if not on_gpu and gpu_info['usable']:
            print("[Sync] ⚠  GPU was available but PaddleOCR is using CPU. "
                  "Reinstall: pip install paddlepaddle-gpu paddleocr --force-reinstall")

        # ── Warm-up inference — caches timing, also JIT-compiles GPU kernels ──
        try:
            import time as _t
            dummy = np.zeros((32, 64, 3), dtype=np.uint8)
            t0 = _t.time()
            _paddle_ocr.ocr(dummy, cls=False)
            _ocr_warmup_ms = round((_t.time() - t0) * 1000)
            speed_note = f"{_ocr_warmup_ms}ms warm-up"
            if not on_gpu and _ocr_warmup_ms > 2000:
                speed_note += " — very slow, confirm GPU setup"
            print(f"[Sync] PaddleOCR warm-up done: {speed_note}")
        except Exception:
            pass

        return _paddle_ocr
    except Exception as e:
        print(f"[Sync] PaddleOCR unavailable ({e}) — trying EasyOCR fallback…")

    # ── EasyOCR fallback ───────────────────────────────────────────────────────
    try:
        import easyocr
        has_gpu = gpu_info['usable']
        print(f"[Sync] Loading EasyOCR on {'GPU' if has_gpu else 'CPU'}…")
        _easy_reader = easyocr.Reader(["en"], gpu=has_gpu, verbose=False)
        _ocr_backend = 'easyocr'
        _ocr_on_gpu  = has_gpu

        # ── Warm-up ──────────────────────────────────────────────────────────
        try:
            import time as _t
            dummy = np.zeros((32, 64, 3), dtype=np.uint8)
            t0 = _t.time()
            _easy_reader.readtext(dummy, detail=1, paragraph=False)
            _ocr_warmup_ms = round((_t.time() - t0) * 1000)
            print(f"[Sync] EasyOCR warm-up done: {_ocr_warmup_ms}ms")
        except Exception:
            pass

        print(f"[Sync] EasyOCR ready — device: {'GPU' if has_gpu else 'CPU ⚠'}")
        return _easy_reader
    except ImportError:
        raise RuntimeError(
            "No OCR backend found.\n"
            "  Recommended: pip install paddlepaddle-gpu paddleocr\n"
            "  Fallback:    pip install easyocr"
        )


def _reset_ocr() -> None:
    """
    Clear the cached OCR engine so the next call to _get_ocr() rebuilds it.

    Call this when PaddleOCR raises ValueError / InvalidArgument — that error
    means the GPU executor's internal variable map is corrupted and every
    subsequent inference will fail identically.  Reinitialising creates a clean
    predictor with no stale state.
    """
    global _paddle_ocr, _easy_reader, _ocr_backend, _ocr_on_gpu, _ocr_warmup_ms
    print("[Sync] ⚠  OCR engine reset triggered (will reinitialise on next call)")
    _paddle_ocr    = None
    _easy_reader   = None
    _ocr_backend   = None
    _ocr_on_gpu    = None
    _ocr_warmup_ms = None


def _parse_paddle_result(res, det: bool) -> list[tuple]:
    """
    Normalise one PaddleOCR result list to [(box, text, conf), ...].

    PaddleOCR has two output shapes depending on the det flag:

      det=True  (default, full image with text detection):
        result[0] = [ [box_pts, [text, conf]], ... ]
        → line[0] = box_pts  (list of 4 corner coords)
        → line[1] = [text, conf]

      det=False (pre-cropped image, skip detection step):
        result[0] = [ [text, conf], ... ]
        → line[0] = text  (string)
        → line[1] = conf  (float)

    We normalise both to (box, text, conf) so all callers stay identical.
    box=None for det=False since there is no bounding box.
    """
    out = []
    if not res:
        return out
    for line in res:
        try:
            if det:
                # line = [box_pts, [text, conf]]
                box  = line[0]
                text = line[1][0]
                conf = float(line[1][1])
            else:
                # line = [text, conf]
                box  = None
                text = str(line[0])
                conf = float(line[1])
            out.append((box, text, conf))
        except Exception as _e:
            print(f"[Sync] ⚠ _parse_paddle_result: unexpected line format "
                  f"{line!r} (det={det}): {_e}")
    return out


def _readtext(img_bgr: np.ndarray) -> list[tuple]:
    """
    Unified OCR call. Returns [(box_pts, text, confidence), …].
    Normalises PaddleOCR and EasyOCR output to the same tuple format.

    Catches PaddlePaddle's InvalidArgument (var_list/name2id size mismatch)
    and retries once after reinitialising the engine.
    """
    for attempt in range(2):
        engine = _get_ocr()
        try:
            if _ocr_backend == 'paddle':
                result = engine.ocr(img_bgr, cls=False)
                if not result or not result[0]:
                    return []
                return _parse_paddle_result(result[0], det=True)
            else:
                return engine.readtext(img_bgr, detail=1, paragraph=False)
        except ValueError as e:
            if attempt == 0 and 'var_list' in str(e):
                print(f"[Sync] PaddleOCR InvalidArgument on attempt {attempt+1} — "
                      f"resetting engine and retrying: {e}")
                _reset_ocr()
                continue
            print(f"[Sync] _readtext error (attempt {attempt+1}): {e}")
            return []
        except Exception as e:
            print(f"[Sync] _readtext error (attempt {attempt+1}): {e}")
            return []
    return []


def _batch_readtext(crops: list[np.ndarray],
                    per_item_cb: Optional[Callable] = None) -> list[list[tuple]]:
    """
    Batch OCR: run PaddleOCR on a list of crops.
    Returns one result list per crop.
    Falls back to single-call loop for EasyOCR (no native batch API).

    per_item_cb(done, total, elapsed_ms) — optional, fires after each crop when set.
    When per_item_cb is provided, crops are processed one-by-one (same speed as
    PaddleOCR's internal loop on CPU; avoids a single 80s silent block).

    Catches PaddlePaddle's InvalidArgument (var_list/name2id size mismatch) and
    retries the affected crop after reinitialising the engine — once per crop.
    """
    import time as _t
    if not crops:
        return []
    _get_ocr()

    if _ocr_backend == 'paddle':
        if per_item_cb:
            # Per-crop loop — gives live progress; same throughput as batch on CPU
            out = []
            for i, crop in enumerate(crops):
                t0 = _t.time()
                result = None
                for attempt in range(2):
                    try:
                        result = _paddle_ocr.ocr(crop, cls=False)
                        break
                    except ValueError as e:
                        if attempt == 0 and 'var_list' in str(e):
                            print(f"[Sync] PaddleOCR InvalidArgument at crop {i+1} — "
                                  f"resetting and retrying")
                            _reset_ocr()
                            _get_ocr()   # reinit before retry
                            continue
                        print(f"[Sync] _batch_readtext crop {i+1} error: {e}")
                        break
                    except Exception as e:
                        print(f"[Sync] _batch_readtext crop {i+1} error: {e}")
                        break
                elapsed_ms = round((_t.time() - t0) * 1000)
                if not result or not result[0]:
                    out.append([])
                else:
                    out.append(_parse_paddle_result(result[0], det=True))
                per_item_cb(i + 1, len(crops), elapsed_ms)
            return out
        else:
            # True batch call (fast on GPU, same-speed on CPU)
            for attempt in range(2):
                try:
                    results = _paddle_ocr.ocr(crops, cls=False, det=False)  # det=False required for list of pre-cropped images
                    break
                except ValueError as e:
                    if attempt == 0 and 'var_list' in str(e):
                        print(f"[Sync] PaddleOCR InvalidArgument in batch — "
                              f"resetting and retrying one-by-one")
                        _reset_ocr()
                        _get_ocr()
                        # Fall through to per-crop fallback below
                        results = None
                        break
                    results = None
                    break
                except Exception as e:
                    print(f"[Sync] _batch_readtext batch error: {e}")
                    results = None
                    break

            if results is None:
                # Batch failed — fall back to one-by-one, det=True (single image path)
                print(f"[Sync] ⚠ Batch OCR failed — retrying {len(crops)} crops one-by-one")
                out = []
                errors = 0
                for i, crop in enumerate(crops):
                    try:
                        r = _paddle_ocr.ocr(crop, cls=False)  # single image → det=True
                        out.append(_parse_paddle_result(r[0], det=True) if r and r[0] else [])
                    except Exception as _fe:
                        print(f"[Sync] ✗ Fallback OCR error crop {i+1}/{len(crops)}: "
                              f"{type(_fe).__name__}: {_fe}")
                        errors += 1
                        out.append([])
                if errors:
                    print(f"[Sync] ✗ Fallback: {errors}/{len(crops)} crops failed")
                return out

            out = []
            for res in results:
                # det=False format: each res is [[text, conf], ...]
                out.append(_parse_paddle_result(res, det=False) if res else [])
            return out
    else:
        # EasyOCR: no batch API, loop
        out = []
        for i, c in enumerate(crops):
            t0  = _t.time()
            res = _readtext(c)
            elapsed_ms = round((_t.time() - t0) * 1000)
            out.append(res)
            if per_item_cb:
                per_item_cb(i + 1, len(crops), elapsed_ms)
        return out


# ══════════════════════════════════════════════════════════════════════════════
# Zone management  (scoreboard_zones_{slug}.json)
# ══════════════════════════════════════════════════════════════════════════════

_zone_cache: dict[str, Optional[dict]] = {}   # slug → zone_data (in-process cache)


def _team_slug(home_team: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', home_team.lower()).strip('_')


def load_scoreboard_zones(home_team: str) -> Optional[dict]:
    """
    Load pre-configured scoreboard zones for a home team.
    Zones are normalised bboxes: [nx, ny, nw, nh] (0–1 of frame size).
    Available tags: 'time', 'quarter', 'home', 'away' (not all required).
    Returns None if no zone file exists for this team.
    """
    if not home_team:
        return None
    slug = _team_slug(home_team)
    # Only cache positive hits — never cache None, so newly saved zones are
    # picked up immediately without restarting the server
    if slug in _zone_cache and _zone_cache[slug] is not None:
        return _zone_cache[slug]
    f = CACHE_DIR / f"scoreboard_zones_{slug}.json"
    if not f.exists():
        return None
    try:
        data = json.loads(f.read_text(encoding='utf-8'))
        _zone_cache[slug] = data
        return data
    except Exception:
        return None


def get_zone_nbbox(home_team: str, tag: str) -> Optional[list]:
    """
    Return normalised bbox [nx, ny, nw, nh] for a named zone tag.
    tag = 'time' | 'quarter' | 'home' | 'away'
    Returns None if not configured.
    """
    zd = load_scoreboard_zones(home_team)
    if not zd:
        return None
    zone = zd.get('zones', {}).get(tag)
    return zone.get('nbbox') if zone else None


# ══════════════════════════════════════════════════════════════════════════════
# Image preprocessing helpers
# ══════════════════════════════════════════════════════════════════════════════

def _crop_zone(img_bgr: np.ndarray, nbbox: list,
               min_h: int = 120,
               fixed_w: int = 320) -> Optional[np.ndarray]:
    """
    Crop a normalised zone [nx, ny, nw, nh] from img_bgr.

    Upscales so the crop height is at least min_h pixels (better OCR accuracy),
    then resizes width to fixed_w so every crop fed to PaddleOCR has the same
    dimensions.

    WHY fixed_w matters: PaddlePaddle's static-graph GPU executor builds its
    internal variable map on the first inference call.  If a subsequent crop has
    a different width the executor tries to partially re-optimise and leaves
    var_list (N) and name2id (N+1) out of sync → ValueError: InvalidArgument.
    Fixing width eliminates variable shapes entirely.

    Returns None if the crop is degenerate.
    """
    import cv2
    H, W = img_bgr.shape[:2]
    nx, ny, nw, nh = nbbox
    x0  = max(0, int(nx * W));       y0  = max(0, int(ny * H))
    x1  = min(W, int((nx + nw) * W)); y1  = min(H, int((ny + nh) * H))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    crop = img_bgr[y0:y1, x0:x1]

    # Step 1: scale so height ≥ min_h  (improves OCR on thin scoreboards)
    scale = max(1, int(np.ceil(min_h / max(y1 - y0, 1))))
    if scale > 1:
        crop = cv2.resize(crop, ((x1 - x0) * scale, (y1 - y0) * scale),
                          interpolation=cv2.INTER_CUBIC)

    # Step 2: fix width to fixed_w so all crops are the same shape
    # (prevents PaddlePaddle GPU InvalidArgument / var_list mismatch)
    h_now, w_now = crop.shape[:2]
    if w_now != fixed_w:
        new_h = max(1, int(h_now * fixed_w / w_now))
        crop = cv2.resize(crop, (fixed_w, new_h), interpolation=cv2.INTER_CUBIC)

    return crop


def _variants(crop: np.ndarray) -> list[np.ndarray]:
    """
    Return [original, inverted] crops.
    Trying both handles white-on-dark and dark-on-white scoreboards.
    """
    import cv2
    return [crop, cv2.bitwise_not(crop)]





# ══════════════════════════════════════════════════════════════════════════════
# Clock and quarter parsers
# ══════════════════════════════════════════════════════════════════════════════

def _parse_clock(text: str) -> Optional[int]:
    """
    Parse game-clock text → remaining seconds (int), or None if unparseable.

    Handles:
      • Standard MM:SS  — "7:58" "10:00" "0:45"
      • Last-minute SS:t — "59:8" "42:3" "07:1"  (tenths, OCR reads dot as colon)

    Also normalises common OCR substitutions before matching:
      • pipe  '|' → ':'   (OCR often misreads colon as pipe)
      • Cyrillic/Latin 'О'/'о' → '0'  (letter O misread as zero)
      • 'I'/'l' adjacent to digits → '1'/'1'
    """
    # ── Normalise OCR noise ───────────────────────────────────────────────────
    t = (text.strip()
         .replace('|', ':')       # pipe  → colon
         .replace('\u041e', '0')  # Cyrillic О → 0
         .replace('\u043e', '0')  # Cyrillic о → 0
         )

    # ── Primary: MM:SS ────────────────────────────────────────────────────────
    m = CLOCK_RE.search(t)
    if m:
        total = int(m.group(1)) * 60 + int(m.group(2))
        return total if 0 < total <= MAX_CLOCK_S else None

    # ── Fallback: SS:t (last-minute tenths, e.g. "59:8" → 59 s) ─────────────
    ms = CLOCK_SUBSEC_RE.search(t)
    if ms:
        secs = int(ms.group(1))
        return secs if 0 < secs <= 60 else None

    return None


def _parse_quarter(text: str) -> Optional[int]:
    """
    Parse quarter number from OCR text.
    Accepts: "1", "1st", "Q1", "2nd", "3rd", "4th", "4Q" etc.
    Returns 1–4 or None.
    """
    # Direct digit patterns
    m = QUARTER_RE.search(text.strip())
    if m:
        val = int(m.group(1) or m.group(2) or m.group(3))
        return val if 1 <= val <= 4 else None
    return None


# ══════════════════════════════════════════════════════════════════════════════
# Single-zone OCR helpers
# ══════════════════════════════════════════════════════════════════════════════

def _ocr_zone(img_bgr: np.ndarray, nbbox: list) -> list[dict]:
    """
    OCR a single normalised zone.
    Returns [{'text': str, 'conf': float}, …] (deduplicated by text).
    """
    crop = _crop_zone(img_bgr, nbbox)
    if crop is None:
        return []
    seen: dict[str, dict] = {}
    for variant in _variants(crop):
        try:
            for _box, text, conf in _readtext(variant):
                text = text.strip()
                if not text or conf < 0.08:
                    continue
                k = text.lower()
                if k not in seen or conf > seen[k]['conf']:
                    seen[k] = {'text': text, 'conf': round(float(conf), 3)}
        except Exception:
            continue
    return list(seen.values())


def _best_clock_in_results(results: list[dict]) -> Optional[dict]:
    """Find the best valid clock reading from a list of OCR results."""
    best, best_c = None, -1.0
    for r in results:
        rem = _parse_clock(r['text'])
        if rem and rem >= CLOCK_MIN_ACTIVE and r['conf'] > best_c:
            best_c = r['conf']
            best   = {'remaining_s': rem, 'clock_str': r['text'], 'conf': r['conf']}
    return best


def _best_quarter_in_results(results: list[dict]) -> Optional[dict]:
    """Find the best valid quarter number from a list of OCR results."""
    best, best_c = None, -1.0
    for r in results:
        q = _parse_quarter(r['text'])
        if q and r['conf'] > best_c:
            best_c = r['conf']
            best   = {'quarter': q, 'quarter_str': r['text'], 'conf': r['conf']}
    return best


# ══════════════════════════════════════════════════════════════════════════════
# OCR overlay region  (used by file-based probe_timestamp)
# ══════════════════════════════════════════════════════════════════════════════




# ══════════════════════════════════════════════════════════════════════════════
# Master OCR dispatcher  (used by file-based probe_timestamp)
# ══════════════════════════════════════════════════════════════════════════════

def ocr_for_clock(img_path: Path, home_team: str = None) -> Optional[dict]:
    """
    Find the game clock in a saved frame image using configured zones ONLY.

    Raises ZonesNotConfiguredError if no zone file exists for home_team.
    Returns dict with clock info, or None if the zone produced no readable clock.
    """
    import cv2
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    return _ocr_clock_and_quarter_from_array(img, home_team)['clock']


def ocr_for_clock_and_quarter(img_path: Path,
                               home_team: str = None) -> dict:
    """
    Read both clock and quarter from a saved frame image using zones only.
    Returns {'clock': dict|None, 'quarter': dict|None}.

    Raises ZonesNotConfiguredError if zones are missing.
    """
    import cv2
    img = cv2.imread(str(img_path))
    if img is None:
        return {'clock': None, 'quarter': None}
    return _ocr_clock_and_quarter_from_array(img, home_team)


# ══════════════════════════════════════════════════════════════════════════════
# No-zones error sentinel
# ══════════════════════════════════════════════════════════════════════════════

class ZonesNotConfiguredError(Exception):
    """
    Raised (or returned as a sentinel) whenever sync is attempted without
    a scoreboard zone file for the home team.

    The UI should catch this and redirect the user to the Zone Detection tab
    so they can draw the 'time' and 'quarter' boxes before running sync.

    Attributes
    ----------
    home_team : str | None
        Team name that is missing a zone file, or None if no home_team was
        passed at all.
    zone_file : str
        Expected path of the missing zone file.
    redirect : str
        UI hint — always 'zone_detection_tab'.
    """
    def __init__(self, home_team: Optional[str] = None):
        self.home_team = home_team
        slug = _team_slug(home_team) if home_team else '<unknown>'
        self.zone_file = str(CACHE_DIR / f"scoreboard_zones_{slug}.json")
        self.redirect  = 'zone_detection_tab'
        msg = (
            f"No scoreboard zones configured for '{home_team}'.\n"
            f"Expected file: {self.zone_file}\n"
            f"→ Go to the Zone Detection tab and draw the 'time' and "
            f"'quarter' boxes on a sample frame, then save."
        )
        super().__init__(msg)

    def to_dict(self) -> dict:
        """Serialisable form for API / progress_cb error payloads."""
        return {
            'error':     'zones_not_configured',
            'home_team': self.home_team,
            'zone_file': self.zone_file,
            'redirect':  self.redirect,
            'message':   str(self),
        }


def check_zones(home_team: Optional[str]) -> dict:
    """
    Public helper — call this before running sync to verify zones are ready.

    Returns
    -------
    {
      'ok':            bool,   ← False means "go configure zones first"
      'has_time':      bool,
      'has_quarter':   bool,
      'home_team':     str,
      'zone_file':     str,
      'redirect':      'zone_detection_tab'  ← only present when ok=False
    }
    """
    slug      = _team_slug(home_team) if home_team else ''
    zone_file = str(CACHE_DIR / f"scoreboard_zones_{slug}.json")
    zd        = load_scoreboard_zones(home_team) if home_team else None
    zones     = zd.get('zones', {}) if zd else {}
    has_time  = bool(zones.get('time'))
    has_qtr   = bool(zones.get('quarter'))
    ok        = has_time   # 'time' zone is the hard requirement; quarter is optional

    result = {
        'ok':          ok,
        'has_time':    has_time,
        'has_quarter': has_qtr,
        'home_team':   home_team or '',
        'zone_file':   zone_file,
    }
    if not ok:
        result['redirect'] = 'zone_detection_tab'
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Core in-memory OCR  (used by fast dense scan — no disk I/O)
# ══════════════════════════════════════════════════════════════════════════════

def _ocr_clock_and_quarter_from_array(
        img_bgr: np.ndarray,
        home_team: str = None) -> dict:
    """
    Run clock + quarter OCR on a numpy BGR frame using configured zones ONLY.

    Returns
    -------
    {'clock': dict|None, 'quarter': dict|None}

    Raises
    ------
    ZonesNotConfiguredError
        If home_team has no zone file, or the zone file has no 'time' zone.
        The caller must catch this and redirect the user to the Zone Detection
        tab — there is no automatic fallback (no Hough, no strip scan).
    """
    if img_bgr is None:
        return {'clock': None, 'quarter': None}

    # ── Zones are the ONLY path — raise immediately if missing ────────────────
    zd = load_scoreboard_zones(home_team) if home_team else None
    if not zd or not zd.get('zones', {}).get('time'):
        raise ZonesNotConfiguredError(home_team)

    zones = zd['zones']

    # ── Time zone (required) ──────────────────────────────────────────────────
    texts     = _ocr_zone(img_bgr, zones['time']['nbbox'])
    clock_res = _best_clock_in_results(texts)
    if clock_res:
        clock_res['source'] = 'zone_time'

    # ── Quarter zone (optional — don't fail if missing) ───────────────────────
    quarter_res = None
    if zones.get('quarter'):
        qtexts      = _ocr_zone(img_bgr, zones['quarter']['nbbox'])
        quarter_res = _best_quarter_in_results(qtexts)
        if quarter_res:
            quarter_res['source'] = 'zone_quarter'

    return {'clock': clock_res, 'quarter': quarter_res}


# Convenience wrapper (backward-compatible with existing callers)
def _ocr_clock_from_array(img_bgr: np.ndarray,
                           home_team: str = None) -> Optional[dict]:
    return _ocr_clock_and_quarter_from_array(img_bgr, home_team)['clock']


# ══════════════════════════════════════════════════════════════════════════════
# Batch OCR  — extract N frames in parallel then OCR in one GPU call
# ══════════════════════════════════════════════════════════════════════════════

def _extract_crops_for_batch(stream_url: str, timestamps: list[float],
                              home_team: str = None,
                              workers: int = SCAN_WORKERS,
                              width: int = WIDTH_LOW,
                              per_frame_cb: Optional[Callable] = None) -> list[tuple]:
    """
    Extract frames in parallel and crop the 'time' zone from each.
    Returns [(ts, [crop_original, crop_inverted] | None), …].

    per_frame_cb(ts, done, total, got_frame) — called as each future resolves.

    Raises
    ------
    ZonesNotConfiguredError
        Immediately, before any frame is extracted, if the 'time' zone is
        not configured for home_team.  Caller must redirect to Zone Detection.
    """
    import cv2

    # Hard requirement — no zone means we cannot proceed
    nbbox = get_zone_nbbox(home_team, 'time') if home_team else None
    if nbbox is None:
        raise ZonesNotConfiguredError(home_team)

    def _get_one(ts: float):
        img = extract_frame_array(stream_url, ts, width=width)
        if img is None:
            return ts, None
        crop = _crop_zone(img, nbbox)
        if crop is None:
            return ts, None
        return ts, [crop, cv2.bitwise_not(crop)]

    results: list = [None] * len(timestamps)
    total     = len(timestamps)
    completed = [0]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_get_one, float(t)): i
                for i, t in enumerate(timestamps)}
        for fut in as_completed(futs):
            idx = futs[fut]
            try:
                results[idx] = fut.result()
            except Exception:
                results[idx] = (timestamps[idx], None)
            completed[0] += 1
            if per_frame_cb:
                ts_val    = results[idx][0]
                got_frame = results[idx][1] is not None
                per_frame_cb(ts_val, completed[0], total, got_frame)

    return results   # [(ts, [crop_variant, …] | None)]


def _batch_ocr_timestamps(stream_url: str, timestamps: list[float],
                           home_team: str = None,
                           workers: int = SCAN_WORKERS,
                           batch_size: int = OCR_BATCH_SIZE,
                           per_frame_cb: Optional[Callable] = None,
                           ocr_start_cb: Optional[Callable] = None,
                           ocr_chunk_cb: Optional[Callable] = None) -> dict[float, Optional[dict]]:
    """
    Extract + OCR a list of timestamps using batched GPU inference.

    Pipeline:
      1. Extract frames in parallel (I/O bound)    → N workers
      2. Collect all crops
      3. Run PaddleOCR on all crops in one batch   → single GPU dispatch
      4. Parse clock values from results

    per_frame_cb(ts, done, total, got_frame)              — fires as each frame extraction completes.
    ocr_start_cb(n_crops)                                 — fires just before the OCR batch begins.
    ocr_chunk_cb(crops_done, crops_total, chunk_i, n_chunks) — fires after each OCR chunk completes.

    Returns {ts: {'remaining_s', 'clock_str', 'conf'} | None}
    """
    if not timestamps:
        return {}

    # Step 1 & 2: parallel extraction
    extracted = _extract_crops_for_batch(stream_url, timestamps, home_team, workers,
                                          per_frame_cb=per_frame_cb)

    # Build flat list of (ts, variant_idx, crop_bgr) for batch OCR
    flat_crops: list[np.ndarray] = []
    flat_meta:  list[tuple]      = []   # (ts, variant_idx)

    for ts, variants in extracted:
        if variants is None:
            continue
        for vi, crop in enumerate(variants):
            if crop is not None and crop.size > 50:
                flat_crops.append(crop)
                flat_meta.append((ts, vi))

    if not flat_crops:
        return {ts: None for ts, _ in extracted}

    # Notify caller that OCR is about to start (useful for first-call model load delay)
    if ocr_start_cb:
        ocr_start_cb(len(flat_crops))

    # Step 3: batch OCR in chunks — fire ocr_chunk_cb after each so alive_at stays fresh
    all_ocr_results: list[list[tuple]] = []
    n_chunks  = max(1, -(-len(flat_crops) // batch_size))   # ceil division
    chunk_idx = 0
    crops_done_total = [0]

    for start in range(0, len(flat_crops), batch_size):
        chunk      = flat_crops[start:start + batch_size]
        chunk_idx += 1

        # Build a per-crop callback if the caller wants granular progress
        per_item: Optional[Callable] = None
        if ocr_chunk_cb:
            chunk_start = start
            def _make_item_cb(_chunk_start, _chunk_i, _n_chunks, _total):
                def _item_cb(done_in_chunk, chunk_size, elapsed_ms):
                    absolute = _chunk_start + done_in_chunk
                    ocr_chunk_cb(absolute, _total, _chunk_i, _n_chunks, elapsed_ms)
                return _item_cb
            per_item = _make_item_cb(chunk_start, chunk_idx, n_chunks, len(flat_crops))

        all_ocr_results.extend(_batch_readtext(chunk, per_item_cb=per_item))

    # Step 4: parse clocks — keep best result per timestamp
    results: dict[float, Optional[dict]] = {ts: None for ts, _ in extracted}

    for (ts, vi), ocr_lines in zip(flat_meta, all_ocr_results):
        for _box, text, conf in ocr_lines:
            if conf < OCR_CONF_MIN:
                continue
            rem = _parse_clock(text)
            if rem is None or rem < CLOCK_MIN_ACTIVE:
                continue
            current = results.get(ts)
            if current is None or conf > current['conf']:
                results[ts] = {
                    'remaining_s': rem,
                    'clock_str':   text.strip(),
                    'conf':        round(float(conf), 3),
                }

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Single-timestamp probe (file-backed, for Phase 1 & 2)
# ══════════════════════════════════════════════════════════════════════════════

def _save_frame_meta(video_id: str, ts_s: float, meta: dict):
    from common import sanitize_json
    cache = CACHE_DIR / f"sync_{video_id}_frame_meta.json"
    data: dict = {}
    if cache.exists():
        try:
            data = json.loads(cache.read_text(encoding='utf-8'))
        except Exception:
            pass
    data[f"{ts_s:.1f}"] = sanitize_json(meta)
    try:
        cache.write_text(json.dumps(data), encoding='utf-8')
        (CACHE_DIR / f"sync_{video_id}_latest_probe.json").write_text(
            json.dumps(sanitize_json(meta)), encoding='utf-8')
    except Exception:
        pass


def probe_timestamp(stream_url: str, ts_s: float, video_id: str,
                    home_team: str = None) -> Optional[dict]:
    """
    Extract frame at ts_s, OCR using configured zones, return clock info.
    Saves frame to disk (for UI) and persists metadata.

    Returns dict with frame_path always set if frame was extracted.
    clock_str/remaining_s are None if no clock found.
    Returns None only if frame extraction itself failed.
    """
    fp = extract_frame(stream_url, ts_s, video_id)
    if fp is None:
        return None

    # May raise ZonesNotConfiguredError — intentionally not caught here
    result = ocr_for_clock_and_quarter(fp, home_team=home_team)
    clk    = result['clock']
    qtr    = result['quarter']

    # Also read score zones if configured
    score_home, score_away = None, None
    try:
        zd = load_scoreboard_zones(home_team) if home_team else None
        if zd:
            import cv2
            img = cv2.imread(str(fp))
            if img is not None:
                zones = zd.get('zones', {})
                if zones.get('home'):
                    htexts = _ocr_zone(img, zones['home']['nbbox'])
                    for _, text, conf in htexts:
                        if conf > 0.3 and text.strip().isdigit():
                            score_home = int(text.strip()); break
                if zones.get('away'):
                    atexts = _ocr_zone(img, zones['away']['nbbox'])
                    for _, text, conf in atexts:
                        if conf > 0.3 and text.strip().isdigit():
                            score_away = int(text.strip()); break
    except Exception:
        pass

    meta = {
        'video_ts_s':  round(ts_s, 1),
        'remaining_s': clk['remaining_s'] if clk else None,
        'clock_str':   clk.get('clock_str') if clk else None,
        'conf':        clk.get('conf', 0.0) if clk else 0.0,
        'source':      clk.get('source', '') if clk else '',
        'quarter':     qtr.get('quarter') if qtr else None,
        'score_home':  score_home,
        'score_away':  score_away,
        'frame_path':  str(fp.relative_to(BASE_DIR)),
    }
    _save_frame_meta(video_id, ts_s, meta)
    return meta


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline diagnostic — tests every layer independently
# ══════════════════════════════════════════════════════════════════════════════

def probe_pipeline(video_id: str, home_team: str = None,
                   ts_s: float = None) -> dict:
    """
    Test every layer of the sync pipeline independently and report pass/fail.

    This is the tool to run when phase 3/4 returns no clocks but test-frame
    works — the two paths are completely different and only this function tests
    the VCB path directly.

    Layers tested
    ─────────────
    1. stream_url      — can yt-dlp get a 720p direct URL?
    2. scan_url        — can yt-dlp get a low-bitrate URL?
    3. stream_frame    — can ffmpeg seek + extract one frame via stream_url?
                         (same path as probe_timestamp / test-frame button)
    4. vcb_download    — can VCB download a 60-s chunk with OCR_CHUNK_QUALITY?
    5. vcb_frame       — can ffmpeg extract a frame from that local chunk?
    6. ocr_stream      — does OCR find a clock in the stream-extracted frame?
    7. ocr_vcb         — does OCR find a clock in the VCB-extracted frame?

    Returns a dict with a 'steps' list and an 'ok' bool.
    """
    import time as _t
    import cv2
    results = {'video_id': video_id, 'home_team': home_team, 'ok': False, 'steps': []}

    def step(name, fn):
        t0 = _t.time()
        try:
            val = fn()
            elapsed = round((_t.time() - t0) * 1000)
            ok = val is not None and val is not False
            entry = {'name': name, 'ok': ok, 'ms': elapsed,
                     'detail': str(val)[:120] if ok else 'FAILED / None'}
        except Exception as e:
            elapsed = round((_t.time() - t0) * 1000)
            entry = {'name': name, 'ok': False, 'ms': elapsed, 'detail': f'Exception: {e}'}
            val = None
        results['steps'].append(entry)
        ok_str = '✓' if entry['ok'] else '✗'
        print(f"[Pipeline] {ok_str} {name} ({elapsed}ms): {entry['detail']}")
        return val if entry['ok'] else None

    # Default probe timestamp — use 20% into the video (likely active play)
    probe_ts = ts_s
    if probe_ts is None:
        try:
            url_tmp = get_stream_url(video_id)
            dur = get_video_duration(url_tmp) if url_tmp else 7200.0
            probe_ts = round(dur * 0.2, 1)
        except Exception:
            probe_ts = 1200.0
    print(f"[Pipeline] Probing video_id={video_id} home_team={home_team} ts={probe_ts}s")

    # Step 1: stream URL
    stream_url = step('stream_url', lambda: get_stream_url(video_id))

    # Step 2: scan URL (low-bitrate)
    scan_url = step('scan_url', lambda: get_stream_url_scan(video_id))

    # Step 3: frame via stream (same path as test-frame button)
    stream_frame = None
    if stream_url:
        stream_frame = step('stream_frame',
                            lambda: extract_frame_array(stream_url, probe_ts, width=WIDTH_LOW))
    else:
        results['steps'].append({'name': 'stream_frame', 'ok': False, 'ms': 0,
                                  'detail': 'skipped — no stream_url'})

    # Step 4: VCB chunk download
    vcb_chunk_ok = [False]
    vcb_buf = [None]
    def _try_vcb_download():
        buf = VideoChunkBuffer(video_id, quality=OCR_CHUNK_QUALITY,
                               chunk_duration_s=60, download_workers=1)
        vcb_buf[0] = buf
        buf.prefetch([probe_ts])
        chunk_key = buf.ts_to_chunk_key(probe_ts)
        # Wait for download (up to 60s)
        chunk_path = buf._get_chunk(chunk_key)
        if chunk_path and chunk_path.exists() and chunk_path.stat().st_size > 2000:
            vcb_chunk_ok[0] = True
            return f"{chunk_path.name} ({chunk_path.stat().st_size//1024}KB)"
        return None
    step('vcb_download', _try_vcb_download)

    # Step 5: frame via VCB
    vcb_frame = None
    if vcb_chunk_ok[0] and vcb_buf[0]:
        vcb_frame = step('vcb_frame',
                         lambda: vcb_buf[0].extract_frame(probe_ts, width=WIDTH_LOW))
    else:
        results['steps'].append({'name': 'vcb_frame', 'ok': False, 'ms': 0,
                                  'detail': 'skipped — chunk download failed'})

    # Step 6: OCR on stream frame
    if stream_frame is not None and home_team:
        def _ocr_stream():
            try:
                res = _ocr_clock_and_quarter_from_array(stream_frame, home_team)
                clk = res.get('clock')
                return f"{clk['clock_str']} conf={clk['conf']:.2f}" if clk else 'no clock found'
            except ZonesNotConfiguredError:
                return 'ZonesNotConfiguredError — configure zones first'
        step('ocr_stream', _ocr_stream)
    else:
        results['steps'].append({'name': 'ocr_stream', 'ok': False, 'ms': 0,
                                  'detail': 'skipped — no frame or no home_team'})

    # Step 7: OCR on VCB frame
    if vcb_frame is not None and home_team:
        def _ocr_vcb():
            try:
                res = _ocr_clock_and_quarter_from_array(vcb_frame, home_team)
                clk = res.get('clock')
                return f"{clk['clock_str']} conf={clk['conf']:.2f}" if clk else 'no clock found'
            except ZonesNotConfiguredError:
                return 'ZonesNotConfiguredError'
        step('ocr_vcb', _ocr_vcb)
    else:
        results['steps'].append({'name': 'ocr_vcb', 'ok': False, 'ms': 0,
                                  'detail': 'skipped — no VCB frame or no home_team'})

    # Cleanup
    if vcb_buf[0]:
        try: vcb_buf[0].close()
        except Exception: pass

    results['ok'] = all(s['ok'] for s in results['steps'] if 'skipped' not in s['detail'])
    results['probe_ts'] = probe_ts

    # Diagnosis summary
    failed = [s for s in results['steps'] if not s['ok'] and 'skipped' not in s['detail']]
    if not failed:
        results['diagnosis'] = 'All pipeline layers OK — sync should work'
    elif any(s['name'] == 'vcb_download' for s in failed):
        results['diagnosis'] = (
            'VCB chunk download FAILED. '
            'This is why phase 3/4 returns no clocks even when test-frame works. '
            f'Quality used: {OCR_CHUNK_QUALITY[:60]}. '
            'Check yt-dlp version and network access.'
        )
    elif any(s['name'] == 'vcb_frame' for s in failed):
        results['diagnosis'] = 'Chunk downloaded but ffmpeg cannot extract frames from it — possible corrupt download'
    elif any(s['name'] in ('ocr_stream', 'ocr_vcb') for s in failed):
        results['diagnosis'] = 'Frames extracted but OCR finds no clock — check zone configuration'
    elif any(s['name'] in ('stream_url', 'scan_url') for s in failed):
        results['diagnosis'] = 'Cannot get stream URL — check yt-dlp installation and video availability'
    else:
        results['diagnosis'] = f"Failed steps: {[s['name'] for s in failed]}"

    print(f"[Pipeline] {'OK' if results['ok'] else 'ISSUES FOUND'}: {results['diagnosis']}")
    return results

def _ocr_rem(stream_url: str, ts_s: float, home_team: str,
             workers: int = 2) -> Optional[int]:
    """Quick single-timestamp OCR via stream seek. Returns remaining_s or None."""
    raw = _batch_ocr_timestamps(stream_url, [ts_s], home_team, workers, 4)
    r   = raw.get(ts_s)
    return r['remaining_s'] if r else None


def _ocr_rem_segment(video_id: str, ts_s: float, home_team: str,
                     quality: str = OCR_CHUNK_QUALITY,
                     buf: 'VideoChunkBuffer' = None) -> Optional[int]:
    """
    Single-timestamp OCR via chunk buffer.
    If buf is provided (shared VideoChunkBuffer), reuses its cached chunks.
    Otherwise creates a minimal one-shot buffer.
    """
    if buf is not None:
        img = buf.extract_frame(ts_s, width=WIDTH_LOW)
    else:
        img = extract_frame_via_segment(video_id, ts_s,
                                        width=WIDTH_LOW, quality=quality)
    if img is None:
        return None
    try:
        result = _ocr_clock_and_quarter_from_array(img, home_team)
        clk = result.get('clock')
        return clk['remaining_s'] if clk else None
    except ZonesNotConfiguredError:
        raise
    except Exception:
        return None


def _ocr_multi_segment(video_id: str, timestamps: list[float], home_team: str,
                        workers: int = SCAN_WORKERS,
                        quality: str = OCR_CHUNK_QUALITY,
                        per_frame_cb: Optional[Callable] = None,
                        buf: 'VideoChunkBuffer' = None
                        ) -> dict[float, Optional[int]]:
    """
    Parallel chunk-based OCR for multiple timestamps.

    If buf is provided, uses its chunk cache (avoids re-downloading chunks
    that are already cached from a previous call in the same search).
    Otherwise creates a temporary buffer for this batch only.

    Downloads all needed chunks in parallel first, then extracts frames
    locally (fast), then OCRs in one GPU batch.
    """
    import cv2
    close_buf = buf is None
    if buf is None:
        buf = VideoChunkBuffer(
            video_id, quality=quality,
            chunk_duration_s=60,
            download_workers=workers,
        )

    try:
        # Kick off all chunk downloads in parallel
        buf.prefetch(timestamps)

        # Extract frames (downloads complete in background, extract as ready)
        nbbox = get_zone_nbbox(home_team, 'time') if home_team else None
        if nbbox is None:
            raise ZonesNotConfiguredError(home_team)

        total    = len(timestamps)
        done_n   = [0]
        crops_by_ts: dict[float, list] = {}

        def _get_one(ts):
            img = buf.extract_frame(float(ts), width=WIDTH_LOW)
            if img is None:
                return float(ts), None
            crop = _crop_zone(img, nbbox)
            if crop is None:
                return float(ts), None
            return float(ts), [crop, cv2.bitwise_not(crop)]

        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=min(workers * 2, 16)) as ex:
            futs = {ex.submit(_get_one, float(ts)): float(ts) for ts in timestamps}
            for fut in as_completed(futs):
                ts_val = futs[fut]
                try:
                    ts_r, variants = fut.result()
                    crops_by_ts[ts_r] = variants
                except Exception:
                    crops_by_ts[ts_val] = None
                done_n[0] += 1
                if per_frame_cb:
                    got = crops_by_ts.get(ts_val) is not None
                    per_frame_cb(ts_val, done_n[0], total, got)

        # Batch OCR all crops
        flat_crops: list = []
        flat_meta:  list = []
        for ts in timestamps:
            variants = crops_by_ts.get(float(ts))
            if variants is None:
                continue
            for vi, crop in enumerate(variants):
                if crop is not None and crop.size > 50:
                    flat_crops.append(crop)
                    flat_meta.append((float(ts), vi))

        results: dict[float, Optional[int]] = {float(ts): None for ts in timestamps}
        if not flat_crops:
            return results

        all_ocr = []
        for start in range(0, len(flat_crops), OCR_BATCH_SIZE):
            all_ocr.extend(_batch_readtext(flat_crops[start:start + OCR_BATCH_SIZE]))

        for (ts, vi), ocr_lines in zip(flat_meta, all_ocr):
            for _box, text, conf in ocr_lines:
                if conf < OCR_CONF_MIN:
                    continue
                rem = _parse_clock(text)
                if rem is None or rem < CLOCK_MIN_ACTIVE:
                    continue
                if results[ts] is None:
                    results[ts] = rem

        return results

    finally:
        if close_buf:
            buf.close()


def _ocr_multi(stream_url: str, timestamps: list[float], home_team: str,
               workers: int = SCAN_WORKERS,
               per_frame_cb: Optional[Callable] = None,
               ocr_start_cb: Optional[Callable] = None,
               ocr_chunk_cb: Optional[Callable] = None) -> dict[float, Optional[dict]]:
    """Batch OCR multiple timestamps. Returns {ts: remaining_s | None}."""
    raw = _batch_ocr_timestamps(stream_url, timestamps, home_team, workers, OCR_BATCH_SIZE,
                                 per_frame_cb=per_frame_cb, ocr_start_cb=ocr_start_cb,
                                 ocr_chunk_cb=ocr_chunk_cb)
    return {ts: (r['remaining_s'] if r else None) for ts, r in raw.items()}


def _consensus_ocr(stream_url: str, center_ts: float, home_team: str,
                   spread_s: float = 20, n: int = 3,
                   workers: int = SCAN_WORKERS) -> Optional[int]:
    """
    Probe n timestamps spread around center_ts.
    Return a clock reading that is consistent with at least one other reading
    (adjusted for elapsed time). Falls back to best single reading.
    """
    if n == 1:
        return _ocr_rem(stream_url, center_ts, home_team, workers)

    step = spread_s / max(n - 1, 1)
    tss  = sorted(set(max(0, center_ts + (i - n // 2) * step) for i in range(n)))

    raw  = _ocr_multi(stream_url, tss, home_team, workers)
    hits = sorted([(ts, rem) for ts, rem in raw.items() if rem is not None])

    if not hits:
        return None
    if len(hits) == 1:
        return hits[0][1]

    # Two readings are consistent if the clock-delta is close to elapsed time (running)
    # or close to 0 (stopped) — either way they agree on what the clock said
    for i in range(len(hits)):
        for j in range(i + 1, len(hits)):
            ts1, rem1 = hits[i]
            ts2, rem2 = hits[j]
            elapsed  = ts2 - ts1
            clk_diff = rem1 - rem2
            if abs(clk_diff - elapsed) <= 10 or abs(clk_diff) <= 6:
                return rem1   # consistent pair — return earlier reading
    # No clean consensus — return the median value
    vals = sorted(r for _, r in hits)
    return vals[len(vals) // 2]


# ══════════════════════════════════════════════════════════════════════════════
# Phase 1 — Live zone detection
# ══════════════════════════════════════════════════════════════════════════════

def find_live_zones(video_id: str, stream_url: str, duration: float,
                    home_team: str,
                    n_probes: int = LIVE_ZONE_PROBES,
                    force: bool = False,
                    workers: int = SCAN_WORKERS,
                    progress_cb: Callable = None) -> tuple:
    """
    Phase 1: Scan the full video to find windows where OCR works.
    Probes n_probes evenly spaced timestamps. Groups hits into live windows.
    Returns (live_windows, probe_hits).
    live_windows: [(vts_start, vts_end), ...]
    probe_hits:   [(ts, remaining_s | None), ...]
    """
    cache_file = CACHE_DIR / f"sync_{video_id}_live_zones.json"
    if cache_file.exists() and not force:
        d       = json.loads(cache_file.read_text(encoding='utf-8'))
        hits    = [(h['ts'], h['rem']) for h in d['hits']]
        windows = [tuple(w) for w in d['windows']]
        n_hits  = sum(1 for _, r in hits if r is not None)
        print(f"[Sync] Phase 1 cached: {n_hits}/{len(hits)} hits, "
              f"{len(windows)} live window(s)")
        return windows, hits

    step       = duration / (n_probes + 1)
    timestamps = [step * (i + 1) for i in range(n_probes)]

    import time as _t
    t_start = _t.time()

    print(f"[Sync] Phase 1: probing {n_probes} timestamps across "
          f"{duration/60:.0f}min video…")

    if progress_cb:
        progress_cb("phase1", 0.02,
                    f"Phase 1 — extracting {n_probes} frames in parallel ({workers} workers)…",
                    extra={'frames_done': 0, 'frames_total': n_probes, 'elapsed_s': 0})

    # ── Per-frame callback — fires in real time as each ffmpeg completes ──────
    def _frame_cb(ts_val, done, total, got_frame):
        pct     = 0.05 + 0.55 * (done / total)   # 5% → 60% of phase 1
        elapsed = round(_t.time() - t_start, 1)
        icon    = '✓' if got_frame else '—'
        msg     = (f"Extracting frames: {done}/{total} "
                   f"({icon} @{ts_val/60:.0f}min)")
        print(f"[Sync] Phase 1: {msg}")
        if progress_cb:
            progress_cb("phase1", pct, msg,
                        extra={'frames_done': done, 'frames_total': total,
                               'elapsed_s': elapsed})

    # ── OCR-start callback — fires when model load + GPU batch begins ─────────
    def _ocr_cb(n_crops):
        elapsed    = round(_t.time() - t_start, 1)
        device_lbl = ('GPU ✓' if _ocr_on_gpu else 'CPU ⚠ SLOW') if _ocr_on_gpu is not None else '?'
        msg = f"Running OCR on {n_crops} crops [{_ocr_backend or '?'} · {device_lbl}] — waiting for first crop…"
        print(f"[Sync] Phase 1: {msg}")
        if progress_cb:
            progress_cb("phase1", 0.62, msg,
                        extra={'frames_done': n_probes, 'frames_total': n_probes,
                               'elapsed_s': elapsed})

    # ── OCR-crop callback — fires after EVERY single crop inference ──────────
    def _ocr_chunk_cb(crops_done, crops_total, chunk_i, n_chunks, elapsed_ms):
        elapsed    = round(_t.time() - t_start, 1)
        device_lbl = ('GPU' if _ocr_on_gpu else 'CPU') if _ocr_on_gpu is not None else '?'
        speed      = f"{elapsed_ms}ms/crop [{device_lbl}]"
        remaining  = round((crops_total - crops_done) * elapsed_ms / 1000)
        msg = (f"OCR: crop {crops_done}/{crops_total} "
               f"({speed}, ~{remaining}s left, {elapsed}s total)")
        print(f"[Sync] Phase 1: {msg}")
        if progress_cb:
            pct = 0.62 + 0.35 * (crops_done / crops_total)
            progress_cb("phase1", pct, msg,
                        extra={'frames_done': n_probes, 'frames_total': n_probes,
                               'elapsed_s': elapsed})

    raw = _ocr_multi(stream_url, timestamps, home_team, workers,
                     per_frame_cb=_frame_cb, ocr_start_cb=_ocr_cb,
                     ocr_chunk_cb=_ocr_chunk_cb)

    hits = []
    for i, ts in enumerate(timestamps):
        rem     = raw.get(ts)
        elapsed = round(_t.time() - t_start, 1)
        clk_str = f"✓ {int(rem//60)}:{int(rem%60):02d}" if rem is not None else "—"
        msg     = f"Probe {i+1}/{n_probes}: @{ts/60:.0f}min → {clk_str}"
        print(f"[Sync] Phase 1: {msg}")
        hits.append((ts, rem))
        if progress_cb:
            frac = 0.65 + 0.35 * ((i + 1) / n_probes)
            progress_cb("phase1", frac, msg,
                        extra={'frames_done': n_probes, 'frames_total': n_probes,
                               'elapsed_s': elapsed})

    windows = _build_live_windows(hits, duration)
    n_hits  = sum(1 for _, r in hits if r is not None)
    print(f"[Sync] Phase 1: {n_hits}/{n_probes} hits, "
          f"{len(windows)} live window(s): "
          f"{[f'{s/60:.0f}–{e/60:.0f}min' for s, e in windows]}")

    cache_file.write_text(json.dumps({
        'video_id': video_id,
        'hits':     [{'ts': ts, 'rem': rem} for ts, rem in hits],
        'windows':  [list(w) for w in windows],
        'found_at': datetime.now().isoformat(),
    }, indent=2), encoding='utf-8')
    return windows, hits


def _build_live_windows(hits: list, duration: float,
                        max_internal_misses: int = 2) -> list:
    """
    Convert (ts, rem|None) list into live video windows.
    Allows up to max_internal_misses consecutive misses inside a window.
    Ends a window when DEAD_ZONE_MISSES+1 consecutive misses are seen.
    """
    if not hits:
        return [(0.0, duration)]

    probe_step   = (hits[-1][0] - hits[0][0]) / max(len(hits) - 1, 1) if len(hits) > 1 else 60.0
    windows      = []
    window_start = None
    last_hit_ts  = None
    miss_streak  = 0

    for ts, rem in hits:
        if rem is not None:
            if window_start is None:
                window_start = max(0.0, ts - probe_step * 0.6)
            last_hit_ts = ts
            miss_streak = 0
        else:
            miss_streak += 1
            if miss_streak > max_internal_misses and window_start is not None:
                windows.append((window_start, last_hit_ts))
                window_start = None
                last_hit_ts  = None
                miss_streak  = 0

    if window_start is not None and last_hit_ts is not None:
        windows.append((window_start, min(duration, last_hit_ts + probe_step * 0.6)))

    return windows if windows else [(duration * 0.15, duration * 0.85)]


# ══════════════════════════════════════════════════════════════════════════════
# Phase 2 — PBP anchor pinning
# ══════════════════════════════════════════════════════════════════════════════

def _load_pbp_events(game_id: str) -> list:
    try:
        f = CACHE_DIR / f"pzkosz_{game_id}.json"
        if f.exists():
            return json.loads(f.read_text(encoding='utf-8')).get('play_by_play', [])
    except Exception:
        pass
    return []


def _pick_anchor_events(pbp_events: list, n_per_quarter: int = 2) -> dict:
    """For each quarter pick n mid-quarter events (clock 2:00–8:00 remaining)."""
    anchors = {}
    for q in range(1, 5):
        q_evs = [e for e in pbp_events
                 if e.get('quarter') == q
                 and e.get('game_elapsed_s') is not None]
        if not q_evs:
            continue
        mid = [e for e in q_evs
               if 120 <= q * 600 - e['game_elapsed_s'] <= 480]
        pool = mid if mid else q_evs
        step = max(1, len(pool) // n_per_quarter)
        anchors[q] = [pool[min(i * step, len(pool) - 1)] for i in range(n_per_quarter)]
    return anchors


def _narrow_window_from_probes(probe_hits: list, target_rem: int,
                                lo: float, hi: float) -> tuple:
    """
    Use phase 1 probe data to tighten [lo, hi] before binary-searching.

    Phase 1 has clock readings at ~15 evenly-spaced timestamps.  Within one
    quarter clocks decrease monotonically, so two consecutive readings that
    bracket target_rem give us a tight window.

    Returns (new_lo, new_hi) — same as input if no improvement found.
    """
    if not probe_hits:
        return lo, hi

    in_range = sorted(
        [(ts, rem) for ts, rem in probe_hits if rem is not None and lo <= ts <= hi]
    )
    if len(in_range) < 2:
        return lo, hi

    PAD = 90   # extra padding either side of bracket (seconds)
    for i in range(len(in_range) - 1):
        ts_a, rem_a = in_range[i]
        ts_b, rem_b = in_range[i + 1]
        if rem_a > 610 or rem_b > 610:
            continue   # skip implausible readings
        if rem_a >= target_rem >= rem_b:
            new_lo = max(lo, ts_a - PAD)
            new_hi = min(hi, ts_b + PAD)
            if new_hi - new_lo > 30:
                return new_lo, new_hi
    return lo, hi


def pin_pbp_anchors(game_id: str, video_id: str, stream_url: str,
                    live_windows: list, home_team: str,
                    probe_hits: list = None,
                    force: bool = False,
                    workers: int = SCAN_WORKERS,
                    chunk_duration_s: float = 60.0,
                    download_workers: int = 4,
                    chunk_quality: str = None,
                    progress_cb: Callable = None) -> dict:
    """
    Phase 2: Find video timestamps for known PBP clock values.

    The bottleneck is NOT OCR (18ms on GPU) — it is ffmpeg seek latency:
    each random seek into a 720p YouTube stream requires ~1-2 MB of data
    download before one frame is decodable (~1-2s per seek).

    This implementation eliminates most of that cost:

      1. Use a low-bitrate scan stream (360p, ~150 kbps)
         → same seek: ~50-150 KB instead of ~1-2 MB  (~10× faster seeks)

      2. Use phase 1 probe data to pre-narrow each quarter's search window
         from 100min → ~5min before touching the video

      3. Coarse PARALLEL scan across the window (COARSE_N frames at once)
         → converts N sequential seeks (N × seek_time) into ONE batch
            where total time ≈ max(seek_time), not sum(seek_time)

      4. Binary search only within the 2-3 minute bracket found by step 3
         Small window → short seeks → fast

      5. ±5s parallel refinement scan on convergence

    Expected timing (GPU + 360p stream + good connection):
      Per anchor: ~1 parallel batch (~3s) + ~3 binary steps (~1s each) = ~6s
      4 anchors: ~25s  (vs 115s before)
    """
    import time as _t
    t_start = _t.time()

    COARSE_N    = 10   # parallel frames in the coarse scan
    FINE_DEPTH  = 5    # binary search steps within the bracket
    REFINE_DXS  = [-5, -2, 0, 2, 5]   # seconds for final refinement

    cache_file = CACHE_DIR / f"sync_{video_id}_anchors.json"
    if cache_file.exists() and not force:
        d = json.loads(cache_file.read_text(encoding='utf-8'))
        out = {int(k): v for k, v in d['anchors'].items()}
        print(f"[Sync] Phase 2 cached: {len(out)} anchor(s)")
        return out

    pbp = _load_pbp_events(game_id)
    if not pbp:
        print("[Sync] Phase 2: no PBP data — will use blind quarter detection")
        if progress_cb:
            progress_cb("phase2", 1.0, "No PBP data available — using blind search")
        return {}

    anchor_events = _pick_anchor_events(pbp)
    if not anchor_events:
        if progress_cb:
            progress_cb("phase2", 1.0, "No suitable PBP events found")
        return {}

    # ── Create one shared VideoChunkBuffer for ALL of phase 2 ────────────────
    buf = VideoChunkBuffer(
        video_id,
        quality          = chunk_quality or OCR_CHUNK_QUALITY,
        chunk_duration_s = chunk_duration_s,
        download_workers = download_workers,
        max_cached_chunks= 20,
    )
    print(f"[Sync] Phase 2: VideoChunkBuffer "
          f"chunk={chunk_duration_s:.0f}s workers={download_workers} quality=1080p")

    total_ev   = sum(len(v) for v in anchor_events.values())
    step_idx   = 0
    found: dict[int, float] = {}
    last_clocks: list[str]  = []

    live_lo = live_windows[0][0]  if live_windows else 0.0
    live_hi = live_windows[-1][1] if live_windows else 9999.0
    q_lo    = live_lo

    def _emit(pct: float, msg: str):
        if progress_cb:
            progress_cb("phase2", pct, msg, extra={
                'elapsed_s':   round(_t.time() - t_start, 1),
                'last_clocks': list(last_clocks[-8:]),
            })

    print(f"[Sync] Phase 2: {total_ev} anchors in {len(anchor_events)} quarter(s)")

    try:
      for q in sorted(anchor_events.keys()):
        # ── Advance q_lo by estimated gap even if previous anchor not found ──
        # QUARTER_WITH_STOPS = 750s ≈ 12.5 min is a safe lower bound per quarter.
        # This prevents Q4 from searching the Q1 bracket when earlier anchors fail.
        min_q_lo = live_lo + (q - 1) * QUARTER_WITH_STOPS
        if min_q_lo > q_lo:
            q_lo = min_q_lo
            print(f"[Sync] Phase 2: Q{q} — q_lo bumped to estimated {q_lo/60:.0f}min "
                  f"(no anchor from prior quarter)")

        for ev in anchor_events[q]:
            step_idx += 1
            target  = round(q * 600 - ev['game_elapsed_s'], 1)
            clk_str = _fmt_game_clock(ev.get('game_clock', '?'))

            if target < 30 or target > 570:
                continue

            # ── Step 1: narrow window with phase 1 data ───────────────────
            raw_lo = q_lo
            raw_hi = min(live_hi, q_lo + 75 * 60)
            lo, hi = _narrow_window_from_probes(
                probe_hits or [], int(target), raw_lo, raw_hi)
            window_min = (hi - lo) / 60

            msg = (f"Q{q}: seeking {clk_str} in "
                   f"{lo/60:.0f}–{hi/60:.0f}min "
                   f"[{window_min:.0f}min range, segment DL]")
            print(f"[Sync] Phase 2: {msg}")
            _emit(step_idx / total_ev * 0.8, msg)

            # ── Step 2: prefetch coarse timestamps into buffer ─────────────
            # Chunks download in the background; extract_frame blocks only
            # until the specific chunk it needs is ready.
            step_s     = (hi - lo) / (COARSE_N + 1)
            coarse_tss = [lo + step_s * (i + 1) for i in range(COARSE_N)]

            # Also prefetch chunks for the binary search region in advance
            mid_est = (lo + hi) / 2.0
            prefetch_tss = coarse_tss + [mid_est + dx * 60
                                         for dx in (-2, -1, 0, 1, 2)]
            buf.prefetch(prefetch_tss)

            scan_msg = (f"Q{q}: downloading {COARSE_N} clips in parallel "
                        f"({lo/60:.0f}–{hi/60:.0f}min, "
                        f"chunk={buf.chunk_duration_s:.0f}s)…")
            print(f"[Sync] Phase 2: {scan_msg}")

            frames_done = [0]
            def _scan_cb(ts_val, done, total, got_frame, _q=q, _clk=clk_str):
                frames_done[0] = done
                icon = '✓' if got_frame else '—'
                cached = buf.is_cached(ts_val)
                src    = 'cache' if cached else 'dl'
                _emit(step_idx / total_ev * 0.8,
                      f"Q{_q}: frame {done}/{total} {icon} "
                      f"@ {ts_val/60:.1f}min [{src}] [seeking {_clk}]")

            coarse_raw = _ocr_multi_segment(
                video_id, coarse_tss, home_team, workers,
                per_frame_cb=_scan_cb, buf=buf)

            coarse_hits = sorted(
                [(ts, rem) for ts, rem in coarse_raw.items() if rem is not None]
            )

            for ts_c, rem_c in coarse_hits:
                clk_c   = f"{int(rem_c//60)}:{int(rem_c%60):02d}"
                diff_c  = rem_c - target
                arrow_c = "→" if diff_c > 0 else ("✓" if abs(diff_c) < 15 else "←")
                last_clocks.append(
                    f"Q{q}@{ts_c/60:.1f}m = {clk_c} ({diff_c:+.0f}s {arrow_c})")

            if coarse_hits:
                summary = "  ".join(
                    f"{ts/60:.0f}m={int(r//60)}:{int(r%60):02d}"
                    for ts, r in coarse_hits)
                coarse_msg = f"Q{q} coarse done: {summary}"
                print(f"[Sync] Phase 2: {coarse_msg}")
                _emit(step_idx / total_ev * 0.88, coarse_msg)
            else:
                no_clk = f"Q{q}: no clocks found in coarse scan — skipping"
                print(f"[Sync] Phase 2: {no_clk}")
                _emit(step_idx / total_ev * 0.88, no_clk)
                continue

            # ── Step 3: find bracket ───────────────────────────────────────
            bracket_lo, bracket_hi = lo, hi
            for i in range(len(coarse_hits) - 1):
                ts_a, rem_a = coarse_hits[i]
                ts_b, rem_b = coarse_hits[i + 1]
                if rem_a >= target >= rem_b:
                    bracket_lo, bracket_hi = ts_a, ts_b
                    break
            else:
                closest_ts, closest_rem = min(
                    coarse_hits, key=lambda x: abs(x[1] - target))
                pad = min(120.0, (hi - lo) / 4)
                bracket_lo = max(lo, closest_ts - pad)
                bracket_hi = min(hi, closest_ts + pad)

            brk_msg = (f"Q{q}: bracket {bracket_lo/60:.1f}–{bracket_hi/60:.1f}min "
                       f"({(bracket_hi-bracket_lo)/60:.1f}min) — fine search…")
            print(f"[Sync] Phase 2: {brk_msg}")
            _emit(step_idx / total_ev * 0.9, brk_msg)

            # ── Step 4: binary search — reuses cached chunks (fast) ────────
            blo, bhi  = bracket_lo, bracket_hi
            best_diff = float('inf')
            best_ts   = None

            for depth in range(FINE_DEPTH):
                mid = (blo + bhi) / 2.0
                # Prefetch mid ± 1 chunk in the background while we OCR current
                buf.prefetch([mid - buf.chunk_duration_s, mid, mid + buf.chunk_duration_s])

                rem = _ocr_rem_segment(video_id, mid, home_team, buf=buf)

                if rem is None:
                    rem = _ocr_rem_segment(video_id, mid + 15, home_team, buf=buf)
                    if rem is not None:
                        mid += 15
                    else:
                        blo = mid
                        _emit(step_idx / total_ev * 0.92,
                              f"Q{q} d{depth+1}: {mid/60:.1f}min → no clock")
                        continue

                diff   = rem - target
                clk_rd = f"{int(rem//60)}:{int(rem%60):02d}"
                arrow  = "→" if diff > 0 else "←"
                cached = buf.is_cached(mid)
                fine_msg = (f"Q{q} d{depth+1}: {mid/60:.1f}min → "
                            f"{clk_rd} (want {clk_str}, {diff:+.0f}s {arrow})"
                            f" [{'cache' if cached else 'dl'}]")
                print(f"[Sync] Phase 2: {fine_msg}")
                last_clocks.append(
                    f"  Q{q}@{mid/60:.1f}m={clk_rd} ({diff:+.0f}s)")
                _emit(step_idx / total_ev * 0.92, fine_msg)

                if abs(diff) < abs(best_diff):
                    best_diff, best_ts = diff, mid

                if abs(diff) < 10:
                    break
                if diff > 0:
                    blo = mid
                else:
                    bhi = mid
                if bhi - blo < 5:
                    break

            if best_ts is None:
                best_ts, best_rem = min(coarse_hits, key=lambda x: abs(x[1] - target))
                best_diff = best_rem - target

            # ── Step 5: ±5s refinement (all from cache) ────────────────────
            refine_tss = [best_ts + dx for dx in REFINE_DXS]
            refine_raw = _ocr_multi_segment(video_id, refine_tss, home_team,
                                            workers, buf=buf)
            result_ts  = round(best_ts + best_diff, 1)
            best_ref   = abs(best_diff)

            for rts, rrem in sorted(refine_raw.items()):
                if rrem is None:
                    continue
                rdiff = rrem - target
                rclk  = f"{int(rrem//60)}:{int(rrem%60):02d}"
                last_clocks.append(
                    f"  refine@{rts/60:.1f}m={rclk} ({rdiff:+.0f}s)")
                if abs(rdiff) < best_ref:
                    best_ref, result_ts = abs(rdiff), round(rts + rdiff, 1)

            elapsed = _t.time() - t_start
            ok_msg = (f"Q{q} ✓ locked @ {result_ts/60:.1f}min "
                      f"(want {clk_str}, ±{best_ref:.0f}s, {elapsed:.0f}s total)")
            print(f"[Sync] Phase 2: {ok_msg}")
            last_clocks.append(f"✓ Q{q} locked @ {result_ts/60:.1f}min")
            _emit(step_idx / total_ev * 0.95, ok_msg)

            found[q] = result_ts
            q_lo     = result_ts + 60
            break

    finally:
        buf.close()

    elapsed  = _t.time() - t_start
    summary  = ", ".join(f"Q{q}@{ts/60:.1f}m" for q, ts in sorted(found.items()))
    done_msg = (f"Phase 2 done — {len(found)} anchor(s): "
                f"{summary or 'none'} ({elapsed:.0f}s)")
    print(f"[Sync] Phase 2: {done_msg}")
    _emit(1.0, done_msg)

    if found:
        cache_file.write_text(json.dumps({
            'video_id': video_id,
            'anchors':  {str(q): ts for q, ts in found.items()},
            'found_at': datetime.now().isoformat(),
        }, indent=2), encoding='utf-8')

    return found

    def _emit(pct: float, msg: str, elapsed: float):
        if progress_cb:
            progress_cb("phase2", pct, msg, extra={
                'elapsed_s':   round(elapsed, 1),
                'last_clocks': list(last_clocks[-6:]),   # last 6 readings
            })

    print(f"[Sync] Phase 2: pinning {total_ev} PBP anchors "
          f"across {len(anchor_events)} quarter(s)…")

    for q in sorted(anchor_events.keys()):
        # Per-quarter search range — stay within the relevant live window
        q_windows = [w for w in live_windows if w[1] > w[0]]
        if found.get(q - 1):
            # Start from previous quarter's anchor + minimum gap
            q_lo = found[q - 1] + 60
        elif q_windows:
            q_lo = q_windows[0][0]
        else:
            q_lo = 0.0
        q_hi = q_windows[-1][1] if q_windows else 9999.0

        for ev in anchor_events[q]:
            step_idx += 1
            target  = round(q * 600 - ev['game_elapsed_s'], 1)
            clk_str = _fmt_game_clock(ev.get('game_clock', '?'))

            if target < 30 or target > 570:
                continue  # skip near-boundary events

            elapsed = _t.time() - t_start
            msg = (f"Q{q}: looking for {clk_str} (target {int(target//60)}:{int(target%60):02d} "
                   f"remaining) in {q_lo/60:.0f}–{q_hi/60:.0f}min window…")
            print(f"[Sync] Phase 2: {msg}")
            _emit(step_idx / total_ev * 0.9, msg, elapsed)

            lo, hi      = q_lo, q_hi
            result_ts   = None
            best_diff   = float('inf')
            best_ts     = None

            for depth in range(ANCHOR_SEARCH_DEPTH):
                mid = (lo + hi) / 2.0

                # ── Single-frame OCR — 3× faster than _consensus_ocr(n=3) ──
                rem = _ocr_rem(stream_url, mid, home_team, workers=workers)

                elapsed = _t.time() - t_start

                if rem is None:
                    # Dead zone — step forward a bit and try again
                    fallback_ts = mid + 30
                    rem = _ocr_rem(stream_url, fallback_ts, home_team, workers=workers)
                    if rem is not None:
                        mid = fallback_ts
                    else:
                        lo = mid
                        dead_msg = (f"Q{q} d{depth+1}: {mid/60:.1f}min → no clock "
                                    f"(dead zone, skipping)")
                        print(f"[Sync] Phase 2: {dead_msg}")
                        _emit(step_idx / total_ev * 0.9, dead_msg, elapsed)
                        continue

                diff   = rem - target
                clk_rd = f"{int(rem//60)}:{int(rem%60):02d}"
                arrow  = "→" if diff > 0 else "←"
                found_msg = (f"Q{q} d{depth+1}: {mid/60:.1f}min → "
                             f"clock {clk_rd} (want {clk_str}, diff {diff:+.0f}s {arrow})")
                print(f"[Sync] Phase 2: {found_msg}")
                last_clocks.append(f"Q{q}@{mid/60:.1f}min = {clk_rd} (want {clk_str})")
                _emit(step_idx / total_ev * 0.9, found_msg, elapsed)

                if abs(diff) < abs(best_diff):
                    best_diff = diff
                    best_ts   = mid

                if abs(diff) < 10:
                    # ── ±10s refinement scan — 5 frames in parallel ──────────
                    refine_tss = [mid + dx for dx in (-10, -5, 0, 5, 10)]
                    refine_raw = _ocr_multi(stream_url, refine_tss, home_team, workers)
                    best_ref_diff = abs(diff)
                    for rts, rrem in refine_raw.items():
                        if rrem is None:
                            continue
                        rdiff = rrem - target
                        ref_clk = f"{int(rrem//60)}:{int(rrem%60):02d}"
                        last_clocks.append(
                            f"  refine@{rts/60:.1f}min={ref_clk} (diff {rdiff:+.0f}s)")
                        if abs(rdiff) < best_ref_diff:
                            best_ref_diff = abs(rdiff)
                            result_ts = round(rts + rdiff, 1)

                    if result_ts is None:
                        result_ts = round(mid + diff, 1)
                    elapsed = _t.time() - t_start
                    ok_msg = (f"Q{q} ✓ locked @ {result_ts/60:.1f}min "
                              f"(clock {clk_str}, ±{best_ref_diff:.0f}s, {elapsed:.0f}s elapsed)")
                    print(f"[Sync] Phase 2: {ok_msg}")
                    last_clocks.append(f"✓ Q{q} locked @ {result_ts/60:.1f}min")
                    _emit(step_idx / total_ev * 0.9, ok_msg, elapsed)
                    break

                # Binary search direction: clock decreases as video time increases
                if diff > 0:
                    lo = mid   # clock too high → go forward
                else:
                    hi = mid   # clock too low  → go backward

                if hi - lo < 5:
                    result_ts = round(best_ts + best_diff, 1) if best_ts else round(mid + diff, 1)
                    break

            if result_ts is not None:
                found[q] = result_ts
                print(f"[Sync] Phase 2: Q{q} anchor @ {result_ts/60:.1f}min ✓")
                # Narrow the search window for next quarter
                q_lo = result_ts + 60
                break   # one good anchor per quarter is enough

    elapsed = _t.time() - t_start
    summary = ', '.join(f"Q{q}@{ts/60:.1f}m" for q, ts in sorted(found.items()))
    done_msg = f"Phase 2 done — {len(found)} anchor(s): {summary or 'none'} ({elapsed:.0f}s)"
    print(f"[Sync] Phase 2: {done_msg}")
    _emit(1.0, done_msg, elapsed)

    if found:
        cache_file.write_text(json.dumps({
            'video_id': video_id,
            'anchors':  {str(q): ts for q, ts in found.items()},
            'found_at': datetime.now().isoformat(),
        }, indent=2), encoding='utf-8')

    return found


# ══════════════════════════════════════════════════════════════════════════════
# Phase 3 — Quarter boundary detection
# ══════════════════════════════════════════════════════════════════════════════

def find_quarter_starts(video_id: str, stream_url: str, duration: float,
                        live_windows: list, anchors: dict,
                        home_team: str,
                        force: bool = False,
                        workers: int = SCAN_WORKERS,
                        chunk_quality: str = None,
                        progress_cb: Callable = None) -> list:
    """
    Phase 3: Find exact quarter start timestamps.
    If PBP anchors available: binary-search backward from anchor for clock >= 560s.
    Otherwise: estimate from live windows and search.
    Returns [q1_vts, q2_vts, ...] (up to 4).

    Uses a single VideoChunkBuffer shared across all 4 quarter searches so that
    chunks are reused instead of re-downloaded for overlapping binary search steps.
    Expected: ~5-10 s total vs ~89 s with cold stream seeks.
    """
    cache_file = CACHE_DIR / f"sync_{video_id}_qstarts.json"
    if cache_file.exists() and not force:
        d  = json.loads(cache_file.read_text(encoding='utf-8'))
        qs = d.get('q_starts', [])
        print(f"[Sync] Phase 3 cached: "
              f"{[f'Q{i+1}@{t/60:.1f}m' for i, t in enumerate(qs)]}")
        return qs

    live_lo  = live_windows[0][0]  if live_windows else 0
    live_hi  = live_windows[-1][1] if live_windows else duration
    q_starts = []

    # One shared VideoChunkBuffer for all quarter boundary searches:
    # binary search probes are close together → many cache hits
    with VideoChunkBuffer(
            video_id,
            quality          = chunk_quality or OCR_CHUNK_QUALITY,
            chunk_duration_s = 60,
            download_workers = min(workers, 4),
            max_cached_chunks= 20,
    ) as buf:
        for q in range(1, 5):
            pct = (q - 1) / 4
            if progress_cb:
                progress_cb("phase3", pct, f"Finding Q{q} start…")

            if q in anchors:
                # Search backward from anchor: quarter start is earlier in video
                lo = max(live_lo, anchors[q] - 25 * 60)
                hi = anchors[q]
            elif q_starts:
                est = q_starts[-1] + QUARTER_WITH_STOPS
                lo  = max(live_lo, est - 12 * 60)
                hi  = min(live_hi, est + 12 * 60)
            else:
                lo = live_lo
                hi = min(live_hi, live_lo + 45 * 60)

            # Pre-warm the search region before the binary search loop
            mid_est = (lo + hi) / 2.0
            buf.prefetch([lo, mid_est, hi])

            found = _binary_search_qstart(
                video_id, stream_url, lo, hi, home_team, workers,
                quarter=q, progress_cb=progress_cb, buf=buf)

            if found is not None:
                if q_starts and found - q_starts[-1] < 300:
                    print(f"[Sync] Phase 3: Q{q} at {found/60:.1f}min too close "
                          f"to Q{q-1} — skipping")
                    continue
                q_starts.append(found)
                msg = f"Q{q} starts at {found/60:.1f}min ✓"
                print(f"[Sync] Phase 3: {msg}")
                if progress_cb:
                    progress_cb("phase3", (q - 0.3) / 4, msg)
            else:
                print(f"[Sync] Phase 3: Q{q} start not found in "
                      f"{lo/60:.0f}–{hi/60:.0f}min")

    # Keep last 4 — trim pre-game false positives
    if len(q_starts) > 4:
        q_starts = q_starts[-4:]
        print("[Sync] Phase 3: trimmed to last 4 quarters")

    print(f"[Sync] Phase 3 done: {len(q_starts)} quarter(s): "
          f"{[f'{t/60:.1f}min' for t in q_starts]}")

    cache_file.write_text(json.dumps({
        'video_id': video_id,
        'q_starts': [round(t, 1) for t in q_starts],
        'found_at': datetime.now().isoformat(),
    }, indent=2), encoding='utf-8')
    return [round(t, 1) for t in q_starts]


def _binary_search_qstart(video_id: str, stream_url: str,
                           lo: float, hi: float,
                           home_team: str, workers: int,
                           quarter: int = 0,
                           progress_cb: Callable = None,
                           buf: Optional['VideoChunkBuffer'] = None,
                           ) -> Optional[float]:
    """
    Find the EARLIEST timestamp in [lo, hi] where clock >= QUARTER_NEAR_START.

    Uses VideoChunkBuffer for fast local seeks.  Falls back to direct stream
    seek when the buffer fails (e.g. download errors) so the search always
    makes progress even with network hiccups.

    Also tries ±30 s neighbours when the midpoint returns no-clock, so a
    single bad frame doesn't waste a binary search step.
    """
    close_buf = buf is None
    if buf is None:
        buf = VideoChunkBuffer(
            video_id,
            quality          = OCR_CHUNK_QUALITY,
            chunk_duration_s = 60,
            download_workers = min(workers, 4),
        )

    # Count consecutive chunk-OCR misses to detect VCB failure
    vcb_miss_streak = [0]
    USE_STREAM_FALLBACK_AFTER = 3   # switch after this many consecutive None from VCB

    def _probe(ts: float) -> Optional[int]:
        """Probe ts via VCB; fall back to stream seek on repeated failures."""
        # VCB path
        if vcb_miss_streak[0] < USE_STREAM_FALLBACK_AFTER:
            rem = _ocr_rem_segment(video_id, ts, home_team, buf=buf)
            if rem is not None:
                vcb_miss_streak[0] = 0
                return rem
            vcb_miss_streak[0] += 1
            if vcb_miss_streak[0] < USE_STREAM_FALLBACK_AFTER:
                return None

        # Stream-seek fallback — VCB has failed too many times
        print(f"[Sync] Phase 3: VCB miss streak={vcb_miss_streak[0]} — "
              f"falling back to stream seek @ {ts/60:.1f}min")
        rem = _ocr_rem(stream_url, ts, home_team, workers=2)
        if rem is not None:
            vcb_miss_streak[0] = max(0, vcb_miss_streak[0] - 1)
        return rem

    found = None
    try:
        for step in range(BOUNDARY_DEPTH):
            mid = (lo + hi) / 2.0

            # Prefetch surrounding chunks while OCR runs
            buf.prefetch([max(0, mid - 60), mid, mid + 60])
            rem = _probe(mid)

            # Dead-zone recovery: try ±30 s neighbours before giving up
            if rem is None:
                for nudge in (30, -30, 60, -60):
                    neighbour = max(0, mid + nudge)
                    if lo <= neighbour <= hi:
                        rem = _probe(neighbour)
                        if rem is not None:
                            mid = neighbour
                            break

            clk_str = f"{int(rem//60)}:{int(rem%60):02d}" if rem else "no clock"
            msg = (f"Q{quarter} boundary step {step+1}/{BOUNDARY_DEPTH}: "
                   f"{mid/60:.1f}min → {clk_str}")
            print(f"[Sync] Phase 3: {msg}")
            if progress_cb:
                progress_cb("phase3", step / BOUNDARY_DEPTH, msg)

            if rem is not None and rem >= QUARTER_NEAR_START:
                found = mid
                hi = mid   # search earlier — want EARLIEST high-clock point
            elif rem is not None:
                lo = mid   # clock found but too low → search later
            else:
                lo = mid   # no clock → assume dead zone, search later

            if hi - lo < 8:
                break
    finally:
        if close_buf:
            buf.close()

    return round(found, 1) if found is not None else None


# ══════════════════════════════════════════════════════════════════════════════
# Phase 4 — Running / stopped detection (dual-frame)
# ══════════════════════════════════════════════════════════════════════════════

def _classify(rem_a: Optional[int], rem_b: Optional[int],
              delta_s: float) -> str:
    """
    Classify clock state from two readings delta_s seconds apart.
    rem_a = clock at T,  rem_b = clock at T + delta_s.
    """
    if rem_a is None and rem_b is None:
        return _UNC
    if rem_a is None or rem_b is None:
        return _UNC

    diff = rem_a - rem_b   # positive if clock ran forward

    if diff < -10:
        return _UNC    # backward jump → OCR error / quarter change

    if (delta_s - RUNNING_TOL) <= diff <= (delta_s + RUNNING_TOL):
        return _RUN   # diff ≈ elapsed → clock was running

    if abs(diff) <= RUNNING_TOL:
        return _STOP  # diff ≈ 0 → clock stopped

    if 0 < diff < delta_s - RUNNING_TOL:
        return _STOP  # partial delta → clock stopped part of the time

    return _UNC


def scan_clock_states(video_id: str, stream_url: str,
                      quarter: int,
                      q_vts_start: float, q_vts_end: float,
                      home_team: str,
                      scan_step: float = SCAN_STEP_S,
                      delta_s: float = DELTA_FRAME_S,
                      workers: int = SCAN_WORKERS,
                      chunk_quality: str = None,
                      progress_cb=None) -> list:
    """
    Phase 4: Dual-frame scan per quarter.

    For each probe point T:
    1. Extract frames at T and T+delta_s
    2. Classify clock state (running / stopped / uncertain)
    3. If uncertain: retry with T+2 and T+(delta_s+2) as backup frames

    Returns list of {ts, state, rem_a, rem_b, clock_str}.
    """
    import time as _t

    ts_list = list(np.arange(q_vts_start, q_vts_end, scan_step))
    if not ts_list:
        return []

    n_probes = len(ts_list)
    print(f"[SegSync] Q{quarter}: {n_probes} dual-frame probes "
          f"@ {q_vts_start/60:.1f}–{q_vts_end/60:.1f}min  "
          f"step={scan_step}s  δ={delta_s}s  workers={workers}")

    t0 = _t.time()

    # ── Create one VideoChunkBuffer for the entire quarter ────────────────────
    # Sequential 60 s chunks cover the scan range with minimal re-downloads.
    # Prefetch kicks off all downloads in parallel; extraction + OCR follow
    # immediately as each chunk arrives.
    with VideoChunkBuffer(
            video_id,
            quality          = chunk_quality or OCR_CHUNK_QUALITY,
            chunk_duration_s = 60,
            download_workers = workers,
            max_cached_chunks= max(16, int((q_vts_end - q_vts_start) / 60) + 4),
    ) as buf:

        # ── Primary batch: T and T+delta_s for every probe ───────────────────
        primary_ts: list[float] = []
        for ts in ts_list:
            primary_ts.append(ts)
            primary_ts.append(ts + delta_s)

        # Kick off all chunk downloads in parallel before any OCR
        buf.prefetch(primary_ts)

        done_n = [0]
        def _frame_cb(ts_val, done, total, got_frame):
            done_n[0] = done
            if progress_cb:
                progress_cb(done / (total + 1), ts_val, None)

        raw: dict[float, Optional[int]] = _ocr_multi_segment(
            video_id, primary_ts, home_team, workers,
            per_frame_cb=_frame_cb, buf=buf)

        # Fire one final progress update after OCR with the last known clock
        if progress_cb:
            last_clk = next(
                (f"{int(r)//60}:{int(r)%60:02d}"
                 for t in sorted(raw, reverse=True)
                 if (r := raw.get(t)) is not None),
                None)
            progress_cb(1.0, primary_ts[-1] if primary_ts else q_vts_start, last_clk)

        # ── Classify all probes ───────────────────────────────────────────────
        states: list[dict] = []
        uncertain_probe_ts: list[float] = []

        for ts in ts_list:
            rem_a = raw.get(ts)
            rem_b = raw.get(ts + delta_s)
            state = _classify(rem_a, rem_b, delta_s)
            if state == _UNC:
                uncertain_probe_ts.append(ts)
            states.append({
                'ts':        round(ts, 1),
                'state':     state,
                'rem_a':     rem_a,
                'rem_b':     rem_b,
                'clock_str': f"{int(rem_a//60)}:{int(rem_a%60):02d}" if rem_a else None,
            })

        # ── Retry uncertain probes with +2 s backup frames ───────────────────
        if uncertain_probe_ts:
            backup_ts: list[float] = []
            for ts in uncertain_probe_ts:
                backup_ts.append(round(ts + 2, 1))
                backup_ts.append(round(ts + delta_s + 2, 1))

            buf.prefetch(backup_ts)
            backup_raw: dict[float, Optional[int]] = _ocr_multi_segment(
                video_id, backup_ts, home_team, workers, buf=buf)

            for s in states:
                if s['state'] != _UNC:
                    continue
                ts  = s['ts']   # already round(x, 1)
                ra2 = backup_raw.get(round(ts + 2, 1))
                rb2 = backup_raw.get(round(ts + delta_s + 2, 1))
                # Try all combos: orig+backup, backup+orig, backup+backup
                for ra, rb in [(s['rem_a'], rb2), (ra2, s['rem_b']), (ra2, rb2)]:
                    new_state = _classify(ra, rb, delta_s)
                    if new_state != _UNC:
                        s['state']     = new_state
                        s['rem_a']     = ra
                        s['rem_b']     = rb
                        s['clock_str'] = f"{int(ra//60)}:{int(ra%60):02d}" if ra else None
                        break

    elapsed = _t.time() - t0
    counts  = {x: sum(1 for s in states if s['state'] == x)
               for x in (_RUN, _STOP, _UNC)}
    print(f"[SegSync] Q{quarter}: {counts[_RUN]} running, "
          f"{counts[_STOP]} stopped, {counts[_UNC]} uncertain "
          f"in {elapsed:.1f}s ({len(states)*2} frames fetched)")
    return states


# ══════════════════════════════════════════════════════════════════════════════
# Phase 5 — Gap fill and segment assembly
# ══════════════════════════════════════════════════════════════════════════════

def _fill_gaps(states: list, dead_thresh: int = UNCERTAIN_DEAD_THRESH) -> list:
    """
    Fill UNCERTAIN states using context:
    - 3+ consecutive uncertain → DEAD (break/ads/halftime)
    - 1–2 uncertain between same state → adopt that state
    - 1–2 uncertain at boundary → adopt nearest non-uncertain state
    """
    n      = len(states)
    result = [dict(s) for s in states]

    # Pass 1: mark dead zones
    i = 0
    while i < n:
        if result[i]['state'] == _UNC:
            j = i
            while j < n and result[j]['state'] == _UNC:
                j += 1
            if j - i >= dead_thresh:
                for k in range(i, j):
                    result[k]['state'] = _DEAD
            i = j
        else:
            i += 1

    # Pass 2: fill remaining single/double uncertain
    for _pass in range(4):
        changed = False
        for i in range(n):
            if result[i]['state'] not in (_UNC,):
                continue
            prev = next((result[j]['state'] for j in range(i - 1, -1, -1)
                         if result[j]['state'] not in (_UNC,)), None)
            nxt  = next((result[j]['state'] for j in range(i + 1, n)
                         if result[j]['state'] not in (_UNC,)), None)
            fill = (prev if prev == nxt else None) or prev or nxt
            if fill and fill != _DEAD:
                result[i]['state'] = fill
                changed = True
        if not changed:
            break

    return result


def _assemble_segments(states: list, quarter: int, scan_step: float) -> tuple:
    """
    Build play_segments and stop_events from filled state list.
    """
    filled = _fill_gaps(states)
    if not filled:
        return [], []

    play_segs = []
    stop_evts = []

    # Group consecutive same-state runs (ignoring DEAD)
    groups = []
    i = 0
    while i < len(filled):
        st = filled[i]['state']
        if st == _DEAD:
            i += 1
            continue
        j = i
        while j < len(filled) and filled[j]['state'] == st:
            j += 1
        groups.append({'state': st, 'start': i, 'end': j - 1})
        i = j

    for gi, g in enumerate(groups):
        first = filled[g['start']]
        last  = filled[g['end']]
        rem_start = first.get('rem_a') or first.get('rem_b')
        rem_end   = last.get('rem_b')  or last.get('rem_a')

        if g['state'] == _RUN:
            if rem_start is None or rem_end is None:
                continue
            if rem_start <= rem_end or rem_start - rem_end < 8:
                continue
            play_segs.append({
                'q':           quarter,
                'clock_start': round(rem_start, 1),
                'clock_end':   round(rem_end, 1),
                'vts_start':   round(first['ts'], 1),
                'vts_end':     round(last['ts'] + scan_step * 0.5, 1),
            })

        elif g['state'] == _STOP:
            next_run = next((gr for gr in groups[gi+1:]
                             if gr['state'] == _RUN), None)
            if next_run is None:
                continue
            resume_ts = filled[next_run['start']]['ts']
            clock_val = first.get('rem_a') or first.get('rem_b')
            if clock_val and CLOCK_MIN_ACTIVE < clock_val <= MAX_CLOCK_S:
                stop_evts.append({
                    'q':                 quarter,
                    'clock_at_stop':     round(clock_val, 1),
                    'vts_start':         round(first['ts'], 1),
                    'vts_resume_minus5': round(max(0.0, resume_ts - 5.0), 1),
                })

    return play_segs, stop_evts


# ══════════════════════════════════════════════════════════════════════════════
# Lookup helpers
# ══════════════════════════════════════════════════════════════════════════════
    """
    Phase 1: Probe strategic timestamps to find first game clock.
    Cached in sync_{video_id}_game_area.json.
    Returns video_ts_s or None.
    """
    cache_file = CACHE_DIR / f"sync_{video_id}_game_area.json"
    if cache_file.exists() and not force:
        d  = json.loads(cache_file.read_text(encoding='utf-8'))
        ts = d.get('first_clock_ts')
        print(f"[Sync] Phase 1 cached: clock at {ts/60:.1f}min")
        return ts

    print(f"[Sync] Phase 1: probing {len(_PROBE_FRACTIONS)} timestamps…")
    for i, frac in enumerate(_PROBE_FRACTIONS):
        ts = duration * frac
        if progress_cb:
            progress_cb("phase1", i / len(_PROBE_FRACTIONS),
                        f"Probe {i+1}/{len(_PROBE_FRACTIONS)}: @ {ts/60:.1f}min …")
        result = probe_timestamp(stream_url, ts, video_id, home_team=home_team)
        if result and result.get('remaining_s') is not None:
            rem = result['remaining_s']
            clk = result.get('clock_str', '?')
            # Skip exact 10:00 (600s) — likely pre-game countdown, not live play
            if rem >= 598 and frac < 0.25:
                msg = f"Probe {i+1}: {ts/60:.1f}min → {clk} (pre-game countdown, skipping)"
                print(f"[Sync] Phase 1: skipping {ts/60:.1f}min ({clk}) — looks like pre-game countdown")
                if progress_cb:
                    progress_cb("phase1", i / len(_PROBE_FRACTIONS), msg)
                continue
            msg = f"Probe {i+1}: {ts/60:.1f}min → ✓ {clk} (conf {result.get('conf',0):.0%})"
            print(f"[Sync] Phase 1: clock at {ts/60:.1f}min ({clk}  source={result.get('source', '')})")
            if progress_cb:
                progress_cb("phase1", (i+1) / len(_PROBE_FRACTIONS), msg)
            cache_file.write_text(json.dumps(
                {'first_clock_ts': round(ts, 1), 'sample': result}, indent=2),
                encoding='utf-8')
            return round(ts, 1)
        else:
            msg = f"Probe {i+1}: {ts/60:.1f}min → no clock"
            print(f"[Sync] Phase 1: no clock at {ts/60:.1f}min")
            if progress_cb:
                progress_cb("phase1", i / len(_PROBE_FRACTIONS), msg)

# ══════════════════════════════════════════════════════════════════════════════
# Lookup helpers
# ══════════════════════════════════════════════════════════════════════════════

def lookup_video_ts(segment_map: dict, quarter: int,
                    clock_remaining_s: float) -> Optional[float]:
    """
    Find video timestamp (seconds) for a given (quarter, clock_remaining_s).
    Uses linear interpolation inside the matching play segment.
    Returns None if the moment falls in dead time (stop / halftime / pre-game).

    Example:
        seg_map = load_segment_map("game_123")
        vts = lookup_video_ts(seg_map, quarter=3, clock_remaining_s=180)
        # → 5847.3  (seconds into YouTube video)
    """
    for seg in segment_map.get('play_segments', []):
        if seg['q'] != quarter:
            continue
        cs, ce = seg['clock_start'], seg['clock_end']
        if ce <= clock_remaining_s <= cs:
            rng  = cs - ce
            if rng < 0.1:
                return round(seg['vts_start'], 1)
            frac = (cs - clock_remaining_s) / rng
            vts  = seg['vts_start'] + frac * (seg['vts_end'] - seg['vts_start'])
            return round(vts, 1)
    return None


def load_segment_map(game_id: str) -> Optional[dict]:
    f = CACHE_DIR / f"sync_segments_{game_id}.json"
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else None


# ══════════════════════════════════════════════════════════════════════════════
# Main pipeline
# ══════════════════════════════════════════════════════════════════════════════

def run_segment_sync(game_id: str, video_id: str,
                     force: bool = False,
                     force_phase1: bool = False,
                     force_phase2: bool = False,
                     home_team: str = None,
                     progress_cb=None,
                     scan_step: float = SCAN_STEP_S,
                     delta_s: float = DELTA_FRAME_S,
                     workers: int = SCAN_WORKERS,
                     live_zone_probes: int = LIVE_ZONE_PROBES,
                     use_pbp_anchors: bool = True,
                     chunk_duration_s: float = 60.0,
                     download_workers: int = 4,
                     ocr_quality: str = None) -> Optional[dict]:
    """
    Full 5-phase sync pipeline.

    Phase 1 — Live zone detection      (~15 frames, fast)
    Phase 2 — PBP anchor pinning       (~30 frames, needs PBP cache)
    Phase 3 — Quarter boundary search  (~20 frames)
    Phase 4 — Dual-frame running scan  (~200–400 frames)
    Phase 5 — Gap fill + assembly      (pure logic, instant)

    chunk_duration_s : seconds of video per downloaded chunk (VideoChunkBuffer).
                       Larger = fewer network round trips but more RAM/disk.
                       30 = tight, 60 = default (good balance), 120 = dense scan.
    download_workers : parallel yt-dlp download processes for chunk buffer.
                       4 = default, 8 = faster on good bandwidth.
    ocr_quality      : yt-dlp format string for VideoChunkBuffer downloads.
                       None → use OCR_CHUNK_QUALITY (currently OCR_CHUNK_QUALITY_720).
                       Override examples:
                         from module_06_video_loader import OCR_CHUNK_QUALITY_480
                         run_segment_sync(..., ocr_quality=OCR_CHUNK_QUALITY_480)
    """
    import time as _t

    # Resolve quality — always video-only, caller can override per-run
    _chunk_quality = ocr_quality or OCR_CHUNK_QUALITY

    def _cb(phase, pct, msg, extra=None):
        if progress_cb:
            progress_cb(phase, pct, msg, extra=extra)

    seg_file = CACHE_DIR / f"sync_segments_{game_id}.json"
    if seg_file.exists() and not force:
        print(f"[SegSync] Cached segment map for {game_id}")
        return json.loads(seg_file.read_text(encoding='utf-8'))

    t_total = _t.time()

    # Auto-load home team
    if not home_team:
        try:
            gf = CACHE_DIR / f"pzkosz_{game_id}.json"
            if gf.exists():
                home_team = json.loads(gf.read_text(encoding='utf-8')).get('home_team')
        except Exception:
            pass

    zd_status = check_zones(home_team)
    if not zd_status['ok']:
        err = ZonesNotConfiguredError(home_team)
        _cb('error', 0, str(err))
        raise err

    print(f"[SegSync] home_team={home_team}  zones=✓  "
          f"step={scan_step}s  δ={delta_s}s  workers={workers}")

    tools = check_tools()
    if not tools.get('ffmpeg'):
        _cb('error', 0, 'ffmpeg not found'); return None
    if not tools.get('yt-dlp'):
        _cb('error', 0, 'yt-dlp not found'); return None

    _cb('init', 0.02, 'Getting stream URL…')
    stream_url = get_stream_url(video_id)
    if not stream_url:
        _cb('error', 0, 'Failed to get stream URL'); return None

    _cb('init', 0.04, 'Getting video duration…')
    duration = get_video_duration(stream_url)
    print(f"[SegSync] duration={duration/60:.0f}min")

    # ── Phase 1: Live zone detection ─────────────────────────────────────────
    _cb('phase1', 0.0,
        f'Phase 1: Scanning {live_zone_probes} frames across '
        f'{duration/60:.0f}min video to find live game windows…')
    live_windows, probe_hits = find_live_zones(
        video_id, stream_url, duration, home_team,
        n_probes=live_zone_probes,
        force=force or force_phase1,
        workers=workers,
        progress_cb=_cb)

    n_hits = sum(1 for _, r in probe_hits if r is not None)
    if n_hits == 0:
        _cb('error', 0.1,
            'Phase 1 failed — no clock found in any probe. '
            'Use Test Frame to verify zones are correctly configured.')
        return None

    _cb('phase1', 1.0,
        f'Phase 1 done — {n_hits}/{live_zone_probes} hits · '
        f'{len(live_windows)} live window(s): '
        f'{", ".join(f"{s/60:.0f}–{e/60:.0f}min" for s, e in live_windows)}')

    # ── Phase 2: PBP anchor pinning ──────────────────────────────────────────
    anchors: dict = {}
    if use_pbp_anchors:
        _cb('phase2', 0.0, 'Phase 2: Pinning quarter anchors via PBP events…')
        anchors = pin_pbp_anchors(
            game_id, video_id, stream_url, live_windows, home_team,
            probe_hits=probe_hits,
            force=force or force_phase1,
            workers=workers,
            chunk_duration_s=chunk_duration_s,
            download_workers=download_workers,
            chunk_quality=_chunk_quality,
            progress_cb=_cb)
        if anchors:
            _cb('phase2', 1.0,
                f'Phase 2 done — {len(anchors)} anchor(s): '
                f'{", ".join(f"Q{q}@{ts/60:.1f}min" for q, ts in sorted(anchors.items()))}')
        else:
            _cb('phase2', 1.0,
                'Phase 2: no PBP anchors found — using live zone estimate for Phase 3')
    else:
        _cb('phase2', 1.0, 'Phase 2 skipped (PBP anchors disabled)')

    # ── Phase 3: Quarter boundary detection ─────────────────────────────────
    _cb('phase3', 0.0, 'Phase 3: Finding quarter start boundaries…')
    q_starts = find_quarter_starts(
        video_id, stream_url, duration, live_windows, anchors, home_team,
        force=force or force_phase2,
        workers=workers,
        chunk_quality=_chunk_quality,
        progress_cb=_cb)

    if not q_starts:
        _cb('error', 0.35, 'Phase 3 failed — no quarter starts found')
        return None

    _cb('phase3', 1.0,
        f'Phase 3 done — {len(q_starts)} quarter(s): '
        f'{", ".join(f"Q{i+1}@{t/60:.1f}min" for i, t in enumerate(q_starts))}')

    # ── Phase 4+5: Dual-frame scan + assembly ────────────────────────────────
    all_segs, all_stops, total_probes = [], [], 0
    total_q = len(q_starts)

    q_ranges = []
    total_frames_all = 0
    for qi, q_vts in enumerate(q_starts):
        q_end = (q_starts[qi + 1] - 45 if qi + 1 < len(q_starts)
                 else q_vts + 15 * 60)
        q_end = min(q_end, duration - 1)
        # Each probe = 2 primary + potential 2 backup frames
        n_est = max(1, int((q_end - q_vts) / scan_step)) * 2
        q_ranges.append((q_vts, q_end, n_est))
        total_frames_all += n_est

    frames_done_total = 0
    t_phase4_start    = _t.time()

    for qi, q_vts in enumerate(q_starts):
        quarter = qi + 1
        q_end   = q_ranges[qi][1]
        p_lo    = 0.1 + 0.8 * (qi / total_q)
        p_hi    = 0.1 + 0.8 * ((qi + 1) / total_q)
        fdd_q   = [0]

        def _qcb(frac, ts_now=None, clk_str=None,
                 _q=quarter, _lo=p_lo, _hi=p_hi, _n=q_ranges[qi][2]):
            fdd_q[0] = int(frac * _n)
            fd  = frames_done_total + fdd_q[0]
            ela = _t.time() - t_phase4_start
            fps = fd / max(ela, 1)
            eta = (total_frames_all - fd) / max(fps, 0.01)
            ts_fmt  = f' @ {ts_now/60:.1f}min' if ts_now is not None else ''
            clk_fmt = f' → {clk_str}' if clk_str else ' → no clock'
            _cb('phase4', _lo + frac * (_hi - _lo),
                f'Q{_q}{ts_fmt}{clk_fmt}',
                extra={
                    'frames_done':   fd,
                    'frames_total':  total_frames_all,
                    'quarter':       _q,
                    'quarter_total': total_q,
                    'elapsed_s':     round(ela, 1),
                    'eta_s':         round(max(0, eta), 0),
                    'fps':           round(fps, 1),
                })

        _cb('phase4', p_lo,
            f'Q{quarter} dual-frame scan ({q_vts/60:.1f}–{q_end/60:.1f}min, '
            f'~{q_ranges[qi][2]//2} probes)…',
            extra={
                'frames_done':   frames_done_total,
                'frames_total':  total_frames_all,
                'quarter':       quarter,
                'quarter_total': total_q,
                'elapsed_s':     round(_t.time() - t_phase4_start, 1),
                'eta_s':         None, 'fps': None,
            })

        states = scan_clock_states(
            video_id, stream_url, quarter, q_vts, q_end, home_team,
            scan_step=scan_step, delta_s=delta_s, workers=workers,
            chunk_quality=_chunk_quality,
            progress_cb=_qcb)

        segs, stops = _assemble_segments(states, quarter, scan_step)
        all_segs.extend(segs)
        all_stops.extend(stops)
        total_probes      += len(states)
        frames_done_total += q_ranges[qi][2]

    elapsed  = round(_t.time() - t_total, 1)
    active_s = round(sum(s['clock_start'] - s['clock_end'] for s in all_segs), 1)

    print(f"[SegSync] Done: {len(all_segs)} segments  {len(all_stops)} stops  "
          f"{total_probes} probes  {elapsed}s total")

    result = {
        'game_id':       game_id,
        'video_id':      video_id,
        'home_team':     home_team or '',
        'generated_at':  datetime.now().isoformat(),
        'algorithm':     'dual_frame_v2',
        'scan_step_s':   scan_step,
        'delta_s':       delta_s,
        'workers':       workers,
        'quarters': [
            {'q': i + 1, 'vts_start': round(t, 1)}
            for i, t in enumerate(q_starts)
        ],
        'play_segments': all_segs,
        'stop_events':   all_stops,
        'stats': {
            'total_segments':  len(all_segs),
            'total_stops':     len(all_stops),
            'active_play_s':   active_s,
            'scan_frames':     total_probes,
            'elapsed_s':       elapsed,
        },
    }

    seg_file.write_text(json.dumps(result, indent=2), encoding='utf-8')
    _cb('done', 1.0,
        f"Done — {len(all_segs)} segments · {len(all_stops)} stops · {elapsed}s")
    return result
    """
    Full 3-phase sync pipeline.
    Phases 1 and 2 are cached and skipped on re-runs.
    Phase 3 (dense scan) re-runs unless force=False and cache exists.

    Output: data/cache/sync_segments_{game_id}.json
    Returns the segment map dict, or None on failure.

    Raises
    ------
    ZonesNotConfiguredError
        If the home team has no 'time' zone configured.
        The UI should catch this, surface the error message, and navigate
        the user to the Zone Detection tab.

        Example handling in a Flask/FastAPI route::

            try:
                result = run_segment_sync(game_id, video_id, home_team=team)
            except ZonesNotConfiguredError as e:
                return jsonify(e.to_dict()), 422   # redirect='zone_detection_tab'
    """
    import time as _t

    def _cb(phase, pct, msg, extra=None):
        if progress_cb:
            progress_cb(phase, pct, msg, extra=extra)

    seg_file = CACHE_DIR / f"sync_segments_{game_id}.json"
    if seg_file.exists() and not force:
        print(f"[SegSync] Cached segment map for {game_id}")
        return json.loads(seg_file.read_text(encoding='utf-8'))

    t_total = _t.time()

    # Auto-load home team from game cache
    if not home_team:
        try:
            gf = CACHE_DIR / f"pzkosz_{game_id}.json"
            if gf.exists():
                home_team = json.loads(gf.read_text(encoding='utf-8')).get('home_team')
        except Exception:
            pass

    # ── HARD ZONE GUARD — must be before any video I/O ───────────────────────
    # Raises ZonesNotConfiguredError if the 'time' zone is missing.
    # There is NO fallback (no Hough, no strip scan).
    # The UI must catch this and send the user to Zone Detection.
    zd_status = check_zones(home_team)
    if not zd_status['ok']:
        err = ZonesNotConfiguredError(home_team)
        _cb('error', 0, str(err))
        raise err

    print(f"[SegSync] home_team={home_team}  "
          f"time_zone=✓  "
          f"quarter_zone={'✓' if zd_status['has_quarter'] else '✗ (optional)'}")

    tools = check_tools()
    if not tools.get('ffmpeg'):
        _cb('error', 0, 'ffmpeg not found'); return None
    if not tools.get('yt-dlp'):
        _cb('error', 0, 'yt-dlp not found'); return None

    _cb('init', 0.02, 'Getting stream URL…')
    stream_url = get_stream_url(video_id)
    if not stream_url:
        _cb('error', 0, 'Failed to get stream URL'); return None

    _cb('init', 0.04, 'Getting video duration…')
    duration = get_video_duration(stream_url)
    print(f"[SegSync] duration={duration/60:.0f}min  "
          f"scan_step={scan_step}s  workers={workers}")

    # Phase 1
    _cb('phase1', 0.0, 'Phase 1: Finding game clock…')
    first_ts = find_game_area(video_id, stream_url, duration,
                               force=force or force_phase1,
                               home_team=home_team,
                               progress_cb=_cb)
    if first_ts is None:
        _cb('error', 0.1, 'Phase 1: no clock found in any probe — check zones and test frame first')
        return None
    _cb('phase1', 1.0, f'Phase 1 done — clock at {first_ts/60:.1f}min')

    # Phase 2
    _cb('phase2', 0.0, 'Phase 2: Finding quarter starts…')
    q_starts = find_quarter_starts(video_id, stream_url, duration, first_ts,
                                    force=force or force_phase2,
                                    home_team=home_team,
                                    progress_cb=_cb)
    _cb('phase2', 1.0, f'Phase 2 done — {len(q_starts)} quarter(s)')

    # Phase 3 — dense scan per quarter
    all_segs, all_stops, total_probes = [], [], 0
    total_q    = len(q_starts)

    # Pre-calculate total frame count across all quarters for ETA
    total_frames_all = 0
    q_ranges = []
    for qi, q_vts in enumerate(q_starts):
        q_end = (q_starts[qi+1] - 45 if qi+1 < len(q_starts) else q_vts + 15*60)
        q_end = min(q_end, duration - 1)
        n_est = max(1, int((q_end - q_vts) / scan_step))
        q_ranges.append((q_vts, q_end, n_est))
        total_frames_all += n_est

    frames_done_total = 0
    t_phase3_start    = _t.time()

    for qi, q_vts in enumerate(q_starts):
        quarter         = qi + 1
        q_vts_end, _, _ = q_ranges[qi]  # already computed above
        q_end           = q_ranges[qi][1]

        p_lo = 0.1 + 0.8 * (qi / total_q)
        p_hi = 0.1 + 0.8 * ((qi + 1) / total_q)

        frames_done_q = [0]   # mutable container for closure

        def _qcb(frac, ts_now=None, clk_str=None,
                 _q=quarter, _lo=p_lo, _hi=p_hi,
                 _n=q_ranges[qi][2]):
            frames_done_q[0] = int(frac * _n)
            fd_total = frames_done_total + frames_done_q[0]
            elapsed  = _t.time() - t_phase3_start
            fps_avg  = fd_total / max(elapsed, 1)
            eta_s    = (total_frames_all - fd_total) / max(fps_avg, 0.01)

            ts_fmt  = f' @ {ts_now/60:.1f}min' if ts_now is not None else ''
            clk_fmt = f' → {clk_str}' if clk_str else ' → no clock'
            _cb('phase3', _lo + frac * (_hi - _lo),
                f'Q{_q}{ts_fmt}{clk_fmt}',
                extra={
                    'frames_done':  fd_total,
                    'frames_total': total_frames_all,
                    'quarter':      _q,
                    'quarter_total': total_q,
                    'elapsed_s':    round(elapsed, 1),
                    'eta_s':        round(max(0, eta_s), 0),
                    'fps':          round(fps_avg, 1),
                })

        _cb('phase3', p_lo,
            f'Q{quarter} starting ({q_vts/60:.1f}–{q_end/60:.1f}min, ~{q_ranges[qi][2]} frames)…',
            extra={
                'frames_done':  frames_done_total,
                'frames_total': total_frames_all,
                'quarter':      quarter,
                'quarter_total': total_q,
                'elapsed_s':    round(_t.time() - t_phase3_start, 1),
                'eta_s':        None,
                'fps':          None,
            })

        segs, stops, n = scan_quarter_segments(
            video_id, stream_url, quarter, q_vts, q_end,
            home_team=home_team, scan_step=scan_step,
            workers=workers, progress_cb=_qcb)
        all_segs.extend(segs)
        all_stops.extend(stops)
        total_probes      += n
        frames_done_total += n

    elapsed    = round(_t.time() - t_total, 1)
    active_s   = round(sum(s['clock_start'] - s['clock_end'] for s in all_segs), 1)

    print(f"[SegSync] Done: {len(all_segs)} segments  {len(all_stops)} stops  "
          f"{total_probes} frames  {elapsed}s total")

    result = {
        'game_id':       game_id,
        'video_id':      video_id,
        'home_team':     home_team or '',
        'generated_at':  datetime.now().isoformat(),
        'scan_step_s':   scan_step,
        'workers':       workers,
        'quarters': [
            {'q': i+1, 'vts_start': round(t, 1)}
            for i, t in enumerate(q_starts)
        ],
        'play_segments': all_segs,
        'stop_events':   all_stops,
        'stats': {
            'total_segments':  len(all_segs),
            'total_stops':     len(all_stops),
            'active_play_s':   active_s,
            'scan_frames':     total_probes,
            'elapsed_s':       elapsed,
        },
    }

    seg_file.write_text(json.dumps(result, indent=2), encoding='utf-8')
    _cb('done', 1.0,
        f"Done — {len(all_segs)} segments · {len(all_stops)} stops · {elapsed}s")
    return result


def segment_sync_status(game_id: str, video_id: Optional[str] = None) -> dict:
    seg        = load_segment_map(game_id)
    zones_ok   = bool(video_id and (CACHE_DIR / f"sync_{video_id}_live_zones.json").exists())
    anchors_ok = bool(video_id and (CACHE_DIR / f"sync_{video_id}_anchors.json").exists())
    qstarts_ok = bool(video_id and (CACHE_DIR / f"sync_{video_id}_qstarts.json").exists())
    return {
        'game_id':      game_id,
        'video_id':     video_id,
        'has_segments': seg is not None,
        'phase1_done':  zones_ok,
        'phase2_done':  anchors_ok,
        'phase3_done':  qstarts_ok,
        'stats':        seg.get('stats')    if seg else None,
        'quarters':     seg.get('quarters') if seg else [],
        'generated_at': seg.get('generated_at') if seg else None,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Legacy run_sync  (PBP-anchor based, for backward compatibility)
# ══════════════════════════════════════════════════════════════════════════════

def run_sync(game_id: str, video_id: str, sync_anchors: list,
             force: bool = False,
             home_team: str = None,
             progress_cb: Callable = None) -> Optional[dict]:
    """
    Backward-compatible entry point: use run_segment_sync instead for new code.
    This delegates to run_segment_sync (ignores PBP anchors — zones + segments
    give better accuracy anyway).
    """
    return run_segment_sync(game_id, video_id, force=force,
                             home_team=home_team, progress_cb=progress_cb)


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import argparse

    p   = argparse.ArgumentParser(description='Module 04 — Video Sync (PaddleOCR)')
    sub = p.add_subparsers(dest='cmd')

    s = sub.add_parser('run', help='Full segment sync pipeline')
    s.add_argument('game_id'); s.add_argument('video_id')
    s.add_argument('--force', action='store_true')
    s.add_argument('--step',  type=float, default=SCAN_STEP_S,
                   help='Scan step in seconds (default 10)')
    s.add_argument('--workers', type=int, default=SCAN_WORKERS,
                   help='Parallel ffmpeg workers (default 8)')

    s = sub.add_parser('probe', help='Probe a single timestamp')
    s.add_argument('video_id'); s.add_argument('ts_s', type=float)
    s.add_argument('--team', default=None)

    s = sub.add_parser('lookup', help='Look up video timestamp from game clock')
    s.add_argument('game_id')
    s.add_argument('quarter', type=int)
    s.add_argument('clock',   help='MM:SS remaining, e.g. 3:00')

    s = sub.add_parser('status', help='Show sync status for a game')
    s.add_argument('game_id'); s.add_argument('--video_id', default=None)

    args = p.parse_args()
    sys.path.insert(0, str(BASE_DIR / 'modules'))

    def _cli_cb(phase, pct, msg):
        print(f"  [{phase:12s}] {pct*100:5.1f}%  {msg}")

    if args.cmd == 'run':
        result = run_segment_sync(args.game_id, args.video_id,
                                   force=args.force,
                                   scan_step=args.step,
                                   workers=args.workers,
                                   progress_cb=_cli_cb)
        if result:
            s = result['stats']
            print(f"\nDone: {s['total_segments']} segments  "
                  f"{s['total_stops']} stops  "
                  f"{s['scan_frames']} frames  "
                  f"{s['elapsed_s']}s")
        else:
            print("FAILED")
            sys.exit(1)

    elif args.cmd == 'probe':
        url = get_stream_url(args.video_id)
        if url:
            r = probe_timestamp(url, args.ts_s, args.video_id,
                                home_team=args.team)
            print(json.dumps(r, indent=2) if r else 'No clock found')

    elif args.cmd == 'lookup':
        seg_map = load_segment_map(args.game_id)
        if not seg_map:
            print(f"No segment map for {args.game_id} — run sync first")
            sys.exit(1)
        m = re.match(r'(\d+):(\d+)', args.clock)
        if not m:
            print("Clock must be MM:SS, e.g. 3:00"); sys.exit(1)
        remaining = int(m.group(1))*60 + int(m.group(2))
        vts = lookup_video_ts(seg_map, args.quarter, remaining)
        if vts is not None:
            h, rem = divmod(int(vts), 3600)
            mn, sc = divmod(rem, 60)
            print(f"Q{args.quarter}  {args.clock}  →  "
                  f"video {h:02d}:{mn:02d}:{sc:02d}  ({vts:.1f}s)")
        else:
            print(f"Q{args.quarter} {args.clock} not found in any play segment "
                  f"(falls in dead time / break)")

    elif args.cmd == 'status':
        print(json.dumps(segment_sync_status(args.game_id, args.video_id), indent=2))

    else:
        p.print_help()
