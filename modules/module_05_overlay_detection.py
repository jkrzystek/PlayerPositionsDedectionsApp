"""
Module 05 — Overlay Detection
=============================================================================
Scans a video stream for broadcast graphics overlays (scoreboards, lower-thirds,
intro/outro screens) using Hough-based rectangle detection.

NO colour assumptions — works on black, white, red, transparent overlays.
Detects by SHAPE: overlays have laser-straight rectangular edges.

OUTPUT  data/cache/overlay_{video_id}_timeline.json
  Segments of consecutive frames with the same overlay present.
  Only changes are stored → memory-efficient.
  Final summary classifies: main | intro | outro | other | none

USAGE
  from module_05_overlay_detection import scan_video_overlays, get_hough_debug
  result = scan_video_overlays(video_id, stream_url, skip_frames=30)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

BASE_DIR  = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

FRAME_W = 1280   # extraction width

# ── Helpers ───────────────────────────────────────────────────────────────────

def _sanitize(obj):
    """Recursively convert numpy scalars/arrays to plain Python."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(i) for i in obj]
    if hasattr(obj, 'item'):
        return obj.item()
    if hasattr(obj, 'tolist'):
        return obj.tolist()
    return obj


def _find_tool(name: str) -> list:
    py = Path(sys.executable)
    candidates: list[Path] = []
    if name in ("ffmpeg", "ffprobe"):
        try:
            import imageio_ffmpeg
            ffmpeg_exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
            candidates.append(ffmpeg_exe if name == "ffmpeg"
                               else ffmpeg_exe.parent / "ffprobe.exe")
        except Exception:
            pass
    for folder in [py.parent, py.parent / "Scripts", py.parent / "bin"]:
        candidates += [folder / name, folder / f"{name}.exe"]
    import shutil
    which = shutil.which(name)
    if which:
        return [which]
    for c in candidates:
        if c.exists():
            return [str(c)]
    return [name]


def _ytdlp_cmd():
    py = Path(sys.executable)
    for c in [py.parent/"yt-dlp.exe", py.parent/"yt-dlp",
              py.parent/"Scripts"/"yt-dlp.exe", py.parent/"Scripts"/"yt-dlp"]:
        if c.exists():
            return [str(c)]
    return [sys.executable, "-m", "yt_dlp"]


# ── Hough debug (for UI visualizer) ──────────────────────────────────────────

def get_hough_debug(img_bgr: np.ndarray,
                    canny_lo: int = 30, canny_hi: int = 90,
                    hough_thresh: int = 40,
                    min_line_pct: float = 0.06,
                    max_gap: int = 15) -> dict:
    """
    Run Canny + HoughLinesP and return all data needed for UI canvas rendering.

    Returns:
      edges_png_b64   : base64-encoded PNG of Canny edge map
      h_lines         : list of {x1,y1,x2,y2,length} horizontal lines
      v_lines         : list of {x1,y1,x2,y2,length} vertical lines
      other_lines     : angled lines (usually noise)
      all_rects       : scored candidate rectangles
      best_rect       : top-scoring rectangle or null
      img_w, img_h    : dimensions
      params          : echo of input params
    """
    import cv2, base64

    H, W   = img_bgr.shape[:2]
    gray   = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur   = cv2.GaussianBlur(gray, (3, 3), 0)
    edges  = cv2.Canny(blur, canny_lo, canny_hi)

    # Encode edge map as base64 PNG for transport to browser
    _, buf = cv2.imencode('.png', edges)
    edges_b64 = "data:image/png;base64," + __import__('base64').b64encode(buf).decode()

    MIN_LINE = int(W * min_line_pct)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                            threshold=hough_thresh,
                            minLineLength=MIN_LINE,
                            maxLineGap=max_gap)

    h_lines_out, v_lines_out, other_out = [], [], []
    h_lines_raw, v_lines_raw = [], []

    if lines is not None:
        for seg in lines[:, 0]:
            x1, y1, x2, y2 = [int(v) for v in seg]
            dx, dy = abs(x2 - x1), abs(y2 - y1)
            length = float(np.sqrt(dx*dx + dy*dy))
            angle  = float(np.degrees(np.arctan2(dy, dx)))
            entry  = {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2, 'length': round(length, 1)}

            if angle < 10:
                h_lines_out.append(entry)
                y_m = (y1 + y2) / 2.0
                h_lines_raw.append((min(x1,x2), y_m, max(x1,x2), y_m, length))
            elif angle > 80:
                v_lines_out.append(entry)
                x_m = (x1 + x2) / 2.0
                v_lines_raw.append((x_m, min(y1,y2), x_m, max(y1,y2), length))
            else:
                other_out.append(entry)

    # Run full detection to get candidate rects
    result = detect_overlay_region(img_bgr,
                                   canny_lo=canny_lo, canny_hi=canny_hi,
                                   hough_thresh=hough_thresh,
                                   min_line_pct=min_line_pct,
                                   max_gap=max_gap)

    return _sanitize({
        'edges_b64':   edges_b64,
        'h_lines':     h_lines_out,
        'v_lines':     v_lines_out,
        'other_lines': other_out,
        'all_rects':   result['all_rects'] if result else [],
        'best_rect':   result,
        'img_w':       int(W),
        'img_h':       int(H),
        'params': {
            'canny_lo': canny_lo, 'canny_hi': canny_hi,
            'hough_thresh': hough_thresh,
            'min_line_pct': min_line_pct,
            'max_gap': max_gap,
        }
    })


# ── Core detector (parameterised, re-exports from here) ──────────────────────

def detect_overlay_region(img_bgr: np.ndarray,
                          canny_lo: int = 30, canny_hi: int = 90,
                          hough_thresh: int = 40,
                          min_line_pct: float = 0.06,
                          max_gap: int = 15,
                          min_score: float = 0.20) -> Optional[dict]:
    """
    Detect broadcast graphics overlay by finding perfect straight-edged rectangles.
    Parameterised so the UI can tune Hough/Canny settings live.
    """
    import cv2

    H, W = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, canny_lo, canny_hi)

    MIN_LINE = int(W * min_line_pct)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                            threshold=hough_thresh,
                            minLineLength=MIN_LINE,
                            maxLineGap=max_gap)
    if lines is None:
        return None

    h_lines, v_lines = [], []
    for seg in lines[:, 0]:
        x1, y1, x2, y2 = seg
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        length = np.sqrt(dx*dx + dy*dy)
        angle  = np.degrees(np.arctan2(dy, dx))
        if angle < 10:
            y_m = (y1 + y2) / 2.0
            h_lines.append((min(x1,x2), y_m, max(x1,x2), y_m, length))
        elif angle > 80:
            x_m = (x1 + x2) / 2.0
            v_lines.append((x_m, min(y1,y2), x_m, max(y1,y2), length))

    if len(h_lines) < 2:
        return None

    h_lines.sort(key=lambda l: l[1])

    def _cluster_h(lines, gap=8):
        bands, cur_y, cur_segs = [], lines[0][1], [lines[0]]
        for seg in lines[1:]:
            if abs(seg[1] - cur_y) <= gap:
                cur_segs.append(seg)
            else:
                bands.append(cur_segs)
                cur_y, cur_segs = seg[1], [seg]
        bands.append(cur_segs)
        return bands

    def _band_info(segs):
        y_m   = float(np.mean([s[1] for s in segs]))
        spans = sorted([(s[0], s[2]) for s in segs])
        cov = 0; cx0, cx1 = spans[0]
        for a, b in spans[1:]:
            if a <= cx1 + 15: cx1 = max(cx1, b)
            else: cov += cx1 - cx0; cx0, cx1 = a, b
        cov += cx1 - cx0
        return {'y': y_m, 'total_px': sum(s[4] for s in segs),
                'cov': float(cov), 'x_min': float(spans[0][0]), 'x_max': float(cx1)}

    bands    = [_band_info(b) for b in _cluster_h(h_lines)]
    candidates = []

    def _score_rect(x0, y0, x1, y1, top_cov, bot_cov):
        bw, bh = x1 - x0, y1 - y0
        if bw < W * 0.05 or bh < 10 or bh > H * 0.50:
            return 0.0
        edge_score = min(1.0, max(top_cov, bot_cov) / bw)
        crop = img_bgr[int(y0):int(y1), int(x0):int(x1)]
        if crop.size < 100:
            return 0.0
        cx0i, cx1i = max(0, bw//4), min(int(bw), 3*int(bw)//4)
        strip = crop[:, cx0i:cx1i]
        if strip.size == 0:
            return 0.0
        mean_std = float(np.mean([np.std(strip[:,:,c]) for c in range(3)]))
        unif_score = max(0.0, 1.0 - mean_std / 80.0)
        PAD = int(W * 0.03)
        v_left  = sum(1 for v in v_lines if abs(v[0]-x0)<PAD and v[1]<=y0+bh*0.3 and v[2]>=y1-bh*0.3)
        v_right = sum(1 for v in v_lines if abs(v[0]-x1)<PAD and v[1]<=y0+bh*0.3 and v[2]>=y1-bh*0.3)
        v_score = min(1.0, (v_left + v_right) * 0.5)
        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        interior_edges = float(np.mean(cv2.Canny(gray_crop, 40, 120) > 0))
        text_score = 1.0 if 0.01 < interior_edges < 0.35 else 0.3
        edge_bonus = (0.3 if y0 <= H*0.12 else
                      0.3 if y1 >= H*0.85 else
                      0.2 if x0 <= W*0.05 else
                      0.2 if x1 >= W*0.95 else 0.0)
        ar = bw / max(bh, 1)
        ar_score = min(1.0, ar / 8.0) if ar >= 1.5 else 0.3
        return (edge_score*0.35 + unif_score*0.25 + text_score*0.15 +
                v_score*0.10 + ar_score*0.10 + edge_bonus*0.05)

    for i, b1 in enumerate(bands):
        for b2 in bands[i+1:]:
            y_top, y_bot = b1['y'], b2['y']
            if y_bot - y_top < 12 or y_bot - y_top > H * 0.45:
                continue
            xl = max(b1['x_min'], b2['x_min'])
            xr = min(b1['x_max'], b2['x_max'])
            if xr - xl < W * 0.04:
                xl = min(b1['x_min'], b2['x_min'])
                xr = max(b1['x_max'], b2['x_max'])
                if xr - xl < W * 0.04:
                    continue
            sc = _score_rect(xl, y_top, xr, y_bot, b1['cov'], b2['cov'])
            if sc >= min_score:
                candidates.append({'x0': xl, 'y0': y_top, 'x1': xr, 'y1': y_bot,
                                   'score': sc, 'top_cov': b1['cov'], 'bot_cov': b2['cov']})

    if not candidates:
        return None

    candidates.sort(key=lambda c: -c['score'])

    def _iou(a, b):
        ix0 = max(a['x0'], b['x0']); iy0 = max(a['y0'], b['y0'])
        ix1 = min(a['x1'], b['x1']); iy1 = min(a['y1'], b['y1'])
        inter = max(0, ix1-ix0) * max(0, iy1-iy0)
        if inter == 0: return 0.0
        aa = (a['x1']-a['x0']) * (a['y1']-a['y0'])
        ab = (b['x1']-b['x0']) * (b['y1']-b['y0'])
        return inter / max(1, aa + ab - inter)

    kept = []
    for c in candidates:
        if all(_iou(c, k) < 0.40 for k in kept):
            kept.append(c)
        if len(kept) >= 8:
            break

    def _make_overlay(rc):
        PAD  = 4
        x0i  = max(0, int(rc['x0']) - PAD); y0i = max(0, int(rc['y0']) - PAD)
        x1i  = min(W, int(rc['x1']) + PAD); y1i = min(H, int(rc['y1']) + PAD)
        bw_o = x1i - x0i; bh_o = y1i - y0i
        cx_n = (x0i + x1i) / 2.0 / W; cy_n = (y0i + y1i) / 2.0 / H
        if   cy_n < 0.20: pos = 'top'
        elif cy_n > 0.80: pos = 'bottom'
        elif cx_n < 0.25: pos = 'left'
        elif cx_n > 0.75: pos = 'right'
        else:             pos = 'center'
        if cy_n > 0.60 and pos == 'center': pos = 'bottom-center'
        elif cy_n < 0.40 and pos == 'center': pos = 'top-center'
        return {
            'position':   pos,
            'bbox':       (int(x0i), int(y0i), int(bw_o), int(bh_o)),
            'nbbox':      (round(x0i/W, 4), round(y0i/H, 4),
                           round(bw_o/W, 4), round(bh_o/H, 4)),
            'confidence': round(float(min(1.0, rc['score'])), 3),
        }

    def _py(v):
        if isinstance(v, dict):          return {k: _py(vv) for k, vv in v.items()}
        if isinstance(v, (list, tuple)): return [_py(i) for i in v]
        if hasattr(v, 'item'):           return v.item()
        return v

    overlays = _py([_make_overlay(r) for r in kept])
    best     = overlays[0] if overlays else None

    all_rects_debug = _py([{
        'x0': c['x0'], 'y0': c['y0'], 'x1': c['x1'], 'y1': c['y1'],
        'score': float(c['score']),
    } for c in candidates[:12]])

    if best:
        print(f"[Overlay] Found {len(overlays)} overlay(s) — "
              + "  ".join(f"{o['position']} {o['confidence']*100:.0f}%" for o in overlays))

    return {
        'overlays':   overlays,
        'count':      len(overlays),
        'position':   best['position']   if best else None,
        'bbox':       best['bbox']        if best else None,
        'nbbox':      best['nbbox']       if best else None,
        'confidence': best['confidence']  if best else 0.0,
        'all_rects':  all_rects_debug,
    }


# ── Video scanning ────────────────────────────────────────────────────────────

def _overlays_match(a: Optional[dict], b: Optional[dict],
                    pos_tol: float = 0.05) -> bool:
    """
    True if two detection results represent the same set of overlays.
    Compares the overlays list — count must match and each bbox within pos_tol.
    """
    a_none = (a is None or a.get('count', 0) == 0)
    b_none = (b is None or b.get('count', 0) == 0)
    if a_none and b_none: return True
    if a_none or  b_none: return False
    oa = a.get('overlays', []); ob = b.get('overlays', [])
    if len(oa) != len(ob): return False
    for ra, rb in zip(oa, ob):
        nb_a, nb_b = ra['nbbox'], rb['nbbox']
        if not all(abs(nb_a[i] - nb_b[i]) < pos_tol for i in range(4)):
            return False
    return True


def _extract_frame_to_array(stream_url: str, ts_s: float,
                             timeout: int = 20) -> Optional[np.ndarray]:
    """Extract a single frame at ts_s directly into a numpy array (no file saved)."""
    import subprocess, cv2
    cmd = _find_tool("ffmpeg") + [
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
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def get_stream_url(video_id: str, quality: str = "best[height<=720]") -> Optional[str]:
    """Get a direct streamable URL (reused from module_04 pattern)."""
    import subprocess
    url = f"https://www.youtube.com/watch?v={video_id}"
    cmd = _ytdlp_cmd() + ["--no-warnings", "-g", "-f", quality, url]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            urls = [u.strip() for u in r.stdout.strip().splitlines() if u.strip()]
            return urls[0] if urls else None
    except Exception as e:
        print(f"[Overlay] yt-dlp failed: {e}")
    return None


def scan_video_overlays(
    video_id: str,
    stream_url: str,
    skip_frames: int = 30,       # extract every N seconds
    conf_threshold: float = 0.30,
    duration_s: float = 7200.0,
    progress_cb: Callable = None,
    hough_params: dict = None,   # optional tuned params from UI
    cancel_flag: list = None,    # [False] — set [True] to cancel
) -> dict:
    """
    Scan the full video for overlay changes. Store only transitions.

    skip_frames : seconds between probed frames (lower = more detail, slower)
    conf_threshold : minimum detection confidence to consider overlay present

    Output JSON structure:
      segments   : [{start_ts, end_ts, duration_s, nbbox, position,
                     confidence, type, frame_count}]
      summary    : {main_overlay, intro_segments, outro_segments, total_duration_s}
      scan_meta  : {skip_frames, total_frames_probed, duration_s, elapsed_s}
    """
    hp = hough_params or {}
    canny_lo    = hp.get('canny_lo', 30)
    canny_hi    = hp.get('canny_hi', 90)
    hough_thresh= hp.get('hough_thresh', 40)
    min_line_pct= hp.get('min_line_pct', 0.06)
    max_gap     = hp.get('max_gap', 15)
    min_score   = conf_threshold

    def _cb(pct, msg):
        if progress_cb:
            progress_cb(pct, msg)

    _cb(0, "Starting scan…")
    print(f"[Overlay] Scanning {video_id}  skip={skip_frames}s  "
          f"conf≥{conf_threshold}  duration≈{duration_s/60:.0f}min")

    t_start     = time.time()
    segments:   list[dict] = []
    cur_seg:    Optional[dict] = None  # segment being built
    cur_overlay: Optional[dict] = None
    frames_probed = 0
    ts = 0.0

    while ts <= duration_s:
        if cancel_flag and cancel_flag[0]:
            print("[Overlay] Scan cancelled")
            break

        pct = min(99, ts / max(duration_s, 1) * 100)
        _cb(pct, f"t={ts:.0f}s  ({frames_probed} frames, {len(segments)} segments)")

        img = _extract_frame_to_array(stream_url, ts)
        frames_probed += 1

        if img is not None:
            det = detect_overlay_region(img,
                                        canny_lo=canny_lo, canny_hi=canny_hi,
                                        hough_thresh=hough_thresh,
                                        min_line_pct=min_line_pct,
                                        max_gap=max_gap,
                                        min_score=min_score)
        else:
            det = None
            print(f"[Overlay] Frame extraction failed at t={ts:.0f}s")

        # ── Detect change ──────────────────────────────────────────────────
        changed = not _overlays_match(cur_overlay, det)

        if changed:
            # Close current segment
            if cur_seg is not None:
                cur_seg['end_ts']     = round(ts, 1)
                cur_seg['duration_s'] = round(ts - cur_seg['start_ts'], 1)
                segments.append(cur_seg)

            # Open new segment
            cur_overlay = det
            cur_seg = {
                'start_ts':    round(ts, 1),
                'end_ts':      None,
                'duration_s':  None,
                # All detected overlay zones (list, supports multiple zones)
                'overlays':    [{'nbbox': list(o['nbbox']), 'position': o['position'],
                                 'confidence': o['confidence']}
                                for o in (det.get('overlays', []) if det else [])],
                # Best/primary overlay (backwards-compat)
                'nbbox':       list(det['nbbox']) if det else None,
                'position':    det['position'] if det else None,
                'confidence':  det['confidence'] if det else 0.0,
                'zone_count':  det.get('count', 0) if det else 0,
                'has_overlay': det is not None,
                'frame_count': 1,
            }
        else:
            if cur_seg:
                cur_seg['frame_count'] = cur_seg.get('frame_count', 0) + 1

        ts += skip_frames

    # Close final segment
    if cur_seg is not None:
        end = min(ts, duration_s)
        cur_seg['end_ts']     = round(end, 1)
        cur_seg['duration_s'] = round(end - cur_seg['start_ts'], 1)
        segments.append(cur_seg)

    elapsed = round(time.time() - t_start, 1)
    _cb(100, f"Done — {frames_probed} frames in {elapsed}s")

    # ── Classify segments ─────────────────────────────────────────────────────
    _classify_segments(segments, duration_s)

    # ── Build summary ─────────────────────────────────────────────────────────
    summary = _build_summary(segments)

    result = {
        'video_id':  video_id,
        'segments':  segments,
        'summary':   summary,
        'scan_meta': {
            'skip_frames':       skip_frames,
            'conf_threshold':    conf_threshold,
            'total_frames_probed': frames_probed,
            'duration_s':        round(duration_s, 1),
            'elapsed_s':         elapsed,
            'hough_params':      {
                'canny_lo': canny_lo, 'canny_hi': canny_hi,
                'hough_thresh': hough_thresh,
                'min_line_pct': min_line_pct, 'max_gap': max_gap,
            },
        },
    }

    # ── Save ──────────────────────────────────────────────────────────────────
    out = CACHE_DIR / f"overlay_{video_id}_timeline.json"
    out.write_text(json.dumps(_sanitize(result), indent=2))
    print(f"[Overlay] Saved: {out}  ({len(segments)} segments)")

    return _sanitize(result)


def _classify_segments(segments: list, duration_s: float):
    """
    Tag each segment as: main | intro | outro | other | none

    Rules:
     - none  : no overlay detected
     - intro : has_overlay AND start_ts < 15% of video
     - outro : has_overlay AND end_ts   > 85% of video
     - main  : the overlay type with the most total screen time
     - other : everything else with an overlay
    """
    overlay_segs = [s for s in segments if s.get('has_overlay')]
    if not overlay_segs:
        for s in segments:
            s['type'] = 'none'
        return

    # Group by normalised bbox (rounded to 5%) to find the dominant overlay
    def _key(seg):
        nb = seg.get('nbbox') or [0, 0, 0, 0]
        return tuple(round(v * 20) for v in nb)   # 5% grid

    from collections import defaultdict
    dur_by_key: dict = defaultdict(float)
    for s in overlay_segs:
        dur_by_key[_key(s)] += s.get('duration_s') or 0

    main_key = max(dur_by_key, key=lambda k: dur_by_key[k])

    for s in segments:
        if not s.get('has_overlay'):
            s['type'] = 'none'
            continue
        ts0 = s['start_ts']
        ts1 = s.get('end_ts') or ts0
        mid = (ts0 + ts1) / 2.0
        if mid < duration_s * 0.12:
            s['type'] = 'intro'
        elif mid > duration_s * 0.88:
            s['type'] = 'outro'
        elif _key(s) == main_key:
            s['type'] = 'main'
        else:
            s['type'] = 'other'


def _build_summary(segments: list) -> dict:
    main_segs   = [s for s in segments if s.get('type') == 'main']
    intro_segs  = [s for s in segments if s.get('type') == 'intro']
    outro_segs  = [s for s in segments if s.get('type') == 'outro']
    other_segs  = [s for s in segments if s.get('type') == 'other']

    def _total(segs):
        return round(sum(s.get('duration_s') or 0 for s in segs), 1)

    # Representative main overlay = highest-confidence main segment
    main_overlay = None
    if main_segs:
        best = max(main_segs, key=lambda s: s.get('confidence', 0))
        main_overlay = {
            'nbbox':    best.get('nbbox'),
            'position': best.get('position'),
            'confidence': best.get('confidence'),
            'total_screen_time_s': _total(main_segs),
            'segment_count': len(main_segs),
        }

    return {
        'main_overlay':    main_overlay,
        'intro_segments':  intro_segs,
        'outro_segments':  outro_segs,
        'other_segments':  other_segs,
        'total_overlay_s': _total([s for s in segments if s.get('has_overlay')]),
        'total_no_overlay_s': _total([s for s in segments if not s.get('has_overlay')]),
    }


# ── Load / save helpers ───────────────────────────────────────────────────────

def load_timeline(video_id: str) -> Optional[dict]:
    f = CACHE_DIR / f"overlay_{video_id}_timeline.json"
    return json.loads(f.read_text()) if f.exists() else None


def save_scan_progress(video_id: str, data: dict):
    f = CACHE_DIR / f"overlay_{video_id}_progress.json"
    f.write_text(json.dumps(_sanitize(data)))


def load_scan_progress(video_id: str) -> Optional[dict]:
    f = CACHE_DIR / f"overlay_{video_id}_progress.json"
    return json.loads(f.read_text()) if f.exists() else None
