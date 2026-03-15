# Basketball Analytics — Project Reference
> Use this file to build new modules. It describes the current state of the repository — data flow, cache files, module APIs, and Flask routes.

---

## Directory Layout

```
ProjectRoot/
├── ProgramFiles/
│   ├── interface/
│   │   ├── app.py                  ← Flask server (port 5000)
│   │   └── templates/
│   │       ├── index.html          ← Main game browser
│   │       ├── overlay.html        ← Overlay detection lab + zone editor
│   │       └── sync.html           ← Sync viewer
│   └── modules/
│       ├── common.py               ← JSON helpers + path constants
│       ├── module_01_video_source.py
│       ├── module_02_pzkosz_connector.py
│       ├── module_03_game_finder.py
│       ├── module_04_sync.py
│       ├── module_05_overlay_detection.py
│       └── module_06_video_loader.py
└── data/
    ├── cache/                      ← All JSON cache files
    └── frames/
        └── {video_id}/
            ├── 1800.0.jpg          ← default width (1280px)
            └── 1800.0_w640.jpg     ← non-default width encoded in filename
```

`app.py` adds `modules/` to `sys.path`. Both `from common import ...` and `from module_06_video_loader import ...` work in any module.

---

## Python Environment Architecture

The project uses **two separate conda environments** to avoid DLL conflicts on Windows between PaddleOCR and future ML models (YOLO, etc.) that require incompatible library versions.

### Environments

| Env | Python path | Purpose | Key packages |
|---|---|---|---|
| `bball` | `F:\Program_Files\Conda\envs\bball\python.exe` | Flask app + PaddleOCR | PaddlePaddle-GPU, PaddleOCR 2.7.3, numpy <2.0, Flask |
| `bball_models` | `F:\Program_Files\Conda\envs\bball_models\python.exe` | Future ML models | YOLO, torch latest, numpy 2.x |

### Why two environments?

On Windows, DLLs are shared globally by filename. When both PyTorch and PaddlePaddle are in the same process, they both try to load `cudnn_cnn64_9.dll` — whichever loads first wins, and the other crashes. Separate processes have separate memory spaces, so there is no conflict.

### How Flask calls ML models (subprocess pattern)

The main `bball` Flask app calls `bball_models` as a **subprocess** and communicates via JSON written to `data/cache/`.

```python
# In any module — running a model from bball_models env
import subprocess, json
from common import CACHE_DIR

MODELS_PYTHON = r"F:\Program_Files\Conda\envs\bball_models\python.exe"

def run_detection(video_id: str, frame_ts_s: float) -> dict | None:
    out_file = CACHE_DIR / f"detection_{video_id}_{frame_ts_s}.json"

    result = subprocess.run(
        [MODELS_PYTHON, "modules/run_detection_worker.py",
         "--video_id", video_id,
         "--ts_s", str(frame_ts_s),
         "--out", str(out_file)],
        capture_output=True, text=True, timeout=120
    )

    if result.returncode != 0:
        print(f"[Detection] Worker failed: {result.stderr}")
        return None

    from common import load_json
    return load_json(out_file)
```

### Worker script pattern

Each ML task that runs in `bball_models` is a **standalone worker script** in `modules/`. It reads its arguments from CLI, does the work, and writes a JSON result to `data/cache/`.

```python
# modules/run_detection_worker.py  ← runs in bball_models env
import argparse, sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "ProgramFiles" / "modules"))

from common import save_json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_id")
    parser.add_argument("--ts_s", type=float)
    parser.add_argument("--out")
    args = parser.parse_args()

    # do ML work here — safe to import torch, YOLO, numpy 2.x
    import torch
    result = {"video_id": args.video_id, "ts_s": args.ts_s, "detections": []}

    save_json(Path(args.out), result)

if __name__ == "__main__":
    main()
```

### Rules for new modules using ML models

- If the module needs **PaddleOCR only** → run directly in `bball` env, no subprocess needed
- If the module needs **YOLO / torch / numpy 2.x** → run in `bball_models` env via subprocess worker
- Worker scripts live in `modules/` and are named `run_{task}_worker.py`
- Workers always write output to `data/cache/` as JSON
- Workers never import Flask or any `bball`-env-only packages
- The calling module always checks `result.returncode` before reading the output file

---

## Module Responsibilities

| Module | Does | Writes to cache |
|---|---|---|
| `common.py` | JSON helpers, path constants | — |
| `module_06_video_loader` | All video I/O: tool discovery, stream URLs, frame extraction to disk and numpy, frame streaming | `data/frames/{video_id}/` |
| `module_01` | Searches PZKosz YouTube channel for game VODs | `youtube_{game_id}.json`, `yt_info_{video_id}.json` |
| `module_02` | Scrapes pzkosz.pl for game data: PBP, rosters, stats, scores | `pzkosz_{game_id}.json` |
| `module_03` | Fetches team schedule from pzkosz.pl | `schedule_{team_id}.json` |
| `module_04` | Syncs game clock ↔ video timestamp via PaddleOCR on scoreboard zones | `sync_segments_{game_id}.json`, `sync_{video_id}_*.json` |
| `module_05` | Scans video for broadcast graphic overlays via Hough transform | `overlay_{video_id}_timeline.json`, `overlay_{video_id}_progress.json` |

---

## Module Independence — Core Rule

Every module must run standalone. Modules communicate **only through cache files in `data/cache/`**. The only shared imports allowed are `common.py` and `module_06_video_loader.py`.

```python
# WRONG — tight coupling
from module_04_sync import lookup_video_ts

# RIGHT — read cache, work locally
from common import load_json, CACHE_DIR
seg = load_json(CACHE_DIR / f"sync_segments_{game_id}.json")
```

---

## common.py

```python
from common import (
    BASE_DIR,       # Path — project root
    CACHE_DIR,      # Path — data/cache/
    FRAMES_DIR,     # Path — data/frames/
    sanitize_json,  # recursively converts numpy scalars/arrays to plain Python
    load_json,      # Path → dict | None
    save_json,      # Path, dict → writes file (calls sanitize_json internally)
)
```

Always use `save_json` instead of bare `json.dumps` when results may contain numpy values.

---

## module_06_video_loader

Single source of truth for all video operations.

```python
from module_06_video_loader import (
    # Tool discovery
    find_tool,           # find_tool("ffmpeg") → ["path/to/ffmpeg"]
    ytdlp_cmd,           # → ["path/to/yt-dlp"]
    check_tools,         # → {ffmpeg, ffprobe, yt-dlp, imageio_ffmpeg, errors:[]}

    # Resolution presets
    WIDTH_LOW,           # 640  — fast scan, minimal memory
    WIDTH_MEDIUM,        # 1280 — default; OCR and overlay detection
    WIDTH_HIGH,          # 1920 — full HD

    # YouTube
    get_stream_url,      # video_id → str | None  (in-process cache, ~6h valid)
    get_video_duration,  # stream_url → float seconds  (fallback: 7200.0)
    open_video,          # video_id → (stream_url, duration_s)

    # Frame — to disk (idempotent, cached)
    frame_path,          # video_id, ts_s, width=1280 → Path  (does NOT extract)
    frames_dir,          # video_id → Path  (creates dir)
    extract_frame,       # stream_url, ts_s, video_id, width → Path | None
    list_cached_frames,  # video_id → [{ts_s, path, url, width}]
    cached_frame_array,  # video_id, ts_s, width → np.ndarray BGR | None

    # Frame — to numpy array (no disk I/O)
    extract_frame_array, # stream_url, ts_s, width → np.ndarray BGR | None

    # Frame streaming generators
    stream_frames,       # stream_url, start_ts, end_ts, step_s, width → Iterator[(float, ndarray)]
    stream_frames_batch, # stream_url, [ts, ...], width → Iterator[(float, ndarray)]
)
```

**Frame filename convention:**
```
data/frames/{video_id}/1800.0.jpg        ← width=1280 (default, suffix omitted)
data/frames/{video_id}/1800.0_w640.jpg   ← width=640
data/frames/{video_id}/1800.0_w1920.jpg  ← width=1920
```

**No video files are ever saved.** `get_stream_url` returns a direct CDN URL via yt-dlp `-g`. Every ffmpeg call reads from that URL over the network and discards the stream after extracting what it needs.

**Typical usage:**
```python
from module_06_video_loader import open_video, stream_frames, WIDTH_LOW

url, duration = open_video(video_id)
if not url:
    return None

for ts, frame in stream_frames(url, 0, duration, step_s=30, width=WIDTH_LOW):
    # frame is np.ndarray BGR
    process(frame)
```

---

## IDs

| ID | Example | Source |
|---|---|---|
| `game_id` | `"202417"` | PZKosz URL `/mecz/202417/` — permanent |
| `video_id` | `"vJmA3dx8s6Y"` | YouTube URL `?v=vJmA3dx8s6Y` |

`game_id → video_id`: load `youtube_{game_id}.json`, read `.video_id`
`home_team → zone slug`: lowercase, non-alphanumeric → `_`, strip edges

---

## Data Flow

```
module_03  →  schedule_{team_id}.json
                  │
                  └─ game_id, home_team, away_team, date, pzkosz_url
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
module_02  →  pzkosz_{game_id}.json    module_01  →  youtube_{game_id}.json
              (PBP, rosters, stats,               (video_id, title, date)
               sync_anchors)                              │
                                                          ▼ video_id
                                              module_06  →  data/frames/{video_id}/
                                                            (extracted JPEGs, no video saved)
                                                                    │
                                    ┌───────────────────────────────┤
                                    ▼                               ▼
                        module_04 needs:                  module_05  →  overlay_{video_id}_timeline.json
                        scoreboard_zones_{slug}.json
                                    │
                                    ▼
                        sync_segments_{game_id}.json
                        (play segments, quarter starts,
                         stop events)
```

---

## Cache File Reference

### `schedule_{team_id}.json`  ← module_03

```json
{
  "team_id": "5",
  "league_id": "4",
  "team_slug": "anwil-wloclawek",
  "schedule_url": "https://rozgrywki.pzkosz.pl/liga/4/druzyny/d/5/anwil-wloclawek/terminarz.html",
  "fetched_at": "2024-11-15T10:00:00",
  "game_count": 30,
  "games": [
    {
      "game_id": "202417",
      "pzkosz_url": "https://rozgrywki.pzkosz.pl/mecz/202417/",
      "league_id": "4",
      "home_team": "Anwil",
      "away_team": "Trefl",
      "score_home": 85,
      "score_away": 78,
      "date": "15.11.2024",
      "datetime": "15.11.2024 18:00",
      "status": "finished",
      "pzkosz_fetched": true,
      "youtube_id": "vJmA3dx8s6Y"
    }
  ]
}
```

---

### `pzkosz_{game_id}.json`  ← module_02

```json
{
  "game_id": "202417",
  "parsed_at": "2024-11-15T12:00:00",
  "home_team": "Anwil",
  "away_team": "Trefl",
  "score_home": 85,
  "score_away": 78,
  "quarter_scores_home": [22, 19, 24, 20],
  "quarter_scores_away": [18, 21, 18, 21],
  "date": "15.11.2024",
  "roster_home": [{"jersey": 7, "name": "Jan Kowalski"}],
  "roster_away": [],
  "stats_home": [
    {
      "jersey": 7, "name": "Jan Kowalski",
      "pts": 18, "min": "34:20", "fg2": "4/6", "fg3": "2/4",
      "ft": "4/4", "reb": 5, "ast": 3, "to": 1, "stl": 1,
      "blk": 0, "eval": 22, "plus_minus": 8
    }
  ],
  "stats_away": [],
  "play_by_play": [
    {
      "type": "shot_made",
      "quarter": 1,
      "game_clock": "9:45:00",
      "game_elapsed_s": 15.0,
      "team": "home",
      "jersey": 7,
      "player_name": "Jan Kowalski",
      "points": 2,
      "shot_subtype": "jump_shot",
      "score_home": 2,
      "score_away": 0
    }
  ],
  "substitutions": [],
  "timeouts": [],
  "sync_anchors": [
    {
      "game_elapsed_s": 15.0,
      "game_clock": "9:45:00",
      "quarter": 1,
      "team": "home",
      "jersey": 7,
      "event_type": "shot_made",
      "score_home": 2,
      "score_away": 0,
      "score_string": "2:0",
      "video_ts_s": null,
      "confidence": null
    }
  ]
}
```

`game_elapsed_s` = seconds since tip-off. Q1 starts at 0, Q2 at 600, Q3 at 1200, Q4 at 1800.
`game_clock` = original PZKosz format `"MM:SS:CC"` (centiseconds), counting down from 10:00.

PBP event types: `shot_made`, `shot_missed`, `ft_made`, `ft_missed`, `rebound`, `assist`, `turnover`, `steal`, `block`, `foul`, `sub_in`, `sub_out`, `timeout`, `period_start`, `period_end`, `jump_ball`, `other`

---

### `youtube_{game_id}.json`  ← module_01

```json
{
  "game_id": "202417",
  "searched_at": "2024-11-16T09:00:00",
  "home_team": "Anwil",
  "away_team": "Trefl",
  "game_date": "15.11.2024",
  "video_id": "vJmA3dx8s6Y",
  "video_url": "https://www.youtube.com/watch?v=vJmA3dx8s6Y",
  "title": "Anwil Włocławek - Trefl Sopot | 15.11.2024",
  "duration_s": 7356,
  "published_at": "20241116",
  "date_diff_days": 1,
  "date_warning": false,
  "match_reason": "channel_search+title+date"
}
```

`video_id` may be `null` if no match was found. `match_reason` is `"manual"` if assigned via `set_video_manually()`.

---

### `scoreboard_zones_{slug}.json`  ← written by UI (overlay.html zone editor)

Required before running sync. `slug` = home team name lowercased, non-alphanumeric → `_`.

```json
{
  "team_slug": "anwil_wloclawek",
  "team_name": "Anwil Włocławek",
  "zones": {
    "time":    {"nbbox": [0.41, 0.01, 0.18, 0.05]},
    "quarter": {"nbbox": [0.48, 0.05, 0.06, 0.04]},
    "home":    {"nbbox": [0.30, 0.01, 0.10, 0.05]},
    "away":    {"nbbox": [0.60, 0.01, 0.10, 0.05]}
  },
  "updated": "2024-11-15T12:00:00"
}
```

`nbbox` = `[nx, ny, nw, nh]` as fractions of frame size (0.0–1.0).
`time` is the only required zone. `quarter` improves accuracy. `home`/`away` are informational only.

---

### `sync_segments_{game_id}.json`  ← module_04

Primary sync output. Maps (quarter, clock_remaining_s) → video timestamp.

```json
{
  "game_id": "202417",
  "video_id": "vJmA3dx8s6Y",
  "home_team": "Anwil",
  "generated_at": "2024-11-15T12:34:56",
  "scan_step_s": 10,
  "workers": 8,
  "quarters": [
    {"q": 1, "vts_start": 312.5},
    {"q": 2, "vts_start": 1048.0},
    {"q": 3, "vts_start": 1791.3},
    {"q": 4, "vts_start": 2534.7}
  ],
  "play_segments": [
    {
      "q": 1,
      "clock_start": 600.0,
      "clock_end": 522.3,
      "vts_start": 312.5,
      "vts_end": 390.2
    }
  ],
  "stop_events": [
    {
      "q": 1,
      "clock_at_stop": 450.0,
      "vts_resume_minus5": 485.0
    }
  ],
  "stats": {
    "total_segments": 24,
    "total_stops": 8,
    "active_play_s": 2240.0,
    "scan_frames": 440,
    "elapsed_s": 187.3
  }
}
```

`clock_start` / `clock_end` — remaining seconds, counting **down** (600 → 0).
`vts_start` / `vts_end` — video timestamps in seconds at those clock moments.
`vts_resume_minus5` — good jump-to point: 5s before play resumes after a stop.

**Lookup: game clock → video timestamp**
```python
def lookup_video_ts(segment_map: dict, quarter: int, clock_remaining_s: float):
    for seg in segment_map.get('play_segments', []):
        if seg['q'] != quarter:
            continue
        cs, ce = seg['clock_start'], seg['clock_end']
        if ce <= clock_remaining_s <= cs:
            frac = (cs - clock_remaining_s) / max(cs - ce, 0.1)
            return round(seg['vts_start'] + frac * (seg['vts_end'] - seg['vts_start']), 1)
    return None  # dead time: timeout, halftime, pre-game
```

---

### Sync intermediate caches (all keyed by video_id)

| File | Contents |
|---|---|
| `sync_{video_id}_game_area.json` | Phase 1 result: `{first_clock_ts, sample}` |
| `sync_{video_id}_qstarts.json` | Phase 2 result: `{q_starts: [312.5, 1048.0, ...]}` |
| `sync_{video_id}_frame_meta.json` | Per-timestamp OCR dict: `{"1800.0": {remaining_s, clock_str, conf, quarter, ...}}` |
| `sync_{video_id}_latest_probe.json` | Last manual probe result (same shape as one frame_meta entry) |

---

### `overlay_{video_id}_timeline.json`  ← module_05

```json
{
  "video_id": "vJmA3dx8s6Y",
  "segments": [
    {
      "start_ts": 0.0,
      "end_ts": 45.0,
      "duration_s": 45.0,
      "has_overlay": true,
      "nbbox": [0.0, 0.0, 1.0, 0.08],
      "position": "top",
      "confidence": 0.91,
      "type": "intro",
      "frame_count": 2
    }
  ],
  "summary": {
    "main_overlay": {
      "nbbox": [0.0, 0.0, 1.0, 0.08],
      "position": "top",
      "confidence": 0.91,
      "total_screen_time_s": 6240.0,
      "segment_count": 187
    },
    "intro_segments": [],
    "outro_segments": [],
    "other_segments": [],
    "total_overlay_s": 6285.0,
    "total_no_overlay_s": 915.0
  },
  "scan_meta": {
    "skip_frames": 30,
    "conf_threshold": 0.30,
    "total_frames_probed": 241,
    "duration_s": 7200.0,
    "elapsed_s": 847.2,
    "hough_params": {"canny_lo": 30, "canny_hi": 90, "hough_thresh": 40, "min_line_pct": 0.06, "max_gap": 15}
  }
}
```

`type` = `"intro"` | `"outro"` | `"main"` | `"other"` | `"none"`
`position` = `"top"` | `"bottom"` | `"left"` | `"right"` | `"center"` | `"top-center"` | `"bottom-center"`

---

## Module Public APIs

### module_01

```python
from module_01_video_source import (
    search_game_video,   # game_id, home_team, away_team, game_date → writes youtube_{game_id}.json
    set_video_manually,  # game_id, video_id → writes youtube_{game_id}.json
    load_video_cache,    # game_id → dict | None
    get_video_info,      # video_id → {title, duration_s, upload_date, ...}
    get_channel_videos,  # → list of channel video entries (cached 24h in pzkosz_channel_videos.json)
)
```

### module_02

```python
from module_02_pzkosz_connector import (
    fetch_game,   # game_id, pzkosz_url, force_refresh → writes pzkosz_{game_id}.json
    load_game,    # game_id → dict | None
)
```

### module_03

```python
from module_03_game_finder import (
    fetch_team_schedule,  # team_id, league_id, team_slug → writes schedule_{team_id}.json
    load_schedule,        # team_id → dict
    update_game_status,   # team_id, game_id, {pzkosz_fetched, youtube_id} → patches schedule in place
    list_cached_teams,    # → [{team_id, team_slug, league_id, game_count, fetched_at}]
)
```

### module_04

```python
from module_04_sync import (
    run_segment_sync,        # game_id, video_id, force, home_team, progress_cb → dict | None
    load_segment_map,        # game_id → dict | None
    lookup_video_ts,         # segment_map, quarter, clock_remaining_s → float | None
    segment_sync_status,     # game_id, video_id → status dict
    probe_timestamp,         # stream_url, ts_s, video_id, home_team → dict | None
    check_zones,             # home_team → {ok, has_time, has_quarter, zone_file, ...}
    ZonesNotConfiguredError, # raised by run_segment_sync if zone file missing
)
```

`run_segment_sync` raises `ZonesNotConfiguredError` if no `scoreboard_zones_{slug}.json` exists for the home team. Always catch it:

```python
from module_04_sync import run_segment_sync, ZonesNotConfiguredError
try:
    result = run_segment_sync(game_id, video_id)
except ZonesNotConfiguredError as e:
    # e.home_team, e.zone_file, e.redirect == 'zone_detection_tab'
    return jsonify(e.to_dict()), 422
```

3-phase algorithm:
- Phase 1 (~10 frames): probe 9 timestamps → find first game clock → cached in `sync_{video_id}_game_area.json`
- Phase 2 (~50 frames): binary search → find 4 quarter starts → cached in `sync_{video_id}_qstarts.json`
- Phase 3 (~440 frames): dense parallel scan every 10s per quarter → writes `sync_segments_{game_id}.json`

Phases 1 and 2 are skipped if their cache files exist. Requires PaddleOCR (GPU preferred) or EasyOCR fallback.

### module_05

```python
from module_05_overlay_detection import (
    detect_overlay_region,  # img_bgr (numpy BGR) → dict | None
    scan_video_overlays,    # video_id, stream_url, skip_frames, conf_threshold, ... → writes timeline
    get_hough_debug,        # img_bgr, canny_lo, canny_hi, hough_thresh, ... → debug dict for UI
    load_timeline,          # video_id → dict | None
    load_scan_progress,     # video_id → dict | None
)
```

`detect_overlay_region` returns:
```python
{
    "overlays":   [{"position": "top", "bbox": (x,y,w,h), "nbbox": (nx,ny,nw,nh), "confidence": 0.91}],
    "count":      1,
    "position":   "top",
    "nbbox":      (0.0, 0.0, 1.0, 0.08),
    "confidence": 0.91,
    "all_rects":  [{"x0":..., "y0":..., "x1":..., "y1":..., "score":...}],
}
```

`get_hough_debug` returns (for UI canvas rendering):
```python
{
    "edges_b64":   "data:image/png;base64,...",  # Canny edge map as PNG
    "h_lines":     [{"x1":..., "y1":..., "x2":..., "y2":..., "length":...}],
    "v_lines":     [...],
    "other_lines": [...],
    "all_rects":   [...],
    "best_rect":   {...},   # same shape as detect_overlay_region output
    "img_w":       1280,
    "img_h":       720,
    "params":      {"canny_lo": 30, "canny_hi": 90, "hough_thresh": 40, "min_line_pct": 0.06, "max_gap": 15},
}
```

---

## Flask API Routes

### Game / Schedule

| Method | URL | Notes |
|---|---|---|
| GET | `/api/teams` | list cached teams |
| GET | `/api/schedule/<team_id>` | schedule JSON |
| POST | `/api/fetch_schedule` | body: `{team_id, league_id, team_slug, force}` |
| POST | `/api/fetch_game/<team_id>/<game_id>` | fetches pzkosz + youtube for one game |
| POST | `/api/fetch_games_batch` | body: `{team_id, game_ids:[], force}` |
| GET | `/api/task/<task_id>` | `{status, message, has_result}` |
| GET | `/api/game/<game_id>` | teams, score, roster, youtube summary |
| GET | `/api/game/<game_id>/pbp` | PBP events, optional `?quarter=N` |
| GET | `/api/tools_check` | `{ffmpeg, ffprobe, yt-dlp, imageio_ffmpeg, errors}` |

### Sync

| Method | URL | Notes |
|---|---|---|
| GET | `/sync/<game_id>` | sync.html page |
| POST | `/api/sync/<game_id>/run_segments` | start segment sync, body: `{force}` |
| GET | `/api/sync/<game_id>/segments_status` | poll — may include `zones_required: true` |
| GET | `/api/sync/<game_id>/segments` | get saved segment map |
| GET | `/api/sync/<game_id>/pbp_mapped` | PBP events with `video_ts_s` resolved from segment map |
| POST | `/api/sync/<game_id>/probe_frame` | body: `{ts_s}` — extract + OCR one frame in background |
| GET | `/api/sync/<game_id>/probe_frame/result` | poll result with `?ts_s=1800.0` |
| GET | `/api/sync/<game_id>/frame_meta/<ts_s>` | stored OCR result for a timestamp |
| GET | `/api/sync/<game_id>/frames` | cached frames for this game's video |
| GET | `/api/sync/<game_id>/calibration` | legacy calibration JSON |
| GET | `/api/sync/<game_id>/pbp_with_ts` | PBP with timestamps via legacy calibration |

When zones are missing, `segments_status` returns:
```json
{
  "zones_required": true,
  "home_team": "Anwil",
  "zone_file": "data/cache/scoreboard_zones_anwil.json",
  "redirect": "zone_detection_tab"
}
```

### Overlay Detection

| Method | URL | Notes |
|---|---|---|
| GET | `/overlay` or `/overlay/<game_id>` | overlay.html |
| GET | `/api/overlay/extract_frame/<video_id>/<ts_s>` | extract and cache one frame |
| POST | `/api/overlay/hough_debug/<video_id>/<ts_s>` | body: hough params → full debug dict |
| POST | `/api/overlay/scan` | body: `{video_id, skip_frames, conf_threshold, hough_params}` |
| GET | `/api/overlay/scan_status/<task_id>` | `{status, progress, message, result}` |
| POST | `/api/overlay/scan_cancel/<task_id>` | cancel in-progress scan |
| GET | `/api/overlay/timeline/<video_id>` | get saved timeline JSON |
| GET | `/api/overlay/frames/<game_id>` | cached frames via game lookup |
| GET | `/api/overlay/frames_by_vid/<video_id>` | cached frames directly by video_id |

### Scoreboard Zone Editor

| Method | URL | Notes |
|---|---|---|
| GET | `/api/scoreboard_zones` | list all saved zone configs |
| GET | `/api/scoreboard_zones/<team_slug>` | zones for one team |
| POST | `/api/scoreboard_zones/<team_slug>` | save zones, body: `{team_name, zones: {time, quarter, score}}` |

### Static Files

| GET | `/data/frames/<video_id>/<filename>` | serve extracted JPEG frame |
|---|---|---|

---

## Building a New Module

```python
from __future__ import annotations
import sys
from pathlib import Path

_MODULE_DIR = Path(__file__).resolve().parent
if str(_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_MODULE_DIR))

from common import BASE_DIR, CACHE_DIR, load_json, save_json
from module_06_video_loader import open_video, extract_frame_array, WIDTH_LOW

def run_mymodule(game_id: str, force: bool = False):
    # 1. Load dependencies from cache
    yt  = load_json(CACHE_DIR / f"youtube_{game_id}.json")
    seg = load_json(CACHE_DIR / f"sync_segments_{game_id}.json")
    if not yt or not yt.get("video_id"):
        print("No video — fetch game data first"); return None
    video_id = yt["video_id"]

    # 2. Return cached result if available
    out_file = CACHE_DIR / f"mymodule_{game_id}.json"
    if out_file.exists() and not force:
        return load_json(out_file)

    # 3. Do work
    url, duration = open_video(video_id)
    if not url:
        return None

    result = {"game_id": game_id, "video_id": video_id}

    # 4. Save — save_json handles numpy types automatically
    save_json(out_file, result)
    return result
```
