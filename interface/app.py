"""
Local Interface — Basketball Analytics Dev Tool
Run with: python interface/app.py
Open:     http://localhost:5000
"""

import json
import sys
import threading
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "modules"))

from flask import Flask, jsonify, render_template, request, redirect, url_for, send_from_directory

app = Flask(__name__)

# Track running background tasks
_tasks: dict[str, dict] = {}

# Overlay scan tasks
_overlay_tasks:  dict[str, dict] = {}
_overlay_cancel: dict[str, list] = {}


def _run_in_thread(task_id: str, fn, *args, **kwargs):
    _tasks[task_id] = {"status": "running", "message": "Starting...", "result": None}
    def wrapper():
        try:
            result = fn(*args, **kwargs)
            _tasks[task_id] = {"status": "done", "message": "Completed", "result": result}
        except Exception as e:
            _tasks[task_id] = {"status": "error", "message": str(e), "result": None}
    threading.Thread(target=wrapper, daemon=True).start()


# ─── Main routes ──────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/teams")
def api_teams():
    from module_03_game_finder import list_cached_teams
    return jsonify(list_cached_teams())

@app.route("/api/schedule/<team_id>")
def api_schedule(team_id: str):
    from module_03_game_finder import load_schedule
    return jsonify(load_schedule(team_id))

@app.route("/api/fetch_schedule", methods=["POST"])
def api_fetch_schedule():
    body = request.json or {}
    team_id   = body.get("team_id", "").strip()
    league_id = body.get("league_id", "").strip()
    team_slug = body.get("team_slug", "").strip()
    force     = body.get("force", False)
    if not team_id or not league_id or not team_slug:
        return jsonify({"status": "error", "message": "team_id, league_id and team_slug are required"}), 400
    task_id = f"schedule_{team_id}"
    if task_id in _tasks and _tasks[task_id]["status"] == "running":
        return jsonify({"status": "already_running"})
    from module_03_game_finder import fetch_team_schedule
    _run_in_thread(task_id, fetch_team_schedule, team_id, league_id, team_slug, force_refresh=force)
    return jsonify({"status": "started", "task_id": task_id})

@app.route("/api/fetch_game/<team_id>/<game_id>", methods=["POST"])
def api_fetch_game(team_id: str, game_id: str):
    task_id = f"game_{game_id}"
    if task_id in _tasks and _tasks[task_id]["status"] == "running":
        return jsonify({"status": "already_running"})
    from module_03_game_finder import load_schedule
    schedule = load_schedule(team_id)
    game = next((g for g in schedule.get("games", []) if g["game_id"] == game_id), None)
    if not game:
        return jsonify({"status": "error", "message": f"Game {game_id} not in schedule"}), 404
    pzkosz_url = game.get("pzkosz_url", f"https://rozgrywki.pzkosz.pl/mecz/{game_id}/")
    force = (request.json or {}).get("force", False)
    def _fetch_both():
        from module_02_pzkosz_connector import fetch_game
        from module_01_video_source import search_game_video
        from module_03_game_finder import update_game_status
        pzkosz_data = fetch_game(game_id, pzkosz_url, force_refresh=force)
        yt_data = search_game_video(game_id, game.get("home_team",""), game.get("away_team",""), game.get("date",""), force_refresh=force)
        update_game_status(team_id, game_id, {"pzkosz_fetched": "error" not in pzkosz_data, "youtube_id": yt_data.get("video_id")})
        return {"pzkosz": pzkosz_data, "youtube": yt_data}
    _run_in_thread(task_id, _fetch_both)
    return jsonify({"status": "started", "task_id": task_id})

@app.route("/api/fetch_games_batch", methods=["POST"])
def api_fetch_games_batch():
    body = request.json or {}
    team_id  = body.get("team_id", "")
    game_ids = body.get("game_ids", [])
    force    = body.get("force", False)
    task_id  = f"batch_{team_id}"
    if task_id in _tasks and _tasks[task_id]["status"] == "running":
        return jsonify({"status": "already_running"})
    from module_03_game_finder import load_schedule
    schedule = load_schedule(team_id)
    games_map = {g["game_id"]: g for g in schedule.get("games", [])}
    def _fetch_all():
        results = {}
        for gid in game_ids:
            game = games_map.get(gid)
            if not game:
                results[gid] = {"error": "not_in_schedule"}
                continue
            _tasks[task_id]["message"] = f"Processing {gid} ({game_ids.index(gid)+1}/{len(game_ids)})..."
            from module_02_pzkosz_connector import fetch_game
            from module_01_video_source import search_game_video
            from module_03_game_finder import update_game_status
            pzkosz_data = fetch_game(gid, game["pzkosz_url"], force_refresh=force)
            yt_data = search_game_video(gid, game.get("home_team",""), game.get("away_team",""), game.get("date",""), force_refresh=force)
            update_game_status(team_id, gid, {"pzkosz_fetched": "error" not in pzkosz_data, "youtube_id": yt_data.get("video_id")})
            results[gid] = {"pzkosz_ok": "error" not in pzkosz_data, "youtube_id": yt_data.get("video_id")}
        return results
    _run_in_thread(task_id, _fetch_all)
    return jsonify({"status": "started", "task_id": task_id, "game_count": len(game_ids)})

@app.route("/api/task/<task_id>")
def api_task_status(task_id: str):
    task = _tasks.get(task_id, {"status": "not_found"})
    return jsonify({"status": task.get("status"), "message": task.get("message"), "has_result": task.get("result") is not None})

@app.route("/api/game/<game_id>")
def api_game_data(game_id: str):
    from module_02_pzkosz_connector import load_game
    from module_01_video_source import load_video_cache
    pzkosz  = load_game(game_id)
    youtube = load_video_cache(game_id)
    if not pzkosz:
        return jsonify({"error": "not_fetched"}), 404
    return jsonify({
        "game_id": game_id,
        "home_team": pzkosz.get("home_team"), "away_team": pzkosz.get("away_team"),
        "score_home": pzkosz.get("score_home"), "score_away": pzkosz.get("score_away"),
        "date": pzkosz.get("date"),
        "quarter_scores_home": pzkosz.get("quarter_scores_home", []),
        "quarter_scores_away": pzkosz.get("quarter_scores_away", []),
        "roster_home": pzkosz.get("roster_home", []), "roster_away": pzkosz.get("roster_away", []),
        "stats_home": pzkosz.get("stats_home", []),  "stats_away": pzkosz.get("stats_away", []),
        "sync_anchor_count":   len(pzkosz.get("sync_anchors", [])),
        "pbp_event_count":     len(pzkosz.get("play_by_play", [])),
        "substitution_count":  len(pzkosz.get("substitutions", [])),
        "timeout_count":       len(pzkosz.get("timeouts", [])),
        "sync_anchors_sample": pzkosz.get("sync_anchors", [])[:10],
        "youtube": youtube,
    })

@app.route("/api/game/<game_id>/pbp")
def api_game_pbp(game_id: str):
    from module_02_pzkosz_connector import load_game
    pzkosz = load_game(game_id)
    if not pzkosz:
        return jsonify({"error": "not_fetched"}), 404
    quarter = request.args.get("quarter", type=int)
    events = pzkosz.get("play_by_play", [])
    if quarter:
        events = [e for e in events if e.get("quarter") == quarter]
    return jsonify({"game_id": game_id, "events": events, "total": len(events)})

@app.route("/sync/<game_id>")
def sync_viewer(game_id: str):
    return render_template("sync.html", game_id=game_id)

@app.route("/data/frames/<video_id>/<filename>")
def serve_frame(video_id: str, filename: str):
    frames_dir = BASE_DIR / "data" / "frames" / video_id
    return send_from_directory(str(frames_dir), filename)


# ── Sync API ──────────────────────────────────────────────────────────────────

@app.route("/api/sync/<game_id>/run", methods=["POST"])
def api_sync_run(game_id: str):
    from module_02_pzkosz_connector import load_game
    from module_01_video_source    import load_video_cache
    from module_04_sync            import run_sync
    body     = request.get_json(force=True, silent=True) or {}
    force    = body.get("force", False)
    game     = load_game(game_id)
    yt       = load_video_cache(game_id) or {}
    video_id = yt.get("video_id")
    if not game:    return jsonify({"error": "game_not_fetched"}), 400
    if not video_id: return jsonify({"error": "no_video_id"}), 400
    task_id = f"sync_{game_id}"
    if _tasks.get(task_id, {}).get("status") == "running":
        return jsonify({"task_id": task_id, "status": "already_running"})
    anchors = game.get("sync_anchors", [])
    def _run():
        def _cb(phase, pct, msg):
            _tasks[task_id] = {"status":"running","message":msg,"phase":phase,"progress":round(pct,3),"result":None}
        try:
            cal = run_sync(game_id, video_id, anchors, force=force, progress_cb=_cb)
            _tasks[task_id] = {"status":"done" if cal else "error",
                "message":f"Done — RMS={cal['rms_error_s']:.1f}s" if cal else "Sync failed",
                "phase":"done" if cal else "error","progress":1.0,"result":cal}
        except Exception as e:
            import traceback
            _tasks[task_id] = {"status":"error","message":str(e),"phase":"error","progress":0.0,"result":None,"traceback":traceback.format_exc()}
    _tasks[task_id] = {"status":"running","message":"Starting...","phase":"init","progress":0.0,"result":None}
    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"task_id": task_id, "status": "started"})

@app.route("/api/sync/<game_id>/status")
def api_sync_status(game_id: str):
    from module_01_video_source import load_video_cache
    from module_04_sync         import segment_sync_status
    yt       = load_video_cache(game_id) or {}
    video_id = yt.get("video_id")
    status   = segment_sync_status(game_id, video_id)
    task     = _tasks.get(f"sync_{game_id}", {})
    if task.get("status") == "running":
        status.update({"running":True,"progress":task.get("progress",0),"phase":task.get("phase",""),"message":task.get("message","")})
    return jsonify(status)

@app.route("/api/sync/<game_id>/calibration")
def api_sync_calibration(game_id: str):
    from module_04_sync import load_segment_map
    cal = load_segment_map(game_id)
    if not cal: return jsonify({"error": "not_calibrated"}), 404
    return jsonify(cal)

@app.route("/api/sync/<game_id>/pbp_with_ts")
def api_sync_pbp_with_ts(game_id: str):
    import re as _re
    from module_02_pzkosz_connector import load_game
    from module_04_sync import load_segment_map, lookup_video_ts
    game = load_game(game_id)
    seg  = load_segment_map(game_id)
    if not game: return jsonify({"error": "not_fetched"}), 404
    events = list(game.get("play_by_play", []))
    if seg:
        for e in events:
            q   = e.get("quarter")
            clk = e.get("game_clock", "")
            if not q or not clk:
                continue
            m = _re.match(r"(\d{1,2}):(\d{2})", clk)
            if not m:
                continue
            rem = int(m.group(1)) * 60 + int(m.group(2))
            vts = lookup_video_ts(seg, q, rem)
            if vts is not None:
                e["video_ts_s"] = vts
    return jsonify({"game_id":game_id,"home_team":game.get("home_team"),"away_team":game.get("away_team"),
        "score_home":game.get("score_home"),"score_away":game.get("score_away"),
        "calibrated":seg is not None,"segments":seg is not None,"events":events})

@app.route("/api/sync/<game_id>/frames")
def api_sync_frames(game_id: str):
    from module_01_video_source import load_video_cache
    yt       = load_video_cache(game_id) or {}
    video_id = yt.get("video_id")
    if not video_id: return jsonify({"frames": [], "video_id": None})
    fd = BASE_DIR / "data" / "frames" / video_id
    frames = []
    if fd.exists():
        for f in sorted(fd.glob("*.jpg")):
            try:
                ts = float(f.stem)
                frames.append({"filename": f.name, "ts_s": ts, "url": f"/data/frames/{video_id}/{f.name}"})
            except ValueError:
                pass
    return jsonify({"video_id": video_id, "frames": frames})


# ── Sync probe frame ──────────────────────────────────────────────────────────

@app.route("/api/tools_check")
def api_tools_check():
    from module_06_video_loader import check_tools
    from module_04_sync import check_ocr_backend
    result = check_tools()
    try:
        result['ocr'] = check_ocr_backend()
    except Exception as e:
        result['ocr'] = {'loaded': False, 'error': str(e), 'gpu': None, 'backend': None}
    return jsonify(result)


@app.route("/api/ocr_status")
def api_ocr_status():
    """
    Lightweight OCR status endpoint — never triggers a model load.
    Returns cached state from module-level globals plus a fast GPU probe.
    Safe to poll at any time without side effects.
    """
    from module_04_sync import check_ocr_backend, _ocr_backend, _ocr_on_gpu, _ocr_warmup_ms
    if _ocr_backend is None:
        # Not loaded yet — return GPU probe only, no lazy load
        from module_04_sync import _detect_paddle_gpu
        gpu = _detect_paddle_gpu()
        return jsonify({
            'loaded':        False,
            'backend':       None,
            'gpu':           None,
            'warmup_ms':     None,
            'cuda_compiled': gpu['cuda_compiled'],
            'gpu_count':     gpu['gpu_count'],
            'gpu_name':      gpu['gpu_name'],
        })
    try:
        return jsonify(check_ocr_backend())
    except Exception as e:
        return jsonify({'loaded': False, 'error': str(e), 'gpu': None, 'backend': None})

@app.route("/api/ocr_reset", methods=["POST"])
def api_ocr_reset():
    """
    Force-reinitialise the PaddleOCR engine in the running Flask process.
    Use this when you see the InvalidArgument / var_list mismatch error —
    it clears the corrupted GPU predictor without restarting the server.
    """
    try:
        from module_04_sync import _reset_ocr
        _reset_ocr()
        return jsonify({"status": "ok",
                        "message": "OCR engine cleared — will reinitialise on next sync run"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500
def api_probe_frame(game_id: str):
    from module_01_video_source import load_video_cache
    from module_02_pzkosz_connector import load_game
    yt       = load_video_cache(game_id) or {}
    video_id = yt.get("video_id")
    if not video_id: return jsonify({"error": "no video for this game"}), 400
    body    = request.json or {}
    ts_s    = float(body.get("ts_s", 0))
    task_id = f"probe_{game_id}_{ts_s}"
    _tasks[task_id] = {"status": "running", "message": "Probing frame…", "result": None}
    def _run():
        from module_04_sync import probe_timestamp
        from module_06_video_loader import get_stream_url
        try:
            stream_url = get_stream_url(video_id)
            if not stream_url:
                _tasks[task_id] = {"status": "error", "message": "Could not get stream URL", "result": None}
                return
            game      = load_game(game_id) or {}
            home_team = game.get("home_team")
            result    = probe_timestamp(stream_url, ts_s, video_id, home_team=home_team)
            _tasks[task_id] = {"status": "done", "message": "Done", "result": result or {}}
        except Exception as e:
            _tasks[task_id] = {"status": "error", "message": str(e), "result": None}
    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"task_id": task_id, "status": "started"})

@app.route("/api/sync/<game_id>/probe_frame/result")
def api_probe_frame_result(game_id: str):
    from module_01_video_source import load_video_cache
    yt       = load_video_cache(game_id) or {}
    video_id = yt.get("video_id")
    ts_s     = request.args.get("ts_s", type=float)
    task_id  = f"probe_{game_id}_{ts_s}"
    task     = _tasks.get(task_id, {"status": "not_found"})

    if task.get("status") == "not_found":
        return jsonify({"status": "not_found"})

    if task.get("status") == "running":
        return jsonify({"status": "running", "message": task.get("message", "")})

    if task.get("status") == "error":
        return jsonify({"status": "done", "result": {
            "status": "error", "error": task.get("message", "Unknown error"),
            "frame_url": None,
        }})

    # Build result dict from probe_timestamp output
    raw = task.get("result") or {}
    fp  = raw.get("frame_path")
    frame_url = None
    if fp:
        frame_url = '/' + str(fp).replace('\\', '/')

    clock_found = raw.get("remaining_s") is not None
    rem   = raw.get("remaining_s")
    clk   = raw.get("clock_str")
    conf  = raw.get("conf", 0.0)
    qtr   = raw.get("quarter")
    s_hm  = raw.get("score_home")
    s_aw  = raw.get("score_away")

    det_status = "ok" if clock_found else ("frame_only" if frame_url else "no_detection")

    return jsonify({"status": "done", "result": {
        "status":        det_status,
        "frame_url":     frame_url,
        "ts_s":          raw.get("video_ts_s", ts_s),
        "clock_str":     clk,
        "remaining_s":   rem,
        "quarter":       qtr,
        "score_home":    s_hm,
        "score_away":    s_aw,
        "conf":          conf,
        "overlay_texts": ([{"text": clk, "conf": conf, "nx": 0, "ny": 0, "nw": 0, "nh": 0}]
                          if clock_found and clk else []),
        "overlay_bbox":  None,
        "overlay_conf":  conf if clock_found else None,
        "strip":         "scoreboard zone",
        "all_rects":     [],
        "img_w":         None,
        "img_h":         None,
        "clock_pos":     None,
        "error":         None,
    }})


# ── Pipeline diagnostic ───────────────────────────────────────────────────────

@app.route("/api/sync/<game_id>/probe_pipeline", methods=["POST"])
def api_probe_pipeline(game_id: str):
    """
    Run the 7-layer pipeline diagnostic and return results.
    Tests every layer independently so you can see exactly where the
    chain breaks (e.g. VCB download OK but ffmpeg fails, or OCR works
    on stream frames but not on VCB frames).

    Optional body: { "ts_s": 1200.0 }  — override probe timestamp
    """
    from module_01_video_source    import load_video_cache
    from module_02_pzkosz_connector import load_game
    yt       = load_video_cache(game_id) or {}
    video_id = yt.get("video_id")
    if not video_id:
        return jsonify({"error": "no video for this game"}), 400

    body      = request.json or {}
    ts_s      = body.get("ts_s")          # None → auto-detect from 20% of duration
    game      = load_game(game_id) or {}
    home_team = game.get("home_team")

    task_id = f"pipeline_{game_id}"
    if _tasks.get(task_id, {}).get("status") == "running":
        return jsonify({"status": "already_running", "task_id": task_id})

    _tasks[task_id] = {"status": "running", "message": "Running pipeline diagnostic…",
                       "result": None}

    def _run():
        try:
            from module_04_sync import probe_pipeline
            result = probe_pipeline(video_id, home_team=home_team,
                                    ts_s=float(ts_s) if ts_s is not None else None)
            _tasks[task_id] = {"status": "done", "message": "Done", "result": result}
        except Exception as e:
            import traceback
            _tasks[task_id] = {"status": "error", "message": str(e),
                                "result": {"error": str(e),
                                           "traceback": traceback.format_exc()}}

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"status": "started", "task_id": task_id})


@app.route("/api/sync/<game_id>/probe_pipeline/result")
def api_probe_pipeline_result(game_id: str):
    task_id = f"pipeline_{game_id}"
    task    = _tasks.get(task_id, {"status": "not_found"})
    if task["status"] == "running":
        return jsonify({"status": "running", "message": task.get("message", "")})
    if task["status"] == "not_found":
        return jsonify({"status": "not_found"})
    return jsonify({"status": task["status"], "result": task.get("result")})

@app.route("/api/sync/<game_id>/frame_meta/<ts_s>")
def api_frame_meta(game_id: str, ts_s: str):
    ts_s_f = float(ts_s)
    from module_01_video_source import load_video_cache
    from common import load_json, CACHE_DIR
    yt       = load_video_cache(game_id) or {}
    video_id = yt.get("video_id")
    if not video_id: return jsonify({"error": "no video"}), 404
    cache = load_json(CACHE_DIR / f"sync_{video_id}_frame_meta.json") or {}
    meta  = cache.get(f"{ts_s_f:.1f}")
    if not meta: return jsonify({"error": "not found"}), 404
    return jsonify(meta)


# ── Overlay Detection Lab ─────────────────────────────────────────────────────

@app.route("/overlay")
@app.route("/overlay/<game_id>")
def overlay_lab(game_id: str = None):
    return render_template("overlay.html", game_id=game_id or "")

@app.route("/api/overlay/frames/<game_id>")
def api_overlay_frames(game_id: str):
    from module_01_video_source import load_video_cache
    yt       = load_video_cache(game_id) or {}
    video_id = yt.get("video_id")
    if not video_id: return jsonify({"frames": [], "video_id": None})
    fd = BASE_DIR / "data" / "frames" / video_id
    frames = []
    if fd.exists():
        for f in sorted(fd.glob("*.jpg")):
            try:
                ts = float(f.stem)
                frames.append({"filename": f.name, "ts_s": ts, "url": f"/data/frames/{video_id}/{f.name}"})
            except ValueError:
                pass
    return jsonify({"video_id": video_id, "frames": frames})

@app.route("/api/overlay/extract_frame/<video_id>/<ts_s>")
def api_overlay_extract_frame(video_id: str, ts_s: str):
    import traceback as _tb
    try:
        ts_s = float(ts_s)
        from module_06_video_loader import get_stream_url, extract_frame, frame_path
        fp = frame_path(video_id, ts_s)
        if not (fp.exists() and fp.stat().st_size > 2000):
            url = get_stream_url(video_id)
            if not url:
                return jsonify({"error": "Could not get stream URL — check yt-dlp and video ID"}), 500
            fp = extract_frame(url, ts_s, video_id)
        if not fp:
            return jsonify({"error": f"Frame extraction failed at t={ts_s:.1f}s"}), 500
        return jsonify({"url": f"/data/frames/{video_id}/{fp.name}", "ts_s": ts_s, "video_id": video_id})
    except Exception as e:
        tb = _tb.format_exc().splitlines()
        print("[extract_frame ERROR]", "\n".join(tb))
        return jsonify({"error": str(e), "traceback": tb}), 500

@app.route("/api/overlay/frames_by_vid/<video_id>")
def api_overlay_frames_by_vid(video_id: str):
    """Return cached frames for a video_id directly (no game needed)."""
    try:
        from module_06_video_loader import list_cached_frames
        frames = list_cached_frames(video_id)
        return jsonify({"video_id": video_id, "frames": frames})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/overlay/hough_debug/<video_id>/<ts_s>", methods=["POST"])
def api_overlay_hough_debug(video_id: str, ts_s: str):
    import traceback as _tb
    try:
        ts_s = float(ts_s)
        import cv2
        from module_06_video_loader import frame_path
        from module_05_overlay_detection import get_hough_debug
        fp = frame_path(video_id, ts_s)
        if not fp.exists():
            return jsonify({"error": f"Frame not found at t={ts_s}s — extract it first"}), 404
        img = cv2.imread(str(fp))
        if img is None:
            return jsonify({"error": f"cv2.imread returned None for {fp}"}), 500
        p = request.json or {}
        result = get_hough_debug(img,
            canny_lo    = int(p.get("canny_lo",    30)),
            canny_hi    = int(p.get("canny_hi",    90)),
            hough_thresh= int(p.get("hough_thresh", 40)),
            min_line_pct= float(p.get("min_line_pct", 0.06)),
            max_gap     = int(p.get("max_gap",     15)),
        )
        return jsonify(result)
    except Exception as e:
        tb = _tb.format_exc().splitlines()
        print("[hough_debug ERROR]", "\n".join(tb))
        return jsonify({
            "error": str(e),
            "traceback": tb   # full traceback — visible in UI and server log
        }), 500

@app.route("/api/overlay/scan", methods=["POST"])
def api_overlay_scan():
    body     = request.json or {}
    video_id = body.get("video_id", "").strip()
    if not video_id: return jsonify({"error": "video_id required"}), 400
    task_id     = f"overlay_{video_id}"
    cancel_flag = [False]
    _overlay_cancel[task_id] = cancel_flag
    _overlay_tasks[task_id]  = {"status":"running","progress":0,"message":"Starting…","result":None}
    skip    = int(body.get("skip_frames", 30))
    conf    = float(body.get("conf_threshold", 0.30))
    hparams = body.get("hough_params", {})
    def _progress(pct, msg):
        _overlay_tasks[task_id]["progress"] = round(pct, 1)
        _overlay_tasks[task_id]["message"]  = msg
    def _run():
        from module_05_overlay_detection import scan_video_overlays, get_stream_url
        try:
            url = get_stream_url(video_id)
            if not url:
                _overlay_tasks[task_id] = {"status":"error","message":"Could not get stream URL","progress":0,"result":None}
                return
            result = scan_video_overlays(video_id, url, skip_frames=skip, conf_threshold=conf,
                hough_params=hparams, progress_cb=_progress, cancel_flag=cancel_flag)
            _overlay_tasks[task_id] = {"status":"done","progress":100,"message":"Complete","result":result}
        except Exception as e:
            import traceback
            _overlay_tasks[task_id] = {"status":"error","message":str(e),"progress":0,"result":None,"tb":traceback.format_exc()}
    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"status": "started", "task_id": task_id})

@app.route("/api/overlay/scan_status/<task_id>")
def api_overlay_scan_status(task_id: str):
    t = _overlay_tasks.get(task_id)
    if not t: return jsonify({"status": "not_found"}), 404
    return jsonify(t)

@app.route("/api/overlay/scan_cancel/<task_id>", methods=["POST"])
def api_overlay_scan_cancel(task_id: str):
    flag = _overlay_cancel.get(task_id)
    if flag: flag[0] = True
    return jsonify({"status": "cancelling"})

@app.route("/api/overlay/timeline/<video_id>")
def api_overlay_timeline(video_id: str):
    from module_05_overlay_detection import load_timeline
    t = load_timeline(video_id)
    if not t: return jsonify({"error": "no timeline"}), 404
    return jsonify(t)


# ── Scoreboard Zone Editor ────────────────────────────────────────────────────

@app.route("/api/scoreboard_zones/<team_slug>", methods=["GET"])
def api_zones_get(team_slug: str):
    """Return saved scoreboard zones for a home team slug."""
    f = BASE_DIR / "data" / "cache" / f"scoreboard_zones_{team_slug}.json"
    if not f.exists():
        return jsonify({"error": "no zones saved", "team_slug": team_slug}), 404
    import json as _json
    return jsonify(_json.loads(f.read_text()))


@app.route("/api/scoreboard_zones/<team_slug>", methods=["POST"])
def api_zones_save(team_slug: str):
    """Save scoreboard zones for a home team slug.
    Payload: { team_name, zones: { time: {nbbox:[nx,ny,nw,nh]}|null, score:..., quarter:... } }
    """
    import json as _json
    from datetime import datetime
    body  = request.json or {}
    zones = body.get("zones", {})
    for k in ("time", "score", "quarter"):
        z = zones.get(k)
        if z is not None:
            nb = z.get("nbbox")
            if not (isinstance(nb, list) and len(nb) == 4 and
                    all(isinstance(v, (int, float)) for v in nb)):
                return jsonify({"error": f"Invalid nbbox for zone '{k}'"}), 400
    data = {
        "team_slug": team_slug,
        "team_name": body.get("team_name", team_slug),
        "zones":     zones,
        "updated":   datetime.utcnow().isoformat(),
    }
    f = BASE_DIR / "data" / "cache" / f"scoreboard_zones_{team_slug}.json"
    f.write_text(_json.dumps(data, indent=2))
    return jsonify({"status": "saved", "team_slug": team_slug,
                    "zone_count": sum(1 for v in zones.values() if v)})


@app.route("/api/scoreboard_zones", methods=["GET"])
def api_zones_list():
    """List all saved zone configs (one per home team)."""
    import json as _json
    results = []
    for f in (BASE_DIR / "data" / "cache").glob("scoreboard_zones_*.json"):
        try:
            d = _json.loads(f.read_text())
            results.append({
                "team_slug":  d.get("team_slug"),
                "team_name":  d.get("team_name"),
                "zone_count": sum(1 for v in d.get("zones", {}).values() if v),
                "updated":    d.get("updated"),
            })
        except Exception:
            pass
    return jsonify({"zones": results})


# ── Segment Sync Routes ───────────────────────────────────────────────────────

@app.route("/api/sync/<game_id>/segments")
def api_segments_get(game_id: str):
    """Return the saved segment map for a game."""
    from module_04_sync import load_segment_map
    seg = load_segment_map(game_id)
    if not seg:
        return jsonify({"error": "not_built"}), 404
    return jsonify(seg)


@app.route("/api/sync/<game_id>/run_segments", methods=["POST"])
def api_run_segments(game_id: str):
    """Start the fast segment sync in a background thread."""
    from module_01_video_source import load_video_cache
    yt       = load_video_cache(game_id) or {}
    video_id = yt.get("video_id")
    if not video_id:
        return jsonify({"error": "no video for this game"}), 400

    body             = request.json or {}
    force            = body.get("force", False)
    scan_step        = float(body.get("scan_step", 15))
    delta_s          = float(body.get("delta_s", 5))
    workers          = int(body.get("workers", 8))
    live_zone_probes = int(body.get("live_zone_probes", 15))
    use_pbp_anchors  = bool(body.get("use_pbp_anchors", True))
    force_p1         = bool(body.get("force_phase1", False))
    force_p2         = bool(body.get("force_phase2", False))
    chunk_duration_s = float(body.get("chunk_duration_s", 60.0))
    download_workers = int(body.get("download_workers", 4))
    # ocr_quality: "720" | "480" | "360" | None (→ default 720p video-only)
    ocr_res          = body.get("ocr_quality", "720")
    task_id          = f"segsync_{game_id}"

    if _tasks.get(task_id, {}).get("status") == "running":
        return jsonify({"status": "already_running", "task_id": task_id})

    _tasks[task_id] = {"status": "running", "message": "Starting…",
                       "phase": "init", "progress": 0.0, "result": None,
                       "log": [], "scan_step": scan_step, "workers": workers}

    def _run():
        try:
            from module_04_sync import run_segment_sync, ZonesNotConfiguredError
            from module_06_video_loader import (OCR_CHUNK_QUALITY,
                                                OCR_CHUNK_QUALITY_720,
                                                OCR_CHUNK_QUALITY_480,
                                                OCR_CHUNK_QUALITY_360)
            _quality_map = {"720": OCR_CHUNK_QUALITY_720,
                            "480": OCR_CHUNK_QUALITY_480,
                            "360": OCR_CHUNK_QUALITY_360}
            ocr_quality = _quality_map.get(str(ocr_res), OCR_CHUNK_QUALITY_720)

            def _cb(phase, pct, msg, extra=None):
                update = {"phase": phase, "progress": round(pct, 3),
                          "message": msg, "status": "running",
                          "alive_at": __import__('time').time()}
                if extra:
                    update.update({
                        'frames_done':   extra.get('frames_done'),
                        'frames_total':  extra.get('frames_total'),
                        'quarter':       extra.get('quarter'),
                        'quarter_total': extra.get('quarter_total'),
                        'elapsed_s':     extra.get('elapsed_s'),
                        'eta_s':         extra.get('eta_s'),
                        'fps':           extra.get('fps'),
                    })
                    if extra.get('last_clocks'):
                        update['last_clocks'] = extra['last_clocks']
                # Log ALL phases, not just phase3
                if msg:
                    log = list(_tasks[task_id].get('log', []))
                    log.append(f"[{phase}] {msg}")
                    if len(log) > 60:
                        log = log[-60:]
                    update['log'] = log
                _tasks[task_id].update(update)
            result = run_segment_sync(game_id, video_id,
                                      force=force,
                                      force_phase1=force_p1,
                                      force_phase2=force_p2,
                                      scan_step=scan_step,
                                      delta_s=delta_s,
                                      workers=workers,
                                      live_zone_probes=live_zone_probes,
                                      use_pbp_anchors=use_pbp_anchors,
                                      chunk_duration_s=chunk_duration_s,
                                      download_workers=download_workers,
                                      ocr_quality=ocr_quality,
                                      progress_cb=_cb)
            if result:
                s = result["stats"]
                _tasks[task_id].update({
                    "status": "done", "phase": "done", "progress": 1.0,
                    "message": (f"Done — {s['total_segments']} segments · "
                                f"{s['total_stops']} stops · {s['elapsed_s']}s"),
                    "result": result,
                })
            else:
                _tasks[task_id].update({"status": "error", "phase": "error",
                                        "message": "Sync failed", "progress": 0.0})
        except ZonesNotConfiguredError as e:
            # Not a crash — a workflow prompt: user needs to draw zones first
            _tasks[task_id].update({
                "status":    "zones_required",
                "phase":     "zones_required",
                "progress":  0.0,
                "message":   f"No zones configured for '{e.home_team}'",
                "home_team": e.home_team,
                "zone_file": e.zone_file,
                "redirect":  e.redirect,   # 'zone_detection_tab'
            })
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            print(f"[SegSync] ERROR: {tb}")
            _tasks[task_id].update({
                "status": "error", "message": str(e),
                "phase": "error", "progress": 0.0,
                "log": list(_tasks[task_id].get('log', [])) + [f"✗ ERROR: {str(e)}", tb],
                "traceback": tb,
            })

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"status": "started", "task_id": task_id})


@app.route("/api/sync/<game_id>/segments_status")
def api_segments_status(game_id: str):
    """Poll segment sync status (for UI progress bar)."""
    from module_01_video_source import load_video_cache
    from module_04_sync import segment_sync_status
    yt       = load_video_cache(game_id) or {}
    video_id = yt.get("video_id")
    status   = segment_sync_status(game_id, video_id)
    task     = _tasks.get(f"segsync_{game_id}", {})
    if task.get("status") == "running":
        status.update({
            "running":       True,
            "progress":      task.get("progress", 0),
            "phase":         task.get("phase", ""),
            "message":       task.get("message", ""),
            "log":           task.get("log", [])[-20:],
            "frames_done":   task.get("frames_done"),
            "frames_total":  task.get("frames_total"),
            "quarter":       task.get("quarter"),
            "quarter_total": task.get("quarter_total"),
            "elapsed_s":     task.get("elapsed_s"),
            "eta_s":         task.get("eta_s"),
            "fps":           task.get("fps"),
            "alive_at":      task.get("alive_at"),
            "scan_step":     task.get("scan_step", 10),
            "workers":       task.get("workers", 8),
            "last_clocks":   task.get("last_clocks", []),
        })
    elif task.get("status") in ("done", "error", "zones_required"):
        status["last_run"] = {
            "status":  task["status"],
            "message": task.get("message", ""),
            "log":     task.get("log", []),
            "scan_step": task.get("scan_step", 10),
            "workers":   task.get("workers", 8),
        }
    elif task.get("status") == "zones_required":
        # Workflow prompt — not an error, surfaces to UI as a navigation cue
        status.update({
            "zones_required": True,
            "home_team":      task.get("home_team"),
            "zone_file":      task.get("zone_file"),
            "redirect":       task.get("redirect"),
            "message":        task.get("message", ""),
        })
    elif task.get("status") in ("done", "error"):
        status["last_run"] = {"status": task["status"],
                              "message": task.get("message", "")}
    return jsonify(status)


@app.route("/api/sync/<game_id>/pbp_mapped")
def api_pbp_mapped(game_id: str):
    """Return PBP events with video_ts_s resolved from the segment map."""
    import re as _re
    from module_02_pzkosz_connector import load_game
    from module_04_sync import load_segment_map, lookup_video_ts
    game = load_game(game_id)
    seg  = load_segment_map(game_id)
    if not game:
        return jsonify({"error": "not_fetched"}), 404
    events = list(game.get("play_by_play", []))
    mapped = 0
    if seg:
        for e in events:
            q   = e.get("quarter")
            clk = e.get("game_clock", "")
            if not q or not clk:
                continue
            m = _re.match(r"(\d{1,2}):(\d{2})", clk)
            if not m:
                continue
            rem = int(m.group(1)) * 60 + int(m.group(2))
            vts = lookup_video_ts(seg, q, rem)
            if vts is not None:
                e["video_ts_s"] = vts
                mapped += 1
    return jsonify({
        "game_id":    game_id,
        "home_team":  game.get("home_team"),
        "away_team":  game.get("away_team"),
        "score_home": game.get("score_home"),
        "score_away": game.get("score_away"),
        "has_segments": seg is not None,
        "mapped_count": mapped,
        "total_events": len(events),
        "events": events,
    })


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Basketball Analytics — Dev Interface")
    print(f"Data dir: {BASE_DIR / 'data'}")
    print("Open http://localhost:5000")
    app.run(debug=True, port=5000, use_reloader=False)
