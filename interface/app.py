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

# ── Global JSON error handler (prevents HTML 500 pages breaking JS r.json()) ──
@app.errorhandler(Exception)
def handle_exception(e):
    import traceback
    from flask import jsonify as _jsonify
    code = getattr(e, 'code', 500)
    return _jsonify({"error": str(e), "type": type(e).__name__,
                     "trace": traceback.format_exc().splitlines()[-5:]}), code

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
    from module_04_sync         import sync_status
    yt       = load_video_cache(game_id) or {}
    video_id = yt.get("video_id")
    status   = sync_status(game_id, video_id)
    task     = _tasks.get(f"sync_{game_id}", {})
    if task.get("status") == "running":
        status.update({"running":True,"progress":task.get("progress",0),"phase":task.get("phase",""),"message":task.get("message","")})
    return jsonify(status)

@app.route("/api/sync/<game_id>/calibration")
def api_sync_calibration(game_id: str):
    from module_04_sync import load_calibration
    cal = load_calibration(game_id)
    if not cal: return jsonify({"error": "not_calibrated"}), 404
    return jsonify(cal)

@app.route("/api/sync/<game_id>/pbp_with_ts")
def api_sync_pbp_with_ts(game_id: str):
    from module_02_pzkosz_connector import load_game
    from module_04_sync import load_calibration, game_elapsed_to_video_ts
    game = load_game(game_id)
    cal  = load_calibration(game_id)
    if not game: return jsonify({"error": "not_fetched"}), 404
    events = list(game.get("play_by_play", []))
    if cal:
        for e in events:
            ela = e.get("game_elapsed_s")
            if ela is not None:
                e["video_ts_s"] = game_elapsed_to_video_ts(ela, cal)
    return jsonify({"game_id":game_id,"home_team":game.get("home_team"),"away_team":game.get("away_team"),
        "score_home":game.get("score_home"),"score_away":game.get("score_away"),
        "calibrated":cal is not None,"rms_error_s":cal.get("rms_error_s") if cal else None,
        "game_start_vts":cal.get("game_start_vts") if cal else None,"events":events})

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
    from module_04_sync import check_tools
    return jsonify(check_tools())

@app.route("/api/sync/<game_id>/probe_frame", methods=["POST"])
def api_probe_frame(game_id: str):
    from module_01_video_source import load_video_cache
    yt       = load_video_cache(game_id) or {}
    video_id = yt.get("video_id")
    if not video_id: return jsonify({"error": "no video for this game"}), 400
    body    = request.json or {}
    ts_s    = float(body.get("ts_s", 0))
    task_id = f"probe_{game_id}_{ts_s}"
    _tasks[task_id] = {"status": "running", "message": "Probing frame…", "result": None}
    def _run():
        from module_04_sync import probe_frame_test
        try:
            result = probe_frame_test(video_id, ts_s)
            _tasks[task_id] = {"status": "done", "message": "Done", "result": result}
        except Exception as e:
            _tasks[task_id] = {"status": "error", "message": str(e), "result": None}
    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"task_id": task_id, "status": "started"})

@app.route("/api/sync/<game_id>/probe_frame/result")
def api_probe_frame_result(game_id: str):
    from module_01_video_source import load_video_cache
    yt       = load_video_cache(game_id) or {}
    video_id = yt.get("video_id")
    ts_s    = request.args.get("ts_s", type=float)
    task_id = f"probe_{game_id}_{ts_s}"
    task    = _tasks.get(task_id, {"status": "not_found"})
    if task.get("status") == "done" and task.get("result"):
        result = task["result"]
        fp = result.get("frame_path")
        frame_url = None
        if fp and video_id:
            frame_url = f"/data/frames/{video_id}/{Path(fp).name}"
        return jsonify({
            "status":        "done",
            "detection":     result.get("status"),
            "frame_url":     frame_url,
            "clock_str":     result.get("clock_str"),
            "remaining_s":   result.get("remaining_s"),
            "overlay_bbox":  result.get("overlay_bbox"),
            "overlay_texts": result.get("overlay_texts", []),
            "overlay_conf":  result.get("overlay_conf"),
            "all_rects":     result.get("all_rects", []),
            "img_w":         result.get("img_w"),
            "img_h":         result.get("img_h"),
            "clock_pos":     result.get("clock_pos"),
            "strip":         result.get("strip"),
            "error":         result.get("error"),
        })
    return jsonify({"status": task.get("status"), "message": task.get("message","")})

@app.route("/api/sync/<game_id>/frame_meta/<float:ts_s>")
def api_frame_meta(game_id: str, ts_s: float):
    from module_01_video_source import load_video_cache
    from module_04_sync import load_frame_meta
    yt       = load_video_cache(game_id) or {}
    video_id = yt.get("video_id")
    if not video_id: return jsonify({"error": "no video"}), 404
    meta = load_frame_meta(video_id, ts_s)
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

@app.route("/api/overlay/extract_frame/<video_id>/<float:ts_s>")
def api_overlay_extract_frame(video_id: str, ts_s: float):
    try:
        from module_04_sync import get_stream_url, extract_frame, frame_path
        fp = frame_path(video_id, ts_s)
        if not (fp.exists() and fp.stat().st_size > 2000):
            url = get_stream_url(video_id)
            if not url:
                return jsonify({"error": "Could not get stream URL — yt-dlp may have failed or video is private"}), 500
            fp = extract_frame(url, ts_s, video_id)
        if not fp:
            return jsonify({"error": "Frame extraction failed — ffmpeg could not decode frame at this timestamp"}), 500
        return jsonify({"url": f"/data/frames/{video_id}/{fp.name}", "ts_s": ts_s, "video_id": video_id})
    except ImportError as e:
        return jsonify({"error": f"Module import failed: {e}"}), 500
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "detail": traceback.format_exc().splitlines()[-3:]}), 500

@app.route("/api/overlay/hough_debug/<video_id>/<float:ts_s>", methods=["POST"])
def api_overlay_hough_debug(video_id: str, ts_s: float):
    import cv2
    from module_04_sync import frame_path
    from module_05_overlay_detection import get_hough_debug
    fp = frame_path(video_id, ts_s)
    if not fp.exists(): return jsonify({"error": "Frame not found — extract it first"}), 404
    img = cv2.imread(str(fp))
    if img is None: return jsonify({"error": "Could not read frame file"}), 500
    p = request.json or {}
    result = get_hough_debug(img,
        canny_lo    = int(p.get("canny_lo",    30)),
        canny_hi    = int(p.get("canny_hi",    90)),
        hough_thresh= int(p.get("hough_thresh", 40)),
        min_line_pct= float(p.get("min_line_pct", 0.06)),
        max_gap     = int(p.get("max_gap",     15)),
    )
    return jsonify(result)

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


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Basketball Analytics — Dev Interface")
    print(f"Data dir: {BASE_DIR / 'data'}")
    print("Open http://localhost:5000")
    app.run(debug=True, port=5000, use_reloader=False)
