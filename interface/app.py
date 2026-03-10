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

from flask import Flask, jsonify, render_template, request, redirect, url_for

app = Flask(__name__)

# Track running background tasks
_tasks: dict[str, dict] = {}


def _run_in_thread(task_id: str, fn, *args, **kwargs):
    _tasks[task_id] = {"status": "running", "message": "Starting...", "result": None}

    def wrapper():
        try:
            result = fn(*args, **kwargs)
            _tasks[task_id] = {"status": "done", "message": "Completed", "result": result}
        except Exception as e:
            _tasks[task_id] = {"status": "error", "message": str(e), "result": None}

    threading.Thread(target=wrapper, daemon=True).start()


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/teams")
def api_teams():
    """List all teams that have a cached schedule."""
    from module_03_game_finder import list_cached_teams
    return jsonify(list_cached_teams())


@app.route("/api/schedule/<team_id>")
def api_schedule(team_id: str):
    from module_03_game_finder import load_schedule
    return jsonify(load_schedule(team_id))


@app.route("/api/fetch_schedule", methods=["POST"])
def api_fetch_schedule():
    """
    Body: { team_id, league_id, team_slug, force }
    team_slug is extracted from the PZKosz terminarz URL if not supplied directly.
    """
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
    _run_in_thread(task_id, fetch_team_schedule, team_id, league_id, team_slug,
                   force_refresh=force)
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
        yt_data = search_game_video(game_id,
                                    game.get("home_team", ""),
                                    game.get("away_team", ""),
                                    game.get("date", ""),
                                    force_refresh=force)
        update_game_status(team_id, game_id, {
            "pzkosz_fetched": "error" not in pzkosz_data,
            "youtube_id": yt_data.get("video_id"),
        })
        return {"pzkosz": pzkosz_data, "youtube": yt_data}

    _run_in_thread(task_id, _fetch_both)
    return jsonify({"status": "started", "task_id": task_id})


@app.route("/api/fetch_games_batch", methods=["POST"])
def api_fetch_games_batch():
    body = request.json or {}
    team_id  = body.get("team_id", "")
    game_ids = body.get("game_ids", [])
    force    = body.get("force", False)

    task_id = f"batch_{team_id}"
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
            yt_data = search_game_video(gid, game.get("home_team", ""),
                                         game.get("away_team", ""),
                                         game.get("date", ""), force_refresh=force)
            update_game_status(team_id, gid, {
                "pzkosz_fetched": "error" not in pzkosz_data,
                "youtube_id": yt_data.get("video_id"),
            })
            results[gid] = {"pzkosz_ok": "error" not in pzkosz_data,
                            "youtube_id": yt_data.get("video_id")}
        return results

    _run_in_thread(task_id, _fetch_all)
    return jsonify({"status": "started", "task_id": task_id, "game_count": len(game_ids)})


@app.route("/api/task/<task_id>")
def api_task_status(task_id: str):
    task = _tasks.get(task_id, {"status": "not_found"})
    return jsonify({
        "status": task.get("status"),
        "message": task.get("message"),
        "has_result": task.get("result") is not None,
    })


@app.route("/api/game/<game_id>")
def api_game_data(game_id: str):
    from module_02_pzkosz_connector import load_game
    from module_01_video_source import load_video_cache

    pzkosz = load_game(game_id)
    youtube = load_video_cache(game_id)

    if not pzkosz:
        return jsonify({"error": "not_fetched"}), 404

    return jsonify({
        "game_id": game_id,
        "home_team": pzkosz.get("home_team"),
        "away_team": pzkosz.get("away_team"),
        "score_home": pzkosz.get("score_home"),
        "score_away": pzkosz.get("score_away"),
        "date": pzkosz.get("date"),
        "quarter_scores_home": pzkosz.get("quarter_scores_home", []),
        "quarter_scores_away": pzkosz.get("quarter_scores_away", []),
        "roster_home": pzkosz.get("roster_home", []),
        "roster_away": pzkosz.get("roster_away", []),
        "stats_home": pzkosz.get("stats_home", []),
        "stats_away": pzkosz.get("stats_away", []),
        "sync_anchor_count": len(pzkosz.get("sync_anchors", [])),
        "pbp_event_count": len(pzkosz.get("play_by_play", [])),
        "substitution_count": len(pzkosz.get("substitutions", [])),
        "timeout_count": len(pzkosz.get("timeouts", [])),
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


# ── Serve extracted frame images ──────────────────────────────────────────────

@app.route("/data/frames/<video_id>/<filename>")
def serve_frame(video_id: str, filename: str):
    from flask import send_from_directory
    frames_dir = BASE_DIR / "data" / "frames" / video_id
    return send_from_directory(str(frames_dir), filename)


# ── Sync API ──────────────────────────────────────────────────────────────────

@app.route("/api/sync/<game_id>/run", methods=["POST"])
def api_sync_run(game_id: str):
    """Start (or resume) the sync pipeline for a game."""
    from module_02_pzkosz_connector import load_game
    from module_01_video_source    import load_video_cache
    from module_04_sync            import run_sync

    body     = request.get_json(force=True, silent=True) or {}
    force    = body.get("force", False)
    game     = load_game(game_id)
    yt       = load_video_cache(game_id) or {}
    video_id = yt.get("video_id")

    if not game:
        return jsonify({"error": "game_not_fetched"}), 400
    if not video_id:
        return jsonify({"error": "no_video_id — set video manually first"}), 400

    task_id = f"sync_{game_id}"

    # Don't start duplicate run
    existing = _tasks.get(task_id, {})
    if existing.get("status") == "running":
        return jsonify({"task_id": task_id, "status": "already_running"})

    anchors = game.get("sync_anchors", [])

    def _run():
        def _cb(phase, pct, msg):
            _tasks[task_id] = {
                "status":   "running",
                "message":  msg,
                "phase":    phase,
                "progress": round(pct, 3),
                "result":   None,
            }
        try:
            cal = run_sync(game_id, video_id, anchors,
                           force=force, progress_cb=_cb)
            _tasks[task_id] = {
                "status":   "done" if cal else "error",
                "message":  f"Done — RMS={cal['rms_error_s']:.1f}s" if cal else "Sync failed",
                "phase":    "done" if cal else "error",
                "progress": 1.0,
                "result":   cal,
            }
        except Exception as e:
            import traceback
            _tasks[task_id] = {
                "status": "error", "message": str(e),
                "phase": "error", "progress": 0.0,
                "result": None, "traceback": traceback.format_exc(),
            }

    _tasks[task_id] = {"status": "running", "message": "Starting...",
                       "phase": "init", "progress": 0.0, "result": None}
    import threading
    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"task_id": task_id, "status": "started"})


@app.route("/api/sync/<game_id>/status")
def api_sync_status(game_id: str):
    from module_01_video_source import load_video_cache
    from module_04_sync         import sync_status
    yt       = load_video_cache(game_id) or {}
    video_id = yt.get("video_id")
    # Include running task progress if available
    status = sync_status(game_id, video_id)
    task   = _tasks.get(f"sync_{game_id}", {})
    if task.get("status") == "running":
        status["running"]  = True
        status["progress"] = task.get("progress", 0)
        status["phase"]    = task.get("phase", "")
        status["message"]  = task.get("message", "")
    return jsonify(status)


@app.route("/api/sync/<game_id>/calibration")
def api_sync_calibration(game_id: str):
    from module_04_sync import load_calibration
    cal = load_calibration(game_id)
    if not cal:
        return jsonify({"error": "not_calibrated"}), 404
    return jsonify(cal)


@app.route("/api/sync/<game_id>/pbp_with_ts")
def api_sync_pbp_with_ts(game_id: str):
    """Full PBP with video timestamps attached for the sync viewer."""
    from module_02_pzkosz_connector import load_game
    from module_04_sync import load_calibration, game_elapsed_to_video_ts
    game = load_game(game_id)
    cal  = load_calibration(game_id)
    if not game:
        return jsonify({"error": "not_fetched"}), 404
    events = list(game.get("play_by_play", []))
    if cal:
        for e in events:
            ela = e.get("game_elapsed_s")
            if ela is not None:
                e["video_ts_s"] = game_elapsed_to_video_ts(ela, cal)
    return jsonify({
        "game_id":        game_id,
        "home_team":      game.get("home_team"),
        "away_team":      game.get("away_team"),
        "score_home":     game.get("score_home"),
        "score_away":     game.get("score_away"),
        "calibrated":     cal is not None,
        "rms_error_s":    cal.get("rms_error_s") if cal else None,
        "game_start_vts": cal.get("game_start_vts") if cal else None,
        "events":         events,
    })


@app.route("/api/sync/<game_id>/frames")
def api_sync_frames(game_id: str):
    """List sampled frames for the frame viewer."""
    from module_01_video_source import load_video_cache
    yt       = load_video_cache(game_id) or {}
    video_id = yt.get("video_id")
    if not video_id:
        return jsonify({"frames": [], "video_id": None})
    fd = BASE_DIR / "data" / "frames" / video_id
    frames = []
    if fd.exists():
        for f in sorted(fd.glob("*.jpg")):
            try:
                ts = float(f.stem)
                frames.append({"filename": f.name, "ts_s": ts,
                               "url": f"/data/frames/{video_id}/{f.name}"})
            except ValueError:
                pass
    return jsonify({"video_id": video_id, "frames": frames})


@app.route("/api/sync/<game_id>/live_frame")
def api_sync_live_frame(game_id: str):
    """
    GET /api/sync/<game_id>/live_frame?ts=<video_seconds>
    Returns game state + nearest sampled frame for a given video timestamp.
    """
    from module_01_video_source import load_video_cache
    from module_04_sync import load_calibration, video_ts_to_game_state

    video_ts_s = request.args.get("ts", type=float)
    if video_ts_s is None:
        return jsonify({"error": "ts parameter required"}), 400

    yt       = load_video_cache(game_id) or {}
    video_id = yt.get("video_id")
    cal      = load_calibration(game_id)

    if not cal:
        return jsonify({"error": "not_calibrated", "video_id": video_id}), 404

    state = video_ts_to_game_state(float(video_ts_s), cal) or {}

    # Find nearest sampled frame on disk
    nearest_frame = None
    fd = BASE_DIR / "data" / "frames" / (video_id or "")
    if video_id and fd.exists():
        best_diff = float("inf")
        for f in fd.glob("*.jpg"):
            try:
                fts = float(f.stem)
                diff = abs(fts - video_ts_s)
                if diff < best_diff:
                    best_diff = diff
                    nearest_frame = {
                        "url":    f"/data/frames/{video_id}/{f.name}",
                        "ts_s":   fts,
                        "diff_s": round(diff, 1),
                    }
            except ValueError:
                pass

    return jsonify({
        "video_id":      video_id,
        "video_ts_s":    round(float(video_ts_s), 1),
        "game_state":    state,
        "nearest_frame": nearest_frame,
    })


if __name__ == "__main__":
    print("Basketball Analytics — Dev Interface")
    print(f"Data dir: {BASE_DIR / 'data'}")
    print("Open http://localhost:5000")
    app.run(debug=True, port=5000, use_reloader=False)
