"""
Module 01 — Video Source
Finds YouTube VODs for 2LM games by scanning the PZKosz channel directly.

STRATEGY:
  1. Fetch all videos from the PZKosz channel using yt-dlp --flat-playlist
     One call, returns titles + dates for the most recent ~80 videos.
  2. For each game: find videos where keywords from BOTH teams appear in title
  3. Among matches, pick the one with upload_date closest to game_date
  4. Channel list cached for 24h. Per-game result cached permanently.

TEAM KEYWORDS:
  Short distinctive strings that actually appear in PZKosz video titles.
  Both home AND away keywords must appear for a title match.
  Matching is case-insensitive and diacritic-insensitive.
"""

import json
import re
import subprocess
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Channel search URL — already scoped to PZKosz, returns matching videos directly
CHANNEL_HANDLE     = "PolskiZwi%C4%85zekKoszyk%C3%B3wki"
CHANNEL_SEARCH_URL = "https://www.youtube.com/@{handle}/search?query={query}"
# Fallback full-channel scan (streams + videos)
CHANNEL_URL_STREAMS = "https://www.youtube.com/channel/UCj-sXPVq7Em29FlFQ2_P3Ig/streams"
CHANNEL_URL_VIDEOS  = "https://www.youtube.com/channel/UCj-sXPVq7Em29FlFQ2_P3Ig/videos"
CHANNEL_CACHE_FILE = CACHE_DIR / "pzkosz_channel_videos.json"
CHANNEL_CACHE_MAX_AGE_HOURS = 24
MAX_DATE_DIFF_DAYS = 3


def _ytdlp_cmd() -> list:
    """
    Return the command list to invoke yt-dlp on this system.
    On Windows + conda, yt-dlp.exe sits next to python.exe, not in PATH.
    Falls back to 'python -m yt_dlp' which always works if pip-installed.
    """
    py = Path(sys.executable)
    candidates = [
        py.parent / "yt-dlp.exe",
        py.parent / "yt-dlp",
        py.parent / "Scripts" / "yt-dlp.exe",
        py.parent / "Scripts" / "yt-dlp",
    ]
    for c in candidates:
        if c.exists():
            print(f"[Module 01] yt-dlp: {c}")
            return [str(c)]
    print("[Module 01] yt-dlp binary not found — using python -m yt_dlp")
    return [sys.executable, "-m", "yt_dlp"]


# ─── team keyword table ───────────────────────────────────────────────────────
# ALL listed keywords must appear in the video title for that team to match.
# Use the shortest unique identifier possible.

TEAM_KW = {
    "GMS Polaris KKS Tarnowskie Góry":  ["polaris"],
    "MKS II Dąbrowa Górnicza":           ["dabrowa"],
    "TAURON GTK II Gliwice":             ["gliwice"],
    "MKKS Rybnik":                       ["rybnik"],
    "KKS Zagłębie Sosnowiec":            ["zaglebie"],
    "BS Polonia Bytom":                  ["bytom"],
    "AZS AWF Miners Katowice":           ["miners"],
    "ZKS Stal Stalowa Wola":             ["stalowa"],
    "TS Wisła Kraków":                   ["wisla"],
    "KS Cracovia 1906":                  ["cracovia"],
    "AZS Jarosław":                      ["jaroslaw"],
    "UJK Kielce":                        ["kielce"],
    "AZS AGH Kraków":                    ["agh"],
    "pempaVita Resovia Rzeszów":         ["resovia"],
    "Basket Hills Bielsko-Biała":        ["bielsko"],
    "Niedźwiadki Przemyśl":             ["przemysl"],
}


def _strip(text: str) -> str:
    """
    Lowercase + remove ALL diacritics for fuzzy matching.
    Handles two cases:
      1. Combining diacritics (a,e,o,z,c,n,s via NFKD decomposition)
      2. Stroke letters (l,o,d,t) that do NOT decompose under NFKD
    Without the stroke fix, 'Jaroslaw' != stripped('Jaroslaw') because
    NFKD leaves 'l' as 'l' intact.
    """
    # Step 1: handle stroke letters that NFKD won't decompose
    stroke_map = str.maketrans("\u0142\u0141\u00f8\u00d8\u00f0\u00d0\u00fe\u00de",
                                "lLoOdDtT")
    text = text.lower().translate(stroke_map)
    # Step 2: NFKD strips combining diacritics (a,e,o,s,z,c,n etc)
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _keywords_for(team_name: str) -> list:
    """
    Look up keywords for a team name.
    Tries exact/partial match against TEAM_KW table.
    Falls back to extracting significant words from the name.
    """
    t = _strip(team_name)
    for full, kws in TEAM_KW.items():
        if t in _strip(full) or _strip(full) in t:
            return kws
    # Fallback: take first word longer than 4 chars, skip common prefixes
    skip = {"azs", "kks", "mks", "zks", "uks", "ujk", "gms", "tauron",
            "polaris", "basket", "hills", "iii", "ii", "ts", "ks", "bs"}
    for word in team_name.split():
        w = _strip(word)
        if len(w) > 4 and w not in skip:
            return [w]
    return [_strip(team_name.split()[0])]


# ─── channel video list ───────────────────────────────────────────────────────

def _ytdlp_flat(url: str, max_results: int = 20, timeout: int = 60) -> list:
    """Run yt-dlp --flat-playlist on any URL, return list of entries."""
    cmd = _ytdlp_cmd() + [
        "--no-warnings", "--flat-playlist",
        "--playlist-end", str(max_results),
        "-J", url,
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            print(f"[Module 01] yt-dlp error: {r.stderr[:200]}")
            return []
        data = json.loads(r.stdout)
        return [e for e in (data.get("entries") or [])
                if e and e.get("id") and not str(e.get("id","")).startswith("PL")]
    except subprocess.TimeoutExpired:
        print("[Module 01] yt-dlp timeout")
        return []
    except Exception as e:
        print(f"[Module 01] yt-dlp error: {e}")
        return []


def _search_channel(query: str, max_results: int = 20) -> list:
    """
    Search within the PZKosz YouTube channel using the channel search URL.
    This is what you get when you type in the search box on their channel page.
    Already scoped to PZKosz — no filtering needed.
    """
    import urllib.parse
    encoded = urllib.parse.quote(query)
    url = f"https://www.youtube.com/@{CHANNEL_HANDLE}/search?query={encoded}"
    print(f"[Module 01] Channel search: '{query}'")
    entries = _ytdlp_flat(url, max_results=max_results)
    print(f"[Module 01]   → {len(entries)} results")
    return entries


def _fetch_channel_videos(max_videos: int = 60) -> list:
    """
    Fallback: fetch from /streams and /videos tabs directly.
    Used only when building a full channel cache (CLI 'channel' command).
    """
    streams = _ytdlp_flat(CHANNEL_URL_STREAMS, max_results=max_videos, timeout=120)
    videos  = _ytdlp_flat(CHANNEL_URL_VIDEOS,  max_results=max_videos, timeout=120)
    seen, combined = set(), []
    for e in streams + videos:
        if e.get("id") not in seen:
            seen.add(e["id"])
            combined.append(e)
    print(f"[Module 01] Channel tabs: {len(combined)} unique ({len(streams)} streams + {len(videos)} videos)")
    return combined



def _load_channel_cache() -> list:
    if not CHANNEL_CACHE_FILE.exists():
        return []
    try:
        with open(CHANNEL_CACHE_FILE, "r", encoding="utf-8") as f:
            cached = json.load(f)
        age_h = (datetime.now() - datetime.fromisoformat(cached["fetched_at"])).total_seconds() / 3600
        if age_h < CHANNEL_CACHE_MAX_AGE_HOURS:
            videos = cached.get("videos", [])
            print(f"[Module 01] Channel cache: {len(videos)} videos (age {age_h:.1f}h)")
            return videos
        print(f"[Module 01] Channel cache stale ({age_h:.1f}h) — will refresh")
    except Exception:
        pass
    return []


def _save_channel_cache(videos: list):
    with open(CHANNEL_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump({"fetched_at": datetime.now().isoformat(), "videos": videos},
                  f, ensure_ascii=False, indent=2)


def get_channel_videos(force_refresh: bool = False) -> list:
    """Return PZKosz channel video list, refreshing cache if needed."""
    if not force_refresh:
        cached = _load_channel_cache()
        if cached:
            return cached
    videos = _fetch_channel_videos()
    if videos:
        _save_channel_cache(videos)
    return videos


# ─── matching ─────────────────────────────────────────────────────────────────

def _parse_upload_date(upload_date: str):
    try:
        return datetime.strptime(upload_date, "%Y%m%d")
    except Exception:
        return None


def _parse_game_date(game_date: str):
    for fmt in ("%d.%m.%Y %H:%M", "%d.%m.%Y", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(game_date.strip()[:16], fmt)
        except Exception:
            pass
    return None


def find_video_for_game(home_team: str, away_team: str,
                        game_date: str, videos: list) -> dict | None:
    """
    Find the best matching video for a game from a list of channel search results.

    Step 1: title must contain ALL keywords for home team AND all for away team
    Step 2: for each title match, get upload_date (fetch individually if missing)
    Step 3: pick the candidate with upload_date closest to game_date
    """
    home_kws = _keywords_for(home_team)
    away_kws = _keywords_for(away_team)
    game_dt  = _parse_game_date(game_date) if game_date else None

    print(f"[Module 01] Keywords: home={home_kws}  away={away_kws}")

    candidates = []
    for v in videos:
        title = _strip(v.get("title") or "")
        if not title:
            continue
        home_ok = all(k in title for k in home_kws)
        away_ok = all(k in title for k in away_kws)
        if not (home_ok and away_ok):
            continue

        # upload_date is often missing from channel-search flat entries
        # fetch the individual video page to get it
        upload_date = v.get("upload_date") or ""
        if not upload_date and v.get("id"):
            info = get_video_info(v["id"])
            upload_date = info.get("upload_date", "")
            v = {**v, "upload_date": upload_date,
                 "duration": v.get("duration") or info.get("duration_s")}

        upload_dt = _parse_upload_date(upload_date)
        diff = abs((game_dt - upload_dt).days) if (game_dt and upload_dt) else 999
        print(f"[Module 01]   Match: '{v.get('title')}' | uploaded={upload_date} | Δ{diff}d")

        # Hard reject: title matches but date is too far → wrong season / wrong game
        if game_dt and upload_dt and diff > MAX_DATE_DIFF_DAYS:
            print(f"[Module 01]     ↳ rejected (>{MAX_DATE_DIFF_DAYS}d apart)")
            continue

        candidates.append({**v, "date_diff_days": diff})

    if not candidates:
        print("[Module 01]   No title matches within date window")
        return None

    candidates.sort(key=lambda x: x["date_diff_days"])
    best = candidates[0]
    best["date_warning"] = False  # already filtered to <= MAX_DATE_DIFF_DAYS
    return best


# ─── public API ───────────────────────────────────────────────────────────────

def search_game_video(game_id: str, home_team: str, away_team: str,
                      game_date: str, force_refresh: bool = False) -> dict:
    """
    Find the YouTube VOD for a game using PZKosz channel search.

    Strategy:
      1. Build a short search query from team keywords  e.g. "polaris agh"
      2. Search https://www.youtube.com/@PolskiZwiązekKoszykówki/search?query=polaris+agh
         → results already scoped to PZKosz channel, no filtering needed
      3. Score each result: title must contain BOTH team keywords
      4. Pick closest upload_date to game_date
      5. Try reversed query if first attempt finds nothing
    """
    cache_file = CACHE_DIR / f"youtube_{game_id}.json"

    if cache_file.exists() and not force_refresh:
        with open(cache_file, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("video_id"):
            print(f"[Module 01] Cache hit {game_id}: {cached['video_id']}")
            return cached
        return cached

    print(f"\n[Module 01] Searching: {home_team} vs {away_team} ({game_date})")

    home_kws = _keywords_for(home_team)
    away_kws = _keywords_for(away_team)
    h = home_kws[0]
    a = away_kws[0]

    # Try two query orders — PZKosz sometimes puts away team first in title
    queries = [f"{h} {a}", f"{a} {h}"]
    all_entries = []
    seen_ids = set()

    for q in queries:
        for e in _search_channel(q, max_results=20):
            if e.get("id") not in seen_ids:
                seen_ids.add(e["id"])
                all_entries.append(e)

    match = find_video_for_game(home_team, away_team, game_date, all_entries)

    if match:
        vid_id = match.get("id") or ""
        result = {
            "game_id":        game_id,
            "searched_at":    datetime.now().isoformat(),
            "home_team":      home_team,
            "away_team":      away_team,
            "game_date":      game_date,
            "video_id":       vid_id,
            "video_url":      f"https://www.youtube.com/watch?v={vid_id}",
            "title":          match.get("title", ""),
            "duration_s":     match.get("duration"),
            "published_at":   match.get("upload_date", ""),
            "date_diff_days": match["date_diff_days"],
            "date_warning":   match["date_warning"],
            "match_reason":   "channel_search+title+date",
        }
        flag = " ⚠ DATE FAR" if result["date_warning"] else ""
        print(f"[Module 01] Found: '{result['title']}' ({vid_id}) Δ{result['date_diff_days']}d{flag}")
    else:
        result = _not_found(game_id, home_team, away_team, game_date, "no_title_match")
        print(f"[Module 01] No match found for game {game_id}")

    _cache(cache_file, result)
    return result


def set_video_manually(game_id: str, video_id: str,
                       home_team: str = "", away_team: str = "",
                       game_date: str = "") -> dict:
    """Manually assign a video ID. Use when auto-search fails."""
    print(f"[Module 01] Manual assign: game {game_id} → {video_id}")
    info = get_video_info(video_id)
    result = {
        "game_id":        game_id,
        "searched_at":    datetime.now().isoformat(),
        "manual":         True,
        "home_team":      home_team,
        "away_team":      away_team,
        "game_date":      game_date,
        "video_id":       video_id,
        "video_url":      f"https://www.youtube.com/watch?v={video_id}",
        "title":          info.get("title", ""),
        "duration_s":     info.get("duration_s"),
        "published_at":   info.get("upload_date", ""),
        "date_diff_days": 0,
        "date_warning":   False,
        "match_reason":   "manual",
    }
    _cache(CACHE_DIR / f"youtube_{game_id}.json", result)
    return result


def get_video_info(video_id: str) -> dict:
    """Fetch metadata for a specific video ID."""
    cache_file = CACHE_DIR / f"yt_info_{video_id}.json"
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)
    cmd = _ytdlp_cmd() + ["--no-warnings", "--skip-download", "-J",
           f"https://www.youtube.com/watch?v={video_id}"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            d = json.loads(r.stdout)
            result = {
                "video_id":   video_id,
                "title":      d.get("title", ""),
                "duration_s": d.get("duration"),
                "upload_date":d.get("upload_date", ""),
                "description":(d.get("description") or "")[:500],
                "thumbnail":  d.get("thumbnail", ""),
            }
            _cache(cache_file, result)
            return result
    except Exception as e:
        print(f"[Module 01] get_video_info error: {e}")
    return {"video_id": video_id, "error": "fetch_failed"}


def get_stream_url(video_id: str, quality: str = "best[height<=720]") -> str | None:
    """Get direct stream URL for OpenCV. Not cached — expires."""
    cmd = _ytdlp_cmd() + ["--no-warnings", "-g", "-f", quality,
           f"https://www.youtube.com/watch?v={video_id}"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip().split("\n")[0]
    except Exception as e:
        print(f"[Module 01] stream URL error: {e}")
    return None


def load_video_cache(game_id: str) -> dict | None:
    f = CACHE_DIR / f"youtube_{game_id}.json"
    if f.exists():
        with open(f, "r", encoding="utf-8") as fp:
            return json.load(fp)
    return None


def _not_found(game_id, home, away, date, reason):
    return {
        "game_id": game_id, "searched_at": datetime.now().isoformat(),
        "home_team": home, "away_team": away, "game_date": date,
        "video_id": None, "match_reason": reason,
    }


def _cache(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Module 01 — Video Source")
    sub = p.add_subparsers(dest="cmd")

    s = sub.add_parser("search", help="Auto-find video for a game")
    s.add_argument("game_id"); s.add_argument("--home", required=True)
    s.add_argument("--away", required=True); s.add_argument("--date", default="")
    s.add_argument("--force", action="store_true")

    s = sub.add_parser("manual", help="Manually assign a video ID")
    s.add_argument("game_id"); s.add_argument("video_id")
    s.add_argument("--home", default=""); s.add_argument("--away", default="")
    s.add_argument("--date", default="")

    s = sub.add_parser("channel", help="Search or browse channel videos")
    s.add_argument("--force", action="store_true", help="Bypass cache")
    s.add_argument("--search", default="", help="Search channel for this query e.g. --search 'polaris agh'")
    s.add_argument("--filter", default="", help="Filter cached results by title substring")
    s.add_argument("--dump", action="store_true", help="Dump raw fields of first result")

    s = sub.add_parser("info", help="Get metadata for a video ID")
    s.add_argument("video_id")

    args = p.parse_args()

    if args.cmd == "search":
        r = search_game_video(args.game_id, args.home, args.away, args.date, args.force)
        print(json.dumps(r, ensure_ascii=False, indent=2))

    elif args.cmd == "manual":
        r = set_video_manually(args.game_id, args.video_id, args.home, args.away, args.date)
        print(json.dumps(r, ensure_ascii=False, indent=2))

    elif args.cmd == "channel":
        if args.search:
            # Use channel search URL directly — same as typing in YouTube search box
            entries = _search_channel(args.search, max_results=30)
        else:
            entries = get_channel_videos(force_refresh=args.force)

        if getattr(args, 'dump', False) and entries:
            print("=== RAW FIELDS OF FIRST ENTRY ===")
            for k, v in sorted(entries[0].items()):
                print(f"  {k:30s} = {repr(v)[:120]}")
            print()

        if args.filter:
            f2 = _strip(args.filter)
            entries = [v for v in entries if f2 in _strip(v.get("title") or "")]

        for v in entries:
            dur = f"{int(v.get('duration') or 0)//60}min" if v.get("duration") else "?min"
            title = v.get("title") or "?"
            print(f"  {v.get('upload_date','?')}  [{dur:>7}]  {v.get('id')}  {title}")
        print(f"\n{len(entries)} results")

    elif args.cmd == "info":
        print(json.dumps(get_video_info(args.video_id), ensure_ascii=False, indent=2))

    else:
        p.print_help()
