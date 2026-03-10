"""
Module 02 — PZKosz Connector
Fetches per-game data from PZKosz ESOR system using Playwright + Edge.
Parses: rosters, play-by-play, substitutions, timeouts, per-quarter scores.
Caches permanently — never re-fetches after first successful pull.

Game URL pattern:
  rozgrywki.pzkosz.pl/mecz/{game_id}/{slug}.html

Output: data/cache/pzkosz_{game_id}.json
"""

import json
import re
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ─── Clock helpers ───────────────────────────────────────────────────────────

def clock_to_seconds(clock_str: str, quarter: int) -> float:
    """
    Convert PZKosz clock string to game-elapsed seconds.
    Format: "MM:SS:CC" (centiseconds in last minute) or "MM:SS:00"
    Quarter 1 starts at 0s elapsed, Q2 at 600s, etc.
    """
    clock_str = clock_str.strip()
    parts = clock_str.split(":")
    try:
        if len(parts) == 3:
            minutes = int(parts[0])
            seconds = int(parts[1])
            centiseconds = int(parts[2])
        elif len(parts) == 2:
            minutes = int(parts[0])
            seconds = int(parts[1])
            centiseconds = 0
        else:
            return 0.0
    except ValueError:
        return 0.0

    remaining = minutes * 60 + seconds + centiseconds / 100
    quarter_start = (quarter - 1) * 600  # each quarter = 10 min = 600s
    elapsed = quarter_start + (600 - remaining)
    return round(elapsed, 2)


# ─── Event parsing ────────────────────────────────────────────────────────────

def _parse_event_text(text: str) -> dict:
    """
    Parse a PZKosz play-by-play event string.
    Examples:
      "33, Y. Fomichov, celny z wyskoku za 2"
      "73, B. Leśniak, celny rzut wolny 1z2"
      "11, R. Chorab, zmiana - zejście"
      "8, F. Maciejewski, zmiana - wejście"
      "start meczu"
      "przerwa na żądanie"
    """
    if not text or not text.strip():
        return {"type": "empty"}

    text = text.strip()

    # Check for numbered player events: "NUMBER, Name, action"
    m = re.match(r"^(\d+),\s*(.+?),\s*(.+)$", text)
    if m:
        jersey = int(m.group(1))
        player_name = m.group(2).strip()
        action_raw = m.group(3).strip()
        event = _classify_action(action_raw)
        event["jersey"] = jersey
        event["player_name"] = player_name
        event["raw"] = text
        return event

    # Non-player events
    lower = text.lower()
    if "start meczu" in lower or "start części gry" in lower:
        return {"type": "period_start", "raw": text}
    if "koniec" in lower or "zakończ" in lower:
        return {"type": "period_end", "raw": text}
    if "przerwa" in lower or "timeout" in lower or "czas" in lower:
        return {"type": "timeout", "raw": text}
    if "rzut sędziowski" in lower:
        return {"type": "jump_ball", "raw": text}

    return {"type": "other", "raw": text}


def _classify_action(action: str) -> dict:
    """Classify a player action string into a structured event type."""
    a = action.lower()

    # Substitutions
    if "zmiana - zejście" in a:
        return {"type": "sub_out"}
    if "zmiana - wejście" in a:
        return {"type": "sub_in"}

    # Shots — made
    if "celny" in a:
        made = True
        if "rzut wolny" in a:
            # "celny rzut wolny 1z2" → ft_made, ft_num / ft_total
            m = re.search(r"(\d+)z(\d+)", a)
            shot_num, shot_total = (int(m.group(1)), int(m.group(2))) if m else (None, None)
            return {"type": "ft_made", "made": True, "ft_num": shot_num, "ft_total": shot_total}
        if "za 3" in a or "trójka" in a:
            return {"type": "shot_made", "made": True, "points": 3,
                    "shot_subtype": _shot_subtype(a)}
        if "wsad" in a:
            return {"type": "shot_made", "made": True, "points": 2, "shot_subtype": "dunk"}
        if "lay-up" in a:
            return {"type": "shot_made", "made": True, "points": 2, "shot_subtype": "layup"}
        # Default 2pt
        return {"type": "shot_made", "made": True, "points": 2, "shot_subtype": _shot_subtype(a)}

    # Shots — missed
    if "niecelny" in a:
        if "rzut wolny" in a:
            m = re.search(r"(\d+)z(\d+)", a)
            shot_num, shot_total = (int(m.group(1)), int(m.group(2))) if m else (None, None)
            return {"type": "ft_missed", "made": False, "ft_num": shot_num, "ft_total": shot_total}
        pts = 3 if ("za 3" in a or "trójka" in a) else 2
        return {"type": "shot_missed", "made": False, "points": pts, "shot_subtype": _shot_subtype(a)}

    # Rebounds
    if "zbiórka" in a:
        reb_type = "defensive" if "obroni" in a else ("offensive" if "ataku" in a else "unknown")
        return {"type": "rebound", "rebound_type": reb_type}

    # Assists
    if "asysta" in a:
        return {"type": "assist"}

    # Turnovers
    if "strata" in a:
        return {"type": "turnover", "turnover_detail": action}

    # Steals
    if "przechwy" in a:
        return {"type": "steal"}

    # Blocks
    if "blok" in a:
        return {"type": "block"}

    # Fouls
    if "faul" in a or "błąd" in a:
        return {"type": "foul"}

    # Jump ball
    if "rzut sędziowski" in a:
        won = "wygrany" in a
        return {"type": "jump_ball_player", "won": won}

    return {"type": "other_player_action", "raw_action": action}


def _shot_subtype(action_lower: str) -> str:
    if "wyskoku" in action_lower:
        return "jump_shot"
    if "lay-up" in action_lower:
        return "layup"
    if "wsad" in action_lower:
        return "dunk"
    if "zakręt" in action_lower or "hook" in action_lower:
        return "hook"
    return "other"


# ─── Main parser ─────────────────────────────────────────────────────────────

def parse_game_html(html: str, game_id: str) -> dict:
    """Parse the full PZKosz game HTML into structured data."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")

    result = {
        "game_id": game_id,
        "parsed_at": datetime.now().isoformat(),
        "home_team": "",
        "away_team": "",
        "score_home": None,
        "score_away": None,
        "quarter_scores_home": [],
        "quarter_scores_away": [],
        "date": "",
        "roster_home": [],
        "roster_away": [],
        "stats_home": [],
        "stats_away": [],
        "play_by_play": [],
        "substitutions": [],
        "timeouts": [],
        "sync_anchors": [],
    }

    # ── Teams & scores ────────────────────────────────────────────────────────
    _parse_header(soup, result)

    # ── Rosters + per-player stats from stats table ──────────────────────────
    _parse_rosters(soup, result)
    _parse_player_stats(soup, result)

    # ── Play-by-play ──────────────────────────────────────────────────────────
    _parse_play_by_play(soup, result)

    # ── Build sync anchors from scored events ─────────────────────────────────
    _build_sync_anchors(result)

    return result


def _parse_header(soup, result: dict):
    """Extract team names, final score, quarter scores, date."""

    # ── team names from match-header h1 tags ────────────────────────────────
    match_header = soup.find("section", id="match-header")
    if match_header:
        # team1 / team2 divs each have an h1
        t1 = match_header.find("div", class_=lambda c: c and "team1" in c.split())
        t2 = match_header.find("div", class_=lambda c: c and "team2" in c.split())
        if t1 and t2:
            result["home_team"] = t1.find("h1").get_text(strip=True) if t1.find("h1") else ""
            result["away_team"] = t2.find("h1").get_text(strip=True) if t2.find("h1") else ""

    # fallback: page title
    title = soup.find("title")
    if title and not result["home_team"]:
        t = title.get_text()
        m = re.search(r"Mecz:\s*(.+?)\s+-\s+(.+?)\s+-\s+\d{2}", t)
        if m:
            result["home_team"] = m.group(1).strip()
            result["away_team"] = m.group(2).strip()

    # ── final score from div.result > h1.rorange / h1.rblack ────────────────
    result_div = soup.find("div", class_="result")
    if result_div:
        h1_home = result_div.find("h1", class_="rorange")
        h1_away = result_div.find("h1", class_="rblack")
        try:
            result["score_home"] = int(h1_home.get_text(strip=True)) if h1_home else None
            result["score_away"] = int(h1_away.get_text(strip=True)) if h1_away else None
        except ValueError:
            pass

    # ── quarter scores from div.kwarta.rorange / div.kwarta.rblack ──────────
    # They sit inside the same div.result, two rows of 4 divs each
    parts_row = result_div.find("div", class_="parts") if result_div else None
    if parts_row:
        rows = parts_row.find_all("div", class_="row")
        if len(rows) >= 2:
            try:
                result["quarter_scores_home"] = [
                    int(d.get_text(strip=True))
                    for d in rows[0].find_all("div", class_="kwarta") if d.get_text(strip=True).isdigit()
                ]
                result["quarter_scores_away"] = [
                    int(d.get_text(strip=True))
                    for d in rows[1].find_all("div", class_="kwarta") if d.get_text(strip=True).isdigit()
                ]
            except (ValueError, IndexError):
                pass

    # ── date from page title ─────────────────────────────────────────────────
    if title:
        m = re.search(r"(\d{2}\.\d{2}\.\d{4})", title.get_text())
        if m:
            result["date"] = m.group(1)


def _parse_rosters(soup, result: dict):
    """
    Extract rosters from the two team stat blocks.

    Page structure: two <div class="col-md-12 table-stats"> blocks, one per team.
    Each block contains:
      - div.section-title > h1 > a  (team name + URL with team_id)
      - one or more stat tables with tr.c rows (player rows)

    The home team block uses a splitTableContainer (3 tables for horizontal
    scroll) plus a splitTableContainerFull (the complete table).
    The away team block uses a single table with id="table-sort-2".

    We find both blocks, read the team name from each, then extract players
    from the LAST table in each block (complete data, no duplicates).
    """
    # Find the two team stat blocks
    stat_blocks = soup.find_all("div", class_=lambda c: c and "table-stats" in c.split())

    if len(stat_blocks) < 2:
        # Fallback: use splitTableContainerFull for home, table-sort-2 for away
        _parse_rosters_fallback(soup, result)
        return

    for i, block in enumerate(stat_blocks[:2]):
        # Team name from section-title
        team_name = ""
        title_div = block.find("div", class_="section-title")
        if title_div:
            a = title_div.find("a")
            if a:
                team_name = a.get_text(strip=True)

        # Get all stat tables in this block, use the last one (most complete)
        tables = block.find_all("table", class_=lambda c: c and "stattype" in c and "mecz" in c)
        if not tables:
            continue

        # Prefer splitTableContainerFull table for home, or just take last table
        full_container = block.find("div", class_="splitTableContainerFull")
        if full_container:
            table = full_container.find("table")
        else:
            table = tables[-1]

        if not table:
            continue

        players = _extract_players_from_table(table)

        if i == 0:
            result["roster_home"] = players
            if team_name and not result["home_team"]:
                result["home_team"] = team_name
        else:
            result["roster_away"] = players
            if team_name and not result["away_team"]:
                result["away_team"] = team_name



def _parse_player_stats(soup, result: dict):
    """
    Extract per-player box score stats from the full stat tables.
    Columns (0-indexed): #, name, PTS, MIN, 2P, 2P%, 3P, 3P%, FG, FG%,
                         FT, FT%, REB_OFF, REB_DEF, REB, AST, PF, PF_REC,
                         TO, STL, BLK, BLK_RCV, EVAL, +/-
    """
    STAT_KEYS = [
        "pts", "min", "fg2", "fg2_pct", "fg3", "fg3_pct",
        "fg", "fg_pct", "ft", "ft_pct",
        "reb_off", "reb_def", "reb", "ast",
        "pf", "pf_drawn", "to", "stl", "blk", "blk_drawn",
        "eval", "plus_minus"
    ]

    stat_blocks = soup.find_all("div", class_=lambda c: c and "table-stats" in c.split())

    for i, block in enumerate(stat_blocks[:2]):
        full_cont = block.find("div", class_="splitTableContainerFull")
        table = (full_cont.find("table") if full_cont
                 else block.find("table", id="table-sort-2")
                 or block.find_all("table", class_=lambda c: c and "stattype" in c and "mecz" in c)[-1])
        if not table:
            continue

        players_stats = []
        seen = set()
        for row in table.find_all("tr", class_="c"):
            cells = row.find_all("td")
            if len(cells) < 4:
                continue
            try:
                jersey = int(cells[0].get_text(strip=True))
            except ValueError:
                continue
            if jersey in seen:
                continue
            seen.add(jersey)

            name = cells[1].get_text(strip=True)
            stat = {"jersey": jersey, "name": name}

            # cells[2] onwards = PTS, MIN, 2P, 2P%, 3P, 3P%, FG, FG%, FT, FT%,
            #                     REB_OFF, REB_DEF, REB, AST, PF, PF_REC, TO, STL,
            #                     BLK, BLK_RCV, EVAL, +/-
            for j, key in enumerate(STAT_KEYS):
                idx = j + 2
                if idx >= len(cells):
                    break
                raw = cells[idx].get_text(strip=True).replace("\xa0", "").strip()
                if not raw or raw == "\u00a0":
                    stat[key] = None
                    continue
                # Try int first, then float, then keep as string (e.g. "4/6", "34:49")
                try:
                    stat[key] = int(raw)
                except ValueError:
                    try:
                        stat[key] = float(raw)
                    except ValueError:
                        stat[key] = raw if raw else None

            players_stats.append(stat)

        key = "stats_home" if i == 0 else "stats_away"
        result[key] = players_stats

def _parse_rosters_fallback(soup, result: dict):
    """Fallback roster parser using known element IDs."""
    # Home: splitTableContainerFull
    full = soup.find("div", class_="splitTableContainerFull")
    if full:
        table = full.find("table")
        if table:
            result["roster_home"] = _extract_players_from_table(table)

    # Away: table with id="table-sort-2"
    away_table = soup.find("table", id="table-sort-2")
    if away_table:
        result["roster_away"] = _extract_players_from_table(away_table)


def _extract_players_from_table(table) -> list:
    """Extract jersey + name from all tr.c rows in a stat table."""
    players = []
    seen_jerseys = set()
    for row in table.find_all("tr", class_="c"):
        cells = row.find_all("td")
        if len(cells) < 2:
            continue
        try:
            jersey = int(cells[0].get_text(strip=True))
        except ValueError:
            continue
        if jersey in seen_jerseys:
            continue
        seen_jerseys.add(jersey)
        name = cells[1].get_text(strip=True) if len(cells) > 1 else ""
        players.append({"jersey": jersey, "name": name})
    return players


def _parse_play_by_play(soup, result: dict):
    """Parse all quarters of play-by-play."""
    all_events = []
    substitutions = []
    timeouts = []

    # Quarter tabs: apatab1, apatab2, apatab3, apatab4
    for quarter_num in range(1, 9):  # up to 4 OT quarters
        tab_div = soup.find("div", id=f"apatab{quarter_num}")
        if not tab_div:
            break

        pbp_table = tab_div.find("table", class_="playbyplay")
        if not pbp_table:
            continue

        rows = pbp_table.find_all("tr")
        for row in rows:
            cells = row.find_all("td")
            if len(cells) != 5:
                continue

            home_text = cells[0].get_text(strip=True)
            home_score_text = cells[1].get_text(strip=True)
            clock_text = cells[2].get_text(strip=True)
            away_score_text = cells[3].get_text(strip=True)
            away_text = cells[4].get_text(strip=True)

            # Skip header rows
            if not clock_text or "Kwarta" in clock_text:
                continue

            # Score columns: td[1]=home_score_cell  td[3]=away_score_cell
            # Bold = the team that just scored (NEW score after event)
            # Plain number = the OTHER team's score (unchanged)
            # &nbsp; = no score on this row
            #
            # When home scores: td[1]=<strong>new_home</strong>  td[3]=plain(cur_away)
            # When away scores: td[3]=<strong>new_away</strong>  td[1]=plain(cur_home)
            home_td = cells[1]
            away_td = cells[3]
            home_bold = home_td.find("strong")
            away_bold = away_td.find("strong")

            def _td_int(td, bold_only=False):
                el = td.find("strong") if bold_only else td
                try:
                    return int(el.get_text(strip=True))
                except (ValueError, AttributeError):
                    return None

            # new_X = score of the team that just scored (bold cell)
            # cur_Y = unchanged score of the other team (plain cell)
            new_home = _td_int(home_td, bold_only=True) if home_bold else None
            new_away = _td_int(away_td, bold_only=True) if away_bold else None
            cur_home = _td_int(home_td) if not home_bold else None  # plain = other team
            cur_away = _td_int(away_td) if not away_bold else None

            # Full current score: combine bold (new) with plain (unchanged)
            if new_home is not None and cur_away is not None:
                score_home, score_away = new_home, cur_away
            elif new_away is not None and cur_home is not None:
                score_home, score_away = cur_home, new_away
            elif new_home is not None:
                score_home, score_away = new_home, None
            elif new_away is not None:
                score_home, score_away = None, new_away
            else:
                score_home, score_away = None, None

            game_elapsed = clock_to_seconds(clock_text, quarter_num)

            # Build events for each side
            for side, text in [("home", home_text), ("away", away_text)]:
                if not text:
                    continue
                event = _parse_event_text(text)
                event["quarter"] = quarter_num
                event["game_clock"] = clock_text
                event["game_elapsed_s"] = game_elapsed
                event["team"] = side

                # Attach score to this event whenever we have both values
                if score_home is not None and score_away is not None:
                    event["score_home"] = score_home
                    event["score_away"] = score_away
                elif score_home is not None:
                    event["score_home"] = score_home
                elif score_away is not None:
                    event["score_away"] = score_away

                all_events.append(event)

                # Collect substitutions separately
                if event["type"] in ("sub_in", "sub_out"):
                    substitutions.append(event.copy())

                # Collect timeouts
                if event["type"] == "timeout":
                    timeouts.append(event.copy())

    result["play_by_play"] = all_events
    result["substitutions"] = substitutions
    result["timeouts"] = timeouts


def _build_sync_anchors(result: dict):
    """
    Build sync anchor list from scoring events.
    Each anchor: {game_elapsed_s, score_home, score_away, event_type}
    These will be matched against video timestamps in Module 14.
    """
    anchors = []
    for event in result["play_by_play"]:
        if event["type"] in ("shot_made", "ft_made") and "score_home" in event and "score_away" in event:
            anchors.append({
                "game_elapsed_s": event["game_elapsed_s"],
                "game_clock": event.get("game_clock", ""),
                "quarter": event.get("quarter", 0),
                "team": event.get("team", ""),
                "jersey": event.get("jersey"),
                "event_type": event["type"],
                "score_home": event["score_home"],
                "score_away": event["score_away"],
                "score_string": f"{event['score_home']}:{event['score_away']}",
                "video_ts_s": None,  # filled in by Module 14
                "confidence": None,
            })
    result["sync_anchors"] = anchors


# ─── Fetch function ───────────────────────────────────────────────────────────

def fetch_game(game_id: str, pzkosz_url: str, force_refresh: bool = False) -> dict:
    """
    Fetch and parse a single game from PZKosz.
    Caches result permanently.
    """
    cache_file = CACHE_DIR / f"pzkosz_{game_id}.json"

    if cache_file.exists() and not force_refresh:
        print(f"[Module 02] Loading cached game {game_id}")
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    print(f"[Module 02] Fetching game {game_id} from {pzkosz_url}")

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("[Module 02] ERROR: playwright not installed.")
        sys.exit(1)

    html = None
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="msedge",
            headless=True,
            args=["--no-sandbox"]
        )
        context = browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        )
        page = context.new_page()
        try:
            page.goto(pzkosz_url, timeout=30000, wait_until="domcontentloaded")
            page.wait_for_timeout(2000)
            html = page.content()
        except Exception as e:
            print(f"[Module 02] Page load error: {e}")
            browser.close()
            return {"game_id": game_id, "error": str(e)}
        browser.close()

    result = parse_game_html(html, game_id)

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"[Module 02] Game {game_id} parsed:")
    print(f"  Home: {result['home_team']} | Away: {result['away_team']}")
    print(f"  Score: {result['score_home']}:{result['score_away']}")
    print(f"  Roster home: {len(result['roster_home'])} players")
    print(f"  Roster away: {len(result['roster_away'])} players")
    print(f"  PBP events: {len(result['play_by_play'])}")
    print(f"  Sync anchors: {len(result['sync_anchors'])}")

    return result


def load_game(game_id: str) -> dict | None:
    """Load a cached game without fetching."""
    cache_file = CACHE_DIR / f"pzkosz_{game_id}.json"
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Module 02 — PZKosz Connector")
    parser.add_argument("game_id", help="PZKosz game ID (e.g. 202417)")
    parser.add_argument("--url", help="Full PZKosz game URL (optional, will be constructed if omitted)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.url:
        url = args.url
    else:
        url = f"https://rozgrywki.pzkosz.pl/mecz/{args.game_id}/"

    data = fetch_game(args.game_id, url, force_refresh=args.force)
    print(f"\nSync anchors sample (first 5):")
    for anchor in data.get("sync_anchors", [])[:5]:
        print(f"  {anchor}")
