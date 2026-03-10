"""
Module 03 — Game Finder
Fetches all games for a given team from PZKosz ESOR.

Correct URL pattern (confirmed from saved HTML):
  rozgrywki.pzkosz.pl/liga/{league_id}/druzyny/d/{team_id}/{slug}/terminarz.html

Row structure in schedule table:
  td[0] = empty (round number sometimes)
  td[1] = home team link (our team shown as <strong>)
  td[2] = score link → /mecz/{game_id}/... · 3 spans: home ":" away
  td[3] = away team link
  td[4] = "DD.MM.YYYY HH:MM"
"""

import json
import re
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def build_schedule_url(league_id: str, team_id: str, team_slug: str) -> str:
    return (f"https://rozgrywki.pzkosz.pl/liga/{league_id}"
            f"/druzyny/d/{team_id}/{team_slug}/terminarz.html")


def fetch_team_schedule(team_id: str, league_id: str, team_slug: str,
                        force_refresh: bool = False) -> dict:
    cache_file = CACHE_DIR / f"schedule_{team_id}.json"

    if cache_file.exists() and not force_refresh:
        print(f"[Module 03] Loading cached schedule from {cache_file}")
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    url = build_schedule_url(league_id, team_id, team_slug)
    print(f"[Module 03] Fetching: {url}")

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("[Module 03] ERROR: playwright not installed.")
        sys.exit(1)

    html = None
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True,
                                     args=["--no-sandbox"])
        page = browser.new_context(user_agent=(
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36 Edg/120.0.0.0"
        )).new_page()
        try:
            page.goto(url, timeout=30000, wait_until="domcontentloaded")
            page.wait_for_timeout(2000)
            html = page.content()
        except Exception as e:
            print(f"[Module 03] Page load error: {e}")
            browser.close()
            return {"team_id": team_id, "games": [], "error": str(e)}
        browser.close()

    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    games = _parse_schedule(soup, team_id, league_id)

    result = {
        "team_id": team_id,
        "league_id": league_id,
        "team_slug": team_slug,
        "schedule_url": url,
        "fetched_at": datetime.now().isoformat(),
        "game_count": len(games),
        "games": games,
    }

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"[Module 03] Found {len(games)} games → {cache_file}")
    return result


def _parse_schedule(soup, team_id: str, league_id: str) -> list:
    """
    Parse the terminarz table.
    td[0]=empty  td[1]=home  td[2]=score+link  td[3]=away  td[4]=date
    Score link has 3 spans: home_score ":" away_score
    """
    games = []
    seen_ids = set()
    game_link_re = re.compile(r"/mecz/(\d+)/")

    # Find div#terminarz first, fall back to any table with mecz links
    terminarz_div = soup.find("div", id="terminarz")
    table = terminarz_div.find("table") if terminarz_div else None
    if not table:
        for t in soup.find_all("table"):
            if t.find("a", href=game_link_re):
                table = t
                break

    if not table:
        print("[Module 03] WARNING: schedule table not found in HTML")
        return []

    for row in table.find_all("tr"):
        cells = row.find_all("td")
        if len(cells) < 5:
            continue

        # td[2] must have a /mecz/ link
        score_link = cells[2].find("a", href=game_link_re)
        if not score_link:
            continue

        href = score_link.get("href", "")
        m = game_link_re.search(href)
        if not m:
            continue

        game_id = m.group(1)
        if game_id in seen_ids:
            continue
        seen_ids.add(game_id)

        home_team = _team_name(cells[1])
        away_team = _team_name(cells[3])

        # 3 spans inside score link: score_home | ":" | score_away
        spans = score_link.find_all("span")
        score_home = score_away = None
        status = "scheduled"
        try:
            if len(spans) >= 3:
                score_home = int(spans[0].get_text(strip=True))
                score_away = int(spans[2].get_text(strip=True))
                status = "finished"
            elif len(spans) == 2:
                score_home = int(spans[0].get_text(strip=True))
                score_away = int(spans[1].get_text(strip=True))
                status = "finished"
        except ValueError:
            pass

        raw_date = cells[4].get_text(strip=True)
        date_only = raw_date.split(" ")[0] if " " in raw_date else raw_date

        games.append({
            "game_id": game_id,
            "pzkosz_url": href if href.startswith("http") else f"https://rozgrywki.pzkosz.pl{href}",
            "league_id": league_id,
            "home_team": home_team,
            "away_team": away_team,
            "score_home": score_home,
            "score_away": score_away,
            "date": date_only,
            "datetime": raw_date,
            "status": status,
            "pzkosz_fetched": False,
            "youtube_id": None,
        })

    games.sort(key=lambda g: _parse_date(g["date"]))
    return games


def _team_name(td) -> str:
    a = td.find("a") if td else None
    return a.get_text(strip=True) if a else (td.get_text(strip=True) if td else "")


def _parse_date(s: str):
    try:
        return datetime.strptime(s, "%d.%m.%Y")
    except Exception:
        return datetime.min


# ─── Helpers used by app.py ──────────────────────────────────────────────────

def load_schedule(team_id: str) -> dict:
    cache_file = CACHE_DIR / f"schedule_{team_id}.json"
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"team_id": team_id, "games": []}


def update_game_status(team_id: str, game_id: str, updates: dict):
    cache_file = CACHE_DIR / f"schedule_{team_id}.json"
    if not cache_file.exists():
        return
    with open(cache_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    for game in data["games"]:
        if game["game_id"] == game_id:
            game.update(updates)
            break
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def list_cached_teams() -> list:
    """Return all teams that have a cached schedule."""
    teams = []
    for f in CACHE_DIR.glob("schedule_*.json"):
        try:
            with open(f, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            teams.append({
                "team_id": data.get("team_id", ""),
                "team_slug": data.get("team_slug", ""),
                "league_id": data.get("league_id", ""),
                "game_count": data.get("game_count", 0),
                "fetched_at": data.get("fetched_at", ""),
            })
        except Exception:
            pass
    return teams


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--team-id", default="11287")
    parser.add_argument("--team-slug", default="gms-polaris-kks-tarnowskie-gory")
    parser.add_argument("--league-id", default="4")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    result = fetch_team_schedule(args.team_id, args.league_id, args.team_slug,
                                  force_refresh=args.force)
    print(f"\n{result['game_count']} games:")
    for g in result["games"]:
        score = f"{g['score_home']}:{g['score_away']}" if g["score_home"] is not None else "scheduled"
        print(f"  [{g['game_id']}] {g['date']}  {g['home_team']} vs {g['away_team']}  {score}")
