# Basketball Analytics — Dev Tool
**2 Liga Mężczyzn | GMS Polaris KKS Tarnowskie Góry**

## Quick Start

```bash
# 1. Create and activate conda environment
conda create -n bball python=3.11
conda activate bball

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install Playwright browser (Edge)
playwright install msedge

# 4. Run the interface
python interface/app.py

# 5. Open http://localhost:5000
```

---

## What Each Module Does

### Module 01 — Video Source (`modules/module_01_video_source.py`)
- Searches YouTube (PZKosz channel) for game VODs
- Uses `yt-dlp` — no download, just finds the URL
- Scores matches by: duration > 45 min, team names in title, upload date proximity
- Caches results in `data/cache/youtube_{game_id}.json`

**Test directly:**
```bash
python modules/module_01_video_source.py 202417 \
  --home "GMS Polaris KKS Tarnowskie Góry" \
  --away "AZS AGH Kraków" \
  --date "08.03.2026"
```

### Module 02 — PZKosz Connector (`modules/module_02_pzkosz_connector.py`)
- Fetches game page from `rozgrywki.pzkosz.pl` using Playwright + Edge
- Parses: rosters, play-by-play, substitutions, timeouts, quarter scores
- Builds **sync anchors** — scoring events that will be matched to video timestamps
- Caches permanently in `data/cache/pzkosz_{game_id}.json`

**Test directly:**
```bash
python modules/module_02_pzkosz_connector.py 202417 \
  --url "https://rozgrywki.pzkosz.pl/mecz/202417/gms-polaris-kks-tarnowskie-gory---azs-agh-krakow.html"
```

### Module 03 — Game Finder (`modules/module_03_game_finder.py`)
- Fetches the team's full schedule from PZKosz
- Finds all games (home + away) for GMS Polaris in the current season
- Caches in `data/cache/schedule_{team_id}.json`

**Test directly:**
```bash
python modules/module_03_game_finder.py \
  --team-id 11287 \
  --team-slug gms-polaris-kks-tarnowskie-gory \
  --league-id 4
```

---

## Interface Usage

Open `http://localhost:5000`:

1. **Fetch Schedule** — loads all GMS Polaris games from PZKosz
2. **Select games** in the sidebar (checkbox per game)
3. **Fetch Selected** — runs Module 02 + Module 01 on all selected games
4. **Click a game** — see rosters, sync anchors, play-by-play, YouTube link

---

## Data Structure

```
data/
  cache/
    schedule_11287.json      ← Module 03 output: all games list
    pzkosz_{game_id}.json    ← Module 02 output: per-game data
    youtube_{game_id}.json   ← Module 01 output: YouTube match
    yt_info_{video_id}.json  ← Module 01 output: video metadata
```

### Key URLs
- **Team page:** `https://rozgrywki.pzkosz.pl/liga/4/druzyny/d/11287/gms-polaris-kks-tarnowskie-gory.html`
- **Game page:** `https://rozgrywki.pzkosz.pl/mecz/{game_id}/{slug}.html`
- **YouTube channel:** `https://www.youtube.com/channel/UCj-sXPVq7Em29FlFQ2_P3Ig`

---

## PZKosz Page Structure Notes

**Play-by-play table columns:** `home_action | home_score | clock | away_score | away_action`
- **Bold score** = updated score after this event
- Clock: countdown per quarter (`10:00:00` → `00:00:00`)
- Substitutions: `"11, R. Chorab, zmiana - zejście"` (exit) / `"wejście"` (entry)

**Clock → elapsed seconds formula:**
```
elapsed = (quarter - 1) × 600 + (600 - remaining_seconds)
```

**Sync anchor example:**
```json
{
  "game_elapsed_s": 488.0,
  "game_clock": "01:52:00",
  "quarter": 1,
  "score_string": "12:9",
  "video_ts_s": null  ← filled by Module 14
}
```
