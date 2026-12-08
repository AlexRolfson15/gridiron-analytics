try:
    from backend.etl_and_model import simulate_matchup
except ImportError:
    from etl_and_model import simulate_matchup
from pydantic import BaseModel
import os
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import psycopg2
from psycopg2.extras import RealDictCursor

app = FastAPI(title="Gridiron Analytics API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_conn():
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise HTTPException(status_code=500, detail="DATABASE_URL not configured")
    return psycopg2.connect(db_url, cursor_factory=RealDictCursor)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/overview")
def get_overview(league: str = Query("nfl", pattern="^(nfl|ncaaf)$"), week: str | None = None):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        SELECT DISTINCT as_of_timestamp
        FROM team_ratings_snapshots
        WHERE league = %s
        ORDER BY as_of_timestamp DESC
        LIMIT 2
        """,
        (league,),
    )
    ts_rows = cur.fetchall()
    if not ts_rows:
        cur.close()
        conn.close()
        raise HTTPException(status_code=404, detail="No ratings snapshots found")

    latest_ts = ts_rows[0]["as_of_timestamp"]
    prev_ts = ts_rows[1]["as_of_timestamp"] if len(ts_rows) > 1 else None

    cur.execute(
        """
        SELECT
            s.rank, s.prev_rank, s.rank_delta, s.team_key, t.name, t.conference,
            t.primary_color, t.secondary_color, s.power_rating, s.adj_off_epa,
            s.adj_def_epa, s.pass_epa_pct, s.rush_epa_pct, s.early_down_sr_pct,
            s.redzone_td_pct, s.havoc_rate_pct, s.stuff_rate_pct, s.sack_rate_pct,
            s.pressure_rate_pct, s.conf_adj, s.pace_sec_per_play, s.rolling_series_json
        FROM team_ratings_snapshots s
        JOIN teams t ON s.team_key = t.team_key
        WHERE s.league = %s AND s.as_of_timestamp = %s
        ORDER BY s.rank ASC
        """,
        (league, league),
    )
    ratings = cur.fetchall()

    prev_map = {}
    if prev_ts:
        cur.execute(
            """
            SELECT team_key, power_rating
            FROM team_ratings_snapshots
            WHERE league = %s AND as_of_timestamp = %s
            """,
            (league, prev_ts),
        )
        prev_map = {r["team_key"]: float(r["power_rating"]) for r in cur.fetchall()}

    for r in ratings:
        curr_pr = float(r["power_rating"])
        old_pr = prev_map.get(r["team_key"], curr_pr)
        r["power_delta"] = round(curr_pr - old_pr, 3)

    cur.execute(
        """
        SELECT
p.game_id, 
            COALESCE(p.week_label, 'Week 14') AS week_label, 
            p.kickoff_label, 
            p.away_team_key, 
            COALESCE(ta.name, REPLACE(REPLACE(p.away_team_key, 'nfl_', ''), 'ncaaf_', '')) AS away_name,
            COALESCE(ta.primary_color, '#3b82f6') AS away_color, 
            p.home_team_key, 
            COALESCE(th.name, REPLACE(REPLACE(p.home_team_key, 'nfl_', ''), 'ncaaf_', '')) AS home_name,
            COALESCE(th.primary_color, '#10b981') AS home_color, 
            p.pred_away_score, 
            p.pred_home_score,
            p.model_spread, 
            p.vegas_spread, 
            p.spread_edge, 
            p.home_win_prob,
            p.margin_hist_json
        FROM game_predictions p
        LEFT JOIN teams ta ON (p.away_team_key = ta.team_key OR REPLACE(REPLACE(p.away_team_key, 'nfl_', ''), 'ncaaf_', '') = ta.team_key)
        LEFT JOIN teams th ON (p.home_team_key = th.team_key OR REPLACE(REPLACE(p.home_team_key, 'nfl_', ''), 'ncaaf_', '') = th.team_key)
        WHERE p.league = %s
          AND p.as_of_timestamp = (
              SELECT MAX(as_of_timestamp)
              FROM game_predictions
              WHERE league = %s
          )
        ORDER BY p.game_id ASC
        """,
        (league, latest_ts),
    )
    games = cur.fetchall()
    cur.close()
    conn.close()

    return {
        "league": league,
        "as_of_timestamp": latest_ts.isoformat(),
        "ratings": ratings,
        "games": games,
    }


class SimRequest(BaseModel):
    away_team: str
    home_team: str
    league: str = "nfl"
    vegas_spread: float = 0.0

@app.post("/api/simulate-custom")
def simulate_custom_matchup(req: SimRequest):
    league = req.league.lower()
    conn = get_conn()
    cur = conn.cursor(cursor_factory=RealDictCursor)
    
    cur.execute(
        """
        SELECT DISTINCT ON (t.name) 
               t.name, s.power_rating, s.pace_sec_per_play
        FROM team_ratings_snapshots s
        JOIN teams t ON s.team_key = t.team_key
        WHERE s.league = %s AND (t.name = %s OR t.name = %s)
        ORDER BY t.name, s.as_of_timestamp DESC
        """,
        (league, req.away_team, req.home_team)
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()
    
    team_map = {r["name"]: r for r in rows}
    away_info = team_map.get(req.away_team)
    home_info = team_map.get(req.home_team)
    
    # Defaults if not found
    away_rating = float(away_info["power_rating"]) if away_info else 50.0
    home_rating = float(home_info["power_rating"]) if home_info else 50.0
    away_pace = float(away_info["pace_sec_per_play"]) if away_info and away_info.get("pace_sec_per_play") else 27.0
    home_pace = float(home_info["pace_sec_per_play"]) if home_info and home_info.get("pace_sec_per_play") else 27.0
    
    res = simulate_matchup(
        home_rating=home_rating,
        away_rating=away_rating,
        home_pace=home_pace,
        away_pace=away_pace,
        vegas_spread=req.vegas_spread,
        n_sims=10000
    )
    
    return {
        "away_team": req.away_team,
        "home_team": req.home_team,
        "proj_away": res["pred_away_score"],
        "proj_home": res["pred_home_score"],
        "spread": res["model_spread"],
        "spread_edge": res["spread_edge"],
        "home_win_prob": res["home_win_prob"] / 100.0 if res["home_win_prob"] > 1 else res["home_win_prob"],
        "margin_distribution": res.get("margin_hist") or res.get("hist") or []
    }
