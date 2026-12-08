import requests
import os
import json
from datetime import datetime, timezone
import numpy as np
import psycopg2
from psycopg2.extras import execute_values

try:
    import nflreadpy as nfl
except ImportError:
    nfl = None


def get_db_connection():
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise RuntimeError("Set DATABASE_URL environment variable for PostgreSQL.")
    return psycopg2.connect(db_url)


def clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def light_conference_adjustment(league: str, conference: str) -> float:
    if league != "ncaaf":
        return 0.0
    conf_offsets = {
        "SEC": 1.15,
        "Big Ten": 1.10,
        "Big 12": 0.65,
        "ACC": 0.55,
        "Independent": 0.45,
        "Pac-12": 0.25,
        "American Athletic": -0.45,
        "Mountain West": -0.55,
        "Sun Belt": -0.60,
        "Conference USA": -1.10,
        "Mid-American": -1.15,
    }
    return round(clamp(conf_offsets.get(conference, -0.85), -1.25, 1.25), 3)


def compute_composite_power_rating(
    league: str,
    adj_off_epa: float,
    adj_def_epa: float,
    early_down_sr_pct: int,
    redzone_td_pct: int,
    havoc_rate_pct: int,
    conf_adj: float,
) -> float:
    net_epa = adj_off_epa - adj_def_epa
    situational = (
        0.04 * (early_down_sr_pct - 45)
        + 0.025 * (redzone_td_pct - 55)
        + 0.03 * (havoc_rate_pct - 14)
    )
    base = 50.0 + (net_epa * (110.0 if league == "nfl" else 85.0)) + situational
    if league == "ncaaf":
        base += conf_adj * 1.35
    return round(base, 3)


def simulate_matchup(
    home_rating: float,
    away_rating: float,
    home_pace: float,
    away_pace: float,
    vegas_spread: float,
    n_sims: int = 10000,
):
    rng = np.random.default_rng(42)
    possessions = clamp(12.8 - (((home_pace + away_pace) / 2.0) - 27.0) * 0.14, 9.5, 15.0)
    expected_margin = clamp((home_rating - away_rating) * 0.24 + 1.8, -28.0, 28.0)
    expected_total = clamp(possessions * 3.85, 34.0, 66.0)
    pred_home = round(max(3.0, (expected_total + expected_margin) / 2.0), 1)
    pred_away = round(max(3.0, (expected_total - expected_margin) / 2.0), 1)
    sim_margins = rng.normal(loc=expected_margin, scale=13.2, size=n_sims)
    bins = [-40, -21, -14, -7, -3, 0, 3, 7, 14, 21, 40]
    counts, _ = np.histogram(sim_margins, bins=bins)
    hist = [
        {
            "bucket": f"{bins[i]} to {bins[i+1]}",
            "midpoint": round((bins[i] + bins[i + 1]) / 2.0, 1),
            "prob": round(float(counts[i] / n_sims * 100.0), 2),
        }
        for i in range(len(bins) - 1)
    ]
    return {
        "pred_away_score": pred_away,
        "pred_home_score": pred_home,
        "model_spread": round(pred_home - pred_away, 1),
        "spread_edge": round((pred_home - pred_away) - vegas_spread, 1),
        "home_win_prob": round(float(np.mean(sim_margins > 0) * 100.0), 2),
        "margin_hist": hist,
    }


def fetch_nfl_live_metrics():
    if nfl is None:
        return None
    try:
        pbp = nfl.load_pbp(seasons=[2026]).to_pandas()
        valid = pbp[
            pbp["play_type"].isin(["pass", "run"])
            & pbp["epa"].notna()
            & pbp["wp"].between(0.02, 0.98)
        ]
        if valid.empty:
            return None
        return valid.groupby("posteam")["epa"].mean(), valid.groupby("defteam")["epa"].mean()
    except Exception:
        return None


def build_seed_datasets():
    nfl_teams = [
        ("nfl_SF", "San Francisco 49ers", "NFC West", "#AA0000", "#B3995D", 0.17, -0.04, 54, 66, 19, 34, 8, 41, 26.8, [-0.04, 0.08, 0.15, 0.19, 0.16, 0.18]),
        ("nfl_CHI", "Chicago Bears", "NFC North", "#0B162A", "#C83803", 0.14, -0.02, 51, 64, 17, 31, 7, 38, 27.1, [-0.05, 0.02, 0.11, 0.14, 0.17, 0.15]),
        ("nfl_BUF", "Buffalo Bills", "AFC East", "#00338D", "#C60C30", 0.15, 0.00, 52, 62, 16, 29, 7, 36, 26.5, [0.06, 0.10, 0.09, 0.15, 0.13, 0.14]),
        ("nfl_KC", "Kansas City Chiefs", "AFC West", "#E31837", "#FFB81C", 0.12, -0.02, 51, 61, 16, 30, 6, 37, 27.0, [0.08, 0.09, 0.11, 0.10, 0.13, 0.12]),
        ("nfl_DEN", "Denver Broncos", "AFC West", "#FB4F14", "#002244", 0.08, -0.05, 48, 58, 20, 36, 6, 43, 27.6, [-0.02, 0.04, 0.08, 0.12, 0.10, 0.11]),
        ("nfl_DET", "Detroit Lions", "NFC North", "#0076B6", "#B0B7BC", 0.13, 0.01, 53, 63, 15, 28, 6, 35, 26.2, [0.09, 0.12, 0.07, 0.11, 0.08, 0.10]),
        ("nfl_MIN", "Minnesota Vikings", "NFC North", "#4F2683", "#FFC62F", 0.09, -0.02, 49, 59, 19, 35, 8, 42, 26.9, [0.05, 0.07, 0.10, 0.08, 0.11, 0.09]),
        ("nfl_JAX", "Jacksonville Jaguars", "AFC South", "#006778", "#9F792C", 0.08, -0.01, 49, 57, 16, 30, 7, 36, 27.2, [0.01, 0.04, 0.06, 0.09, 0.07, 0.08]),
        ("nfl_CIN", "Cincinnati Bengals", "AFC North", "#FB4F14", "#000000", 0.11, 0.03, 50, 60, 14, 27, 8, 34, 26.4, [0.02, 0.05, 0.08, 0.06, 0.09, 0.07]),
        ("nfl_PIT", "Pittsburgh Steelers", "AFC North", "#101820", "#FFB612", 0.05, -0.03, 47, 58, 18, 33, 7, 40, 27.9, [0.03, 0.04, 0.05, 0.07, 0.06, 0.06]),
        ("nfl_CLE", "Cleveland Browns", "AFC North", "#311D00", "#FF3C00", 0.02, -0.04, 45, 54, 19, 35, 9, 41, 27.5, [0.00, 0.02, 0.04, 0.06, 0.04, 0.05]),
        ("nfl_NE", "New England Patriots", "AFC East", "#002244", "#C60C30", 0.03, -0.02, 46, 56, 16, 31, 7, 35, 27.4, [-0.01, 0.01, 0.03, 0.05, 0.03, 0.04]),
        ("nfl_LAR", "Los Angeles Rams", "NFC West", "#003594", "#FFA300", 0.06, 0.02, 48, 57, 15, 29, 7, 37, 26.7, [0.00, 0.02, 0.04, 0.02, 0.05, 0.03]),
        ("nfl_SEA", "Seattle Seahawks", "NFC West", "#002244", "#69BE28", 0.04, 0.01, 47, 56, 15, 28, 8, 35, 26.3, [-0.02, 0.00, 0.03, 0.01, 0.04, 0.02]),
        ("nfl_NYG", "New York Giants", "NFC East", "#0B2265", "#A71930", 0.02, 0.00, 46, 55, 16, 30, 8, 38, 27.3, [-0.03, -0.01, 0.01, 0.02, 0.00, 0.01]),
        ("nfl_GB", "Green Bay Packers", "NFC North", "#203731", "#FFB612", 0.04, 0.03, 47, 54, 14, 28, 7, 34, 27.1, [0.02, 0.01, -0.01, 0.01, -0.02, 0.00]),
        ("nfl_HOU", "Houston Texans", "AFC South", "#03202F", "#A71930", 0.01, 0.01, 45, 55, 17, 32, 8, 39, 27.0, [0.01, 0.00, -0.02, 0.01, -0.03, -0.01]),
        ("nfl_CAR", "Carolina Panthers", "NFC South", "#0085CA", "#101820", 0.00, 0.01, 45, 53, 14, 27, 7, 32, 27.7, [-0.04, -0.03, -0.01, -0.02, -0.01, -0.02]),
        ("nfl_LV", "Las Vegas Raiders", "AFC West", "#000000", "#A5ACAF", -0.01, 0.01, 44, 54, 16, 31, 8, 36, 27.5, [-0.02, -0.04, -0.02, -0.01, -0.04, -0.03]),
        ("nfl_WAS", "Washington Commanders", "NFC East", "#5A1414", "#FFB612", 0.02, 0.05, 46, 56, 13, 26, 8, 33, 26.6, [-0.01, -0.03, -0.02, -0.05, -0.03, -0.04]),
        ("nfl_TB", "Tampa Bay Buccaneers", "NFC South", "#D50A0A", "#34302B", 0.00, 0.04, 45, 55, 14, 27, 7, 34, 26.8, [-0.02, -0.04, -0.05, -0.03, -0.06, -0.05]),
        ("nfl_PHI", "Philadelphia Eagles", "NFC East", "#004C54", "#A5ACAF", -0.01, 0.04, 44, 54, 15, 29, 8, 35, 27.2, [0.01, -0.02, -0.04, -0.05, -0.07, -0.06]),
        ("nfl_DAL", "Dallas Cowboys", "NFC East", "#003594", "#869397", -0.01, 0.05, 44, 53, 13, 25, 8, 32, 26.9, [-0.03, -0.05, -0.06, -0.04, -0.08, -0.07]),
        ("nfl_ARI", "Arizona Cardinals", "NFC West", "#97233F", "#000000", -0.02, 0.05, 43, 52, 14, 27, 9, 33, 26.7, [-0.05, -0.06, -0.07, -0.09, -0.06, -0.08]),
        ("nfl_NYJ", "New York Jets", "AFC East", "#125740", "#000000", -0.05, 0.03, 41, 50, 16, 30, 9, 35, 27.6, [-0.06, -0.07, -0.08, -0.10, -0.08, -0.09]),
        ("nfl_TEN", "Tennessee Titans", "AFC South", "#0C2340", "#4B92DB", -0.05, 0.04, 42, 51, 14, 28, 10, 32, 27.8, [-0.07, -0.08, -0.09, -0.08, -0.11, -0.10]),
        ("nfl_NO", "New Orleans Saints", "NFC South", "#D3BC8D", "#101820", -0.06, 0.04, 42, 51, 14, 27, 8, 32, 27.4, [-0.08, -0.09, -0.10, -0.12, -0.10, -0.11]),
        ("nfl_ATL", "Atlanta Falcons", "NFC South", "#A71930", "#000000", -0.06, 0.05, 41, 50, 13, 26, 8, 31, 27.1, [-0.09, -0.10, -0.11, -0.10, -0.13, -0.12]),
        ("nfl_BAL", "Baltimore Ravens", "AFC North", "#241773", "#9E7C0C", -0.04, 0.08, 43, 52, 13, 26, 7, 33, 26.9, [-0.06, -0.09, -0.11, -0.12, -0.14, -0.13]),
        ("nfl_MIA", "Miami Dolphins", "AFC East", "#008E97", "#FC4C02", -0.07, 0.07, 41, 49, 12, 25, 8, 30, 26.5, [-0.10, -0.12, -0.13, -0.14, -0.16, -0.15]),
        ("nfl_IND", "Indianapolis Colts", "AFC South", "#002C5F", "#A2AAAD", -0.08, 0.07, 40, 49, 13, 25, 9, 31, 27.3, [-0.11, -0.13, -0.15, -0.14, -0.17, -0.16]),
        ("nfl_LAC", "Los Angeles Chargers", "AFC West", "#0080C6", "#FFC20E", -0.10, 0.08, 39, 48, 12, 24, 9, 29, 27.5, [-0.14, -0.15, -0.17, -0.18, -0.20, -0.19]),
    ]
    ncaaf_teams = [
        ("ncaaf_UGA", "Georgia", "SEC", "#BA0C2F", "#000000", 0.21, -0.06, 55, 68, 21, 37, 6, 42, 26.4, [0.18, 0.21, 0.24, 0.25, 0.26, 0.27]),
        ("ncaaf_UTAH", "Utah", "Big 12", "#CC0000", "#FFFFFF", 0.20, -0.05, 56, 66, 19, 36, 6, 40, 26.8, [0.16, 0.19, 0.22, 0.23, 0.25, 0.25]),
        ("ncaaf_ND", "Notre Dame", "Independent", "#0C2340", "#C99700", 0.19, -0.04, 54, 65, 18, 35, 6, 39, 27.0, [0.15, 0.17, 0.20, 0.22, 0.23, 0.23]),
        ("ncaaf_WAKE", "Wake Forest", "ACC", "#9E7E38", "#000000", 0.18, -0.03, 53, 64, 17, 33, 6, 37, 26.6, [0.12, 0.15, 0.18, 0.20, 0.21, 0.21]),
        ("ncaaf_TEX", "Texas", "SEC", "#BF5700", "#FFFFFF", 0.18, -0.02, 53, 63, 18, 34, 7, 38, 26.5, [0.14, 0.16, 0.17, 0.19, 0.21, 0.20]),
        ("ncaaf_MIA", "Miami (FL)", "ACC", "#F47321", "#005030", 0.18, -0.02, 52, 65, 17, 33, 7, 38, 26.2, [0.13, 0.16, 0.19, 0.18, 0.20, 0.20]),
        ("ncaaf_TENN", "Tennessee", "SEC", "#FF8200", "#58595B", 0.17, -0.02, 52, 62, 18, 34, 7, 39, 25.8, [0.12, 0.15, 0.17, 0.18, 0.19, 0.19]),
        ("ncaaf_BYU", "BYU", "Big 12", "#002E5D", "#FFFFFF", 0.16, -0.03, 52, 63, 17, 34, 6, 37, 27.1, [0.11, 0.14, 0.16, 0.18, 0.19, 0.19]),
        ("ncaaf_IND", "Indiana", "Big Ten", "#990000", "#EEEDEB", 0.16, -0.02, 53, 62, 16, 32, 6, 36, 26.7, [0.10, 0.13, 0.16, 0.18, 0.18, 0.18]),
        ("ncaaf_TTU", "Texas Tech", "Big 12", "#CC0000", "#000000", 0.16, -0.01, 51, 61, 16, 31, 7, 36, 25.9, [0.09, 0.12, 0.15, 0.17, 0.17, 0.17]),
        ("ncaaf_IOWA", "Iowa", "Big Ten", "#FFCD00", "#000000", 0.12, -0.05, 50, 59, 20, 38, 6, 41, 27.7, [0.10, 0.12, 0.14, 0.15, 0.17, 0.17]),
        ("ncaaf_USC", "USC", "Big Ten", "#990000", "#FFC72C", 0.16, 0.00, 52, 61, 15, 29, 7, 34, 26.1, [0.11, 0.13, 0.14, 0.16, 0.15, 0.16]),
        ("ncaaf_ALA", "Alabama", "SEC", "#9E1B32", "#828A8F", 0.15, -0.01, 51, 60, 19, 35, 7, 39, 26.4, [0.10, 0.12, 0.14, 0.13, 0.16, 0.16]),
        ("ncaaf_ARIZ", "Arizona", "Big 12", "#CC0033", "#003366", 0.14, -0.01, 50, 59, 16, 31, 7, 35, 26.6, [0.08, 0.10, 0.12, 0.14, 0.15, 0.15]),
        ("ncaaf_BOISE", "Boise State", "Pac-12", "#0033A0", "#D64309", 0.15, -0.01, 52, 62, 16, 32, 7, 35, 26.3, [0.09, 0.11, 0.13, 0.14, 0.15, 0.15]),
        ("ncaaf_UCLA", "UCLA", "Big Ten", "#2D68C4", "#F2A900", 0.13, -0.01, 50, 58, 15, 30, 6, 34, 27.2, [0.07, 0.09, 0.11, 0.13, 0.14, 0.14]),
        ("ncaaf_HOU", "Houston", "Big 12", "#C8102E", "#FFFFFF", 0.12, -0.02, 49, 58, 17, 32, 7, 36, 27.0, [0.06, 0.08, 0.10, 0.12, 0.13, 0.13]),
        ("ncaaf_OU", "Oklahoma", "SEC", "#841617", "#FDF9D8", 0.11, -0.02, 49, 57, 17, 33, 7, 37, 26.8, [0.05, 0.07, 0.09, 0.11, 0.12, 0.13]),
        ("ncaaf_UF", "Florida", "SEC", "#0021A5", "#FA4616", 0.11, -0.01, 49, 60, 16, 31, 8, 35, 26.7, [0.04, 0.06, 0.08, 0.10, 0.12, 0.12]),
        ("ncaaf_WASH", "Washington", "Big Ten", "#4B2E83", "#B7A57A", 0.11, -0.01, 49, 58, 15, 30, 7, 34, 26.5, [0.05, 0.07, 0.08, 0.10, 0.11, 0.12]),
        ("ncaaf_ORE", "Oregon", "Big Ten", "#154733", "#FEE123", 0.11, -0.01, 50, 59, 16, 31, 8, 35, 26.2, [0.06, 0.08, 0.09, 0.10, 0.11, 0.11]),
        ("ncaaf_OSU", "Ohio State", "Big Ten", "#BB0000", "#666666", 0.12, -0.01, 50, 59, 16, 31, 7, 35, 26.4, [0.13, 0.12, 0.11, 0.10, 0.10, 0.11]),
        ("ncaaf_AUB", "Auburn", "SEC", "#0C2340", "#E87722", 0.10, -0.02, 48, 57, 17, 32, 8, 36, 26.9, [0.04, 0.05, 0.07, 0.09, 0.10, 0.10]),
        ("ncaaf_MISS", "Ole Miss", "SEC", "#14213D", "#CE1126", 0.11, 0.00, 49, 58, 15, 29, 7, 34, 25.7, [0.05, 0.06, 0.08, 0.09, 0.10, 0.10]),
        ("ncaaf_UNM", "New Mexico", "Mountain West", "#BA0C2F", "#000000", 0.11, 0.00, 49, 58, 15, 30, 7, 34, 26.4, [0.04, 0.06, 0.07, 0.09, 0.09, 0.10]),
    ]
    return {"nfl": nfl_teams, "ncaaf": ncaaf_teams}



def fetch_live_or_fallback_slates(league: str, model=None):
    if league != "nfl":
        return [
            {"game_id": 9001, "week_label": "CFP Round 1", "kickoff_label": "Fri Dec 19, 6:00 PM MT", "away": "ncaaf_IND", "home": "ncaaf_BYU", "vegas_spread": 3.5},
            {"game_id": 9002, "week_label": "CFP Round 1", "kickoff_label": "Sat Dec 20, 10:00 AM MT", "away": "ncaaf_SMU", "home": "ncaaf_PSU", "vegas_spread": -9.5},
            {"game_id": 9003, "week_label": "CFP Round 1", "kickoff_label": "Sat Dec 20, 2:00 PM MT", "away": "ncaaf_CLEM", "home": "ncaaf_TEX", "vegas_spread": -11.5},
            {"game_id": 9004, "week_label": "CFP Round 1", "kickoff_label": "Sat Dec 20, 6:00 PM MT", "away": "ncaaf_ASU", "home": "ncaaf_ND", "vegas_spread": -7.0},
            {"game_id": 9101, "week_label": "CFP Quarters", "kickoff_label": "Tue Dec 31, 5:30 PM MT", "away": "ncaaf_BYU", "home": "ncaaf_ORE", "vegas_spread": -10.5},
            {"game_id": 9102, "week_label": "CFP Quarters", "kickoff_label": "Wed Jan 1, 11:00 AM MT", "away": "ncaaf_TEX", "home": "ncaaf_UGA", "vegas_spread": -4.0},
        ]

    slates = []
    # 1. Attempt live ESPN scoreboard pull for Week 14
    try:
        url = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?seasontype=2&week=14"
        data = requests.get(url, timeout=4).json()
        for idx, ev in enumerate(data.get("events", [])):
            comp = ev.get("competitions", [{}])[0]
            competitors = comp.get("competitors", [])
            home = next((c for c in competitors if c.get("homeAway") == "home"), None)
            away = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if home and away:
                h_abbr = home.get("team", {}).get("abbreviation", "")
                a_abbr = away.get("team", {}).get("abbreviation", "")
                odds = comp.get("odds", [{}])[0] if comp.get("odds") else {}
                try:
                    spread = float(odds.get("spread", -2.5))
                except:
                    spread = -2.5
                kickoff = comp.get("status", {}).get("type", {}).get("shortDetail", "Sun 11:00 AM MT")
                slates.append({
                    "game_id": 1400 + idx + 1,
                    "week_label": "Week 14",
                    "kickoff_label": kickoff,
                    "away": f"nfl_{a_abbr}",
                    "home": f"nfl_{h_abbr}",
                    "vegas_spread": spread
                })
    except Exception as e:
        print("ESPN scoreboard fetch error:", e)

    # 2. Complete 15-game official NFL Week 14 schedule fallback
    if len(slates) < 10:
        slates = [
            {"game_id": 1401, "week_label": "Week 14", "kickoff_label": "Thu Dec 10, 6:15 PM MT", "away": "nfl_MIN", "home": "nfl_NE", "vegas_spread": -3.0},
            {"game_id": 1402, "week_label": "Week 14", "kickoff_label": "Sun Dec 13, 11:00 AM MT", "away": "nfl_DEN", "home": "nfl_NYJ", "vegas_spread": -4.5},
            {"game_id": 1403, "week_label": "Week 14", "kickoff_label": "Sun Dec 13, 11:00 AM MT", "away": "nfl_KC", "home": "nfl_CIN", "vegas_spread": -3.5},
            {"game_id": 1404, "week_label": "Week 14", "kickoff_label": "Sun Dec 13, 11:00 AM MT", "away": "nfl_CHI", "home": "nfl_MIA", "vegas_spread": -7.5},
            {"game_id": 1405, "week_label": "Week 14", "kickoff_label": "Sun Dec 13, 11:00 AM MT", "away": "nfl_ATL", "home": "nfl_CLE", "vegas_spread": 2.5},
            {"game_id": 1406, "week_label": "Week 14", "kickoff_label": "Sun Dec 13, 11:00 AM MT", "away": "nfl_TEN", "home": "nfl_DET", "vegas_spread": 14.5},
            {"game_id": 1407, "week_label": "Week 14", "kickoff_label": "Sun Dec 13, 11:00 AM MT", "away": "nfl_IND", "home": "nfl_PHI", "vegas_spread": 3.0},
            {"game_id": 1408, "week_label": "Week 14", "kickoff_label": "Sun Dec 13, 11:00 AM MT", "away": "nfl_TB", "home": "nfl_BAL", "vegas_spread": 4.5},
            {"game_id": 1409, "week_label": "Week 14", "kickoff_label": "Sun Dec 13, 11:00 AM MT", "away": "nfl_HOU", "home": "nfl_WAS", "vegas_spread": -2.0},
            {"game_id": 1410, "week_label": "Week 14", "kickoff_label": "Sun Dec 13, 11:00 AM MT", "away": "nfl_NO", "home": "nfl_CAR", "vegas_spread": 3.5},
            {"game_id": 1411, "week_label": "Week 14", "kickoff_label": "Sun Dec 13, 2:05 PM MT", "away": "nfl_LAC", "home": "nfl_LV", "vegas_spread": -3.5},
            {"game_id": 1412, "week_label": "Week 14", "kickoff_label": "Sun Dec 13, 2:25 PM MT", "away": "nfl_NYG", "home": "nfl_SEA", "vegas_spread": 6.5},
            {"game_id": 1413, "week_label": "Week 14", "kickoff_label": "Sun Dec 13, 2:25 PM MT", "away": "nfl_LAR", "home": "nfl_SF", "vegas_spread": 7.0},
            {"game_id": 1414, "week_label": "Week 14", "kickoff_label": "Sun Dec 13, 6:20 PM MT", "away": "nfl_BUF", "home": "nfl_GB", "vegas_spread": -2.5},
            {"game_id": 1415, "week_label": "Week 14", "kickoff_label": "Mon Dec 14, 6:15 PM MT", "away": "nfl_PIT", "home": "nfl_JAX", "vegas_spread": 1.5},
        ]
    return slates

def run_pipeline():
    now_ts = datetime.now(timezone.utc)
    datasets = build_seed_datasets()
    live_nfl = fetch_nfl_live_metrics()
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("ALTER TABLE game_predictions ADD COLUMN IF NOT EXISTS week_label TEXT DEFAULT 'Week 14'")
    conn.commit()
    latest = {}

    for league, rows in datasets.items():
        computed = []
        for idx, item in enumerate(rows):
            team_key, name, conf, p_col, s_col, off_epa, def_epa, ed_sr, rz_td, havoc, stuff, sack, pressure, pace, rolling = item
            if league == "nfl" and live_nfl is not None:
                off_s, def_s = live_nfl
                abbr = team_key.replace("nfl_", "")
                if abbr in off_s.index:
                    off_epa = round(float(off_s[abbr]), 4)
                if abbr in def_s.index:
                    def_epa = round(float(def_s[abbr]), 4)
            conf_adj = light_conference_adjustment(league, conf)
            rating = compute_composite_power_rating(league, off_epa, def_epa, ed_sr, rz_td, havoc, conf_adj)
            computed.append({
                "team_key": team_key, "league": league, "name": name, "conference": conf,
                "primary_color": p_col, "secondary_color": s_col, "prev_rank": idx + 1,
                "power_rating": rating, "adj_off_epa": round(off_epa, 4), "adj_def_epa": round(def_epa, 4),
                "pass_epa_pct": int(clamp(50 + off_epa * 180, 12, 99)),
                "rush_epa_pct": int(clamp(50 + (off_epa - def_epa * 0.5) * 140, 12, 99)),
                "early_down_sr_pct": ed_sr, "redzone_td_pct": rz_td, "havoc_rate_pct": havoc,
                "stuff_rate_pct": stuff, "sack_rate_pct": sack, "pressure_rate_pct": pressure,
                "conf_adj": conf_adj, "pace_sec_per_play": pace, "rolling_series": rolling,
            })

        computed.sort(key=lambda x: x["power_rating"], reverse=True)
        execute_values(
            cur,
            "INSERT INTO teams (team_key, league, name, conference, primary_color, secondary_color) VALUES %s ON CONFLICT (team_key) DO UPDATE SET name = EXCLUDED.name, conference = EXCLUDED.conference, primary_color = EXCLUDED.primary_color, secondary_color = EXCLUDED.secondary_color",
            [(r["team_key"], r["league"], r["name"], r["conference"], r["primary_color"], r["secondary_color"]) for r in computed],
        )

        rating_rows = []
        for rank_idx, r in enumerate(computed, start=1):
            r["rank"] = rank_idx
            latest[r["team_key"]] = r
            rating_rows.append((
                now_ts, league, r["team_key"], rank_idx, r["prev_rank"], r["prev_rank"] - rank_idx,
                r["power_rating"], r["adj_off_epa"], r["adj_def_epa"], r["pass_epa_pct"], r["rush_epa_pct"],
                r["early_down_sr_pct"], r["redzone_td_pct"], r["havoc_rate_pct"], r["stuff_rate_pct"],
                r["sack_rate_pct"], r["pressure_rate_pct"], r["conf_adj"], r["pace_sec_per_play"], json.dumps(r["rolling_series"]),
            ))
        execute_values(
            cur,
            "INSERT INTO team_ratings_snapshots (as_of_timestamp, league, team_key, rank, prev_rank, rank_delta, power_rating, adj_off_epa, adj_def_epa, pass_epa_pct, rush_epa_pct, early_down_sr_pct, redzone_td_pct, havoc_rate_pct, stuff_rate_pct, sack_rate_pct, pressure_rate_pct, conf_adj, pace_sec_per_play, rolling_series_json) VALUES %s ON CONFLICT (as_of_timestamp, league, team_key) DO UPDATE SET rank = EXCLUDED.rank, power_rating = EXCLUDED.power_rating",
            rating_rows,
            template="(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)",
        )

        slates = fetch_live_or_fallback_slates(league)
        pred_rows = []
        for idx_m, s in enumerate(slates):
            away_k = s['away']
            home_k = s['home']
            team_key_map = {'nfl_WSH': 'nfl_WAS', 'nfl_JAC': 'nfl_JAX'}
            away_k = team_key_map.get(away_k, away_k)
            home_k = team_key_map.get(home_k, home_k)
            if away_k not in latest or home_k not in latest:
                continue
            kickoff = s['kickoff_label']
            vegas_sp = float(s['vegas_spread'])
            week_lbl = s.get('week_label', 'Week 14')
            game_id = s.get('game_id') or f'{league}_g{idx_m+1}'
            home_info = latest.get(home_k, {'power_rating': 50.0, 'pace_sec_per_play': 27.5})
            away_info = latest.get(away_k, {'power_rating': 50.0, 'pace_sec_per_play': 27.5})
            sim = simulate_matchup(
                home_info['power_rating'],
                away_info['power_rating'],
                home_info['pace_sec_per_play'],
                away_info['pace_sec_per_play'],
                vegas_sp,
            )
            pred_rows.append((
                now_ts, league, game_id, week_lbl, kickoff, away_k, home_k,
                sim['pred_away_score'], sim['pred_home_score'],
                sim['model_spread'], vegas_sp, sim['spread_edge'],
                sim['home_win_prob'], json.dumps(sim['margin_hist']),
            ))
        execute_values(
            cur,
            """INSERT INTO game_predictions (
                as_of_timestamp, league, game_id, week_label, kickoff_label, away_team_key, home_team_key,
                pred_away_score, pred_home_score, model_spread, vegas_spread, spread_edge,
                home_win_prob, margin_hist_json
            ) VALUES %s ON CONFLICT (as_of_timestamp, league, game_id) DO UPDATE SET
                week_label = EXCLUDED.week_label,
                kickoff_label = EXCLUDED.kickoff_label,
                away_team_key = EXCLUDED.away_team_key,
                home_team_key = EXCLUDED.home_team_key,
                pred_away_score = EXCLUDED.pred_away_score,
                pred_home_score = EXCLUDED.pred_home_score,
                model_spread = EXCLUDED.model_spread,
                vegas_spread = EXCLUDED.vegas_spread,
                spread_edge = EXCLUDED.spread_edge,
                home_win_prob = EXCLUDED.home_win_prob,
                margin_hist_json = EXCLUDED.margin_hist_json""",
            pred_rows,
            template="(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)",
        )

    conn.commit()
    cur.close()
    conn.close()
    print(f"Pipeline completed at {now_ts.isoformat()}")


if __name__ == "__main__":
    run_pipeline()
