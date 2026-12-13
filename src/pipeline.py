"""Weekly pipeline: download results, rate teams, simulate, record history."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import elo
from data import load_games, mark_final
from simulate import leverage, simulate_season
from teams import NAMES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data"
TEAM = "SF"
COLS = ["playoffs", "division", "bye", "conference", "champion", "mean_wins"]


def completed_week(games: pd.DataFrame, season: int) -> int:
    """Last regular-season week in which every game is final (0 before week 1 ends)."""
    reg = games[(games.season == season) & (games.game_type == "REG")]
    done = reg.groupby("week").final.all()
    weeks = [w for w, ok in done.items() if ok]
    w = 0
    while w + 1 in weeks:
        w += 1
    return w


def as_of(games: pd.DataFrame, season: int, week: int) -> pd.DataFrame:
    """The data as it stood after `week`: later games are treated as unplayed."""
    g = games.copy()
    later = (g.season == season) & ((g.game_type != "REG") | (g.week > week))
    g.loc[later, "final"] = False
    return g


def snapshot(games, season, params, n_sims, seed, market_max_week=None):
    _, rating = elo.run(games, params)
    last = int(games[games.final].season.max())
    rating = elo.carry_into(rating, last, season, params)
    sim = simulate_season(games, season, rating, params, n_sims=n_sims, seed=seed,
                          market_max_week=market_max_week)
    sim["rating"] = rating
    return sim


def run(n_sims: int = 20_000, backfill: bool = False, refresh: bool = True) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    games = mark_final(load_games(refresh=refresh))
    season = int(games.season.max())
    calib_path = OUT / "calibration.json"
    if backfill or not calib_path.exists():
        calib = elo.calibrate(games)
        calib_path.write_text(json.dumps(calib, indent=2))
    calib = json.loads(calib_path.read_text())
    params = elo.EloParams(k=calib["k"], hfa=calib["hfa"])

    week = completed_week(games, season)
    hist_path = OUT / "history.csv"
    hist = pd.read_csv(hist_path) if hist_path.exists() else pd.DataFrame()
    weeks = range(0, week + 1) if backfill else [week]
    rows = []
    for w in weeks:
        if not hist.empty and ((hist.season == season) & (hist.week == w)).any() and not backfill:
            continue
        sim = snapshot(as_of(games, season, w), season, params, n_sims=n_sims // 2, seed=w,
                       market_max_week=w + 1)
        t = sim["table"]
        for team in t.index:
            rows.append({"season": season, "week": w, "team": team, **t.loc[team, COLS].to_dict()})
        print(f"week {w}: {TEAM} playoffs {t.loc[TEAM, 'playoffs']:.1%}, SB {t.loc[TEAM, 'champion']:.1%}")
    if rows:
        new = pd.DataFrame(rows)
        if not hist.empty:
            hist = hist[~((hist.season == season) & hist.week.isin(new.week.unique()))]
        hist = pd.concat([hist, new]).sort_values(["season", "week", "team"])
        hist.to_csv(hist_path, index=False, float_format="%.4f")

    # Current snapshot uses every final game, including a week still in progress.
    sim = snapshot(games, season, params, n_sims=n_sims, seed=999)
    t = sim["table"]
    reg = sim["reg"]
    ratings = pd.Series(sim["rating"], index=t.index)
    latest = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "season": season, "completed_week": week, "n_sims": n_sims,
        "games_final": int(reg.final.sum()), "games_total": len(reg),
        "team": TEAM,
        "teams": [{"team": k, "name": NAMES[k], "elo": round(float(ratings[k]), 1),
                   **{c: round(float(t.loc[k, c]), 4) for c in COLS},
                   "wins": int(t.loc[k, "current_wins"]), "losses": int(t.loc[k, "current_losses"]),
                   "conf": t.loc[k, "conference_name"], "div": t.loc[k, "division_name"]}
                  for k in t.index],
        "seeds": {k: [round(float(x), 4) for x in v] for k, v in sim["seeds"].iterrows()},
        "wins_dist": [round(float(x), 4) for x in sim["wins_dist"].loc[TEAM]],
        "next_games": leverage(sim, TEAM),
        "calibration": {k: v for k, v in calib.items() if k != "grid"},
    }
    (OUT / "latest.json").write_text(json.dumps(latest, indent=2, default=str))
    return latest


if __name__ == "__main__":
    import sys
    run(backfill="--backfill" in sys.argv, refresh="--offline" not in sys.argv)
