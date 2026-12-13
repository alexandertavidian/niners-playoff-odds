"""Elo ratings for every NFL team, game by game since 1999.

The design follows the well-known NFL Elo approach: ratings move after each game by
K times the surprise, scaled up for bigger margins of victory (with a correction
so favourites' blowouts don't inflate ratings), home field is worth a fixed number
of points, and each team regresses a third of the way to average between seasons.
K and the home-field value are chosen by minimizing the Brier score on past seasons.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from teams import TEAMS, IDX

MEAN = 1505.0
SPREAD_SD = 13.45  # points; converts a betting spread to a win probability


@dataclass
class EloParams:
    k: float = 20.0
    hfa: float = 48.0
    revert: float = 1 / 3


def win_prob(diff):
    """Probability the first team wins given its Elo edge (home field already added)."""
    return 1 / (1 + 10 ** (-np.asarray(diff, float) / 400))


def spread_prob(spread):
    """Home win probability implied by a point spread (positive = home favoured)."""
    return norm.cdf(np.asarray(spread, float) / SPREAD_SD)


def mov_multiplier(point_diff, elo_diff_winner):
    return np.log(abs(point_diff) + 1) * 2.2 / (elo_diff_winner * 0.001 + 2.2)


def run(games: pd.DataFrame, params: EloParams = EloParams()):
    """Rate every final game in order. Returns per-game pre-game probabilities and
    the ratings after the last final game."""
    g = games[games.final].sort_values(["season", "kickoff_utc", "game_id"])
    rating = np.full(len(TEAMS), MEAN)
    season = None
    probs = np.empty(len(g))
    for i, row in enumerate(g.itertuples(index=False)):
        if row.season != season:
            if season is not None:
                rating = rating + params.revert * (MEAN - rating)
            season = row.season
        h, a = IDX[row.home_team], IDX[row.away_team]
        hfa = 0.0 if row.location == "Neutral" else params.hfa
        diff = rating[h] + hfa - rating[a]
        p = win_prob(diff)
        probs[i] = p
        margin = row.home_score - row.away_score
        result = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
        winner_edge = diff if margin > 0 else -diff
        mult = mov_multiplier(margin, winner_edge) if margin != 0 else 1.0
        shift = params.k * mult * (result - p)
        rating[h] += shift
        rating[a] -= shift
    out = g.assign(elo_prob=probs)
    return out, rating


def carry_into(rating: np.ndarray, last_season: int, season: int, params: EloParams) -> np.ndarray:
    """Apply the off-season regression if the target season has not started yet."""
    if season > last_season:
        return rating + params.revert * (MEAN - rating)
    return rating


def brier(df: pd.DataFrame, col: str) -> float:
    y = (df.home_score > df.away_score).astype(float)
    y[df.home_score == df.away_score] = 0.5
    return float(np.mean((df[col] - y) ** 2))


def calibrate(games: pd.DataFrame, seasons=range(2005, 2026)) -> dict:
    """Grid-search K and home field on past seasons; compare with the betting market."""
    best = None
    grid = []
    for k in [16, 20, 24, 28]:
        for hfa in [24, 36, 48, 60]:
            scored, _ = run(games, EloParams(k=k, hfa=hfa))
            test = scored[scored.season.isin(seasons)]
            b = brier(test, "elo_prob")
            grid.append({"k": k, "hfa": hfa, "brier": b})
            if best is None or b < best[0]:
                best = (b, k, hfa, test)
    b, k, hfa, test = best
    market = test.dropna(subset=["spread_line"]).assign(mkt_prob=lambda d: spread_prob(d.spread_line))
    picks = lambda d, c: float(((d[c] > 0.5) == (d.home_score > d.away_score)).mean())  # noqa: E731
    return {
        "k": k, "hfa": hfa, "brier_elo": b,
        "brier_market": brier(market, "mkt_prob"), "brier_coinflip": 0.25,
        "accuracy_elo": picks(test, "elo_prob"), "accuracy_market": picks(market, "mkt_prob"),
        "n_games": len(test), "seasons": f"{min(seasons)}-{max(seasons)}", "grid": grid,
    }
