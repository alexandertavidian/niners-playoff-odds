"""Monte Carlo simulation of the rest of an NFL season and the playoffs.

Each simulated season plays every remaining game, ranks the divisions and the
wild-card race with NFL tiebreakers, seeds seven teams per conference, and plays
the bracket (with re-seeding) through the Super Bowl. Game probabilities come
from the betting spread when one is posted and from Elo otherwise; Elo ratings
update inside each simulated season ("hot" simulation), so a team that keeps
winning in a simulation is treated as stronger in its later games.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from elo import EloParams, spread_prob, win_prob
from teams import CONFERENCE_OF, DIVISION_OF, DIVISIONS, IDX, TEAMS

N = len(TEAMS)
CONF = np.array([CONFERENCE_OF[t] for t in TEAMS])
DIV = np.array([DIVISION_OF[t] for t in TEAMS])


def _game_arrays(reg: pd.DataFrame):
    h = reg.home_team.map(IDX).to_numpy()
    a = reg.away_team.map(IDX).to_numpy()
    same_div = DIV[h] == DIV[a]
    same_conf = CONF[h] == CONF[a]
    return h, a, same_div, same_conf


def simulate_season(games: pd.DataFrame, season: int, rating: np.ndarray, params: EloParams,
                    n_sims: int = 10_000, seed: int = 0, market_max_week: int | None = None) -> dict:
    """market_max_week: use betting lines only up to this week (None = every posted line).
    Backfilled history passes the next week only, which is all a bettor would have seen."""
    rng = np.random.default_rng(seed)
    reg = games[(games.season == season) & (games.game_type == "REG")].sort_values("kickoff_utc")
    reg = reg.reset_index(drop=True)
    h, a, same_div, same_conf = _game_arrays(reg)
    G = len(reg)

    # Results matrix: 1 = home win, 0 = away win, 0.5 = tie. Known games are fixed.
    R = np.empty((n_sims, G))
    done = reg.final.to_numpy()
    actual = np.where(reg.home_score > reg.away_score, 1.0,
                      np.where(reg.home_score < reg.away_score, 0.0, 0.5))
    R[:, done] = actual[done]

    elo = np.tile(rating, (n_sims, 1))
    neutral = (reg.location == "Neutral").to_numpy()
    spread = reg.spread_line.to_numpy().astype(float)
    if market_max_week is not None:
        spread[reg.week.to_numpy() > market_max_week] = np.nan
    for j in np.where(~done)[0]:
        hfa = 0.0 if neutral[j] else params.hfa
        p_elo = win_prob(elo[:, h[j]] + hfa - elo[:, a[j]])
        if not np.isnan(spread[j]):
            # Shift the Elo probability so its average matches the market's line.
            p = np.clip(p_elo - p_elo.mean() + spread_prob(spread[j]), 0.01, 0.99)
        else:
            p = p_elo
        res = (rng.random(n_sims) < p).astype(float)
        R[:, j] = res
        shift = params.k * (res - p)
        elo[:, h[j]] += shift
        elo[:, a[j]] -= shift

    # Standings, vectorized across simulations.
    Ah = np.zeros((G, N)); Ah[np.arange(G), h] = 1
    Aa = np.zeros((G, N)); Aa[np.arange(G), a] = 1
    wins = R @ Ah + (1 - R) @ Aa
    games_played = (Ah + Aa).sum(0)
    pct = wins / games_played
    dw = (R * same_div) @ Ah + ((1 - R) * same_div) @ Aa
    dpct = dw / np.maximum((same_div[:, None] * (Ah + Aa)).sum(0), 1)
    cw = (R * same_conf) @ Ah + ((1 - R) * same_conf) @ Aa
    cpct = cw / np.maximum((same_conf[:, None] * (Ah + Aa)).sum(0), 1)
    sov = ((R * pct[:, a]) @ Ah + ((1 - R) * pct[:, h]) @ Aa) / np.maximum(wins, 1)

    post = games[(games.season == season) & (games.game_type != "REG") & games.final]
    actual_winner = {frozenset((IDX[r.home_team], IDX[r.away_team])):
                     IDX[r.home_team] if r.home_score > r.away_score else IDX[r.away_team]
                     for r in post.itertuples()}

    pair_games: dict[tuple[int, int], list[int]] = {}
    for j in range(G):
        pair_games.setdefault((min(h[j], a[j]), max(h[j], a[j])), []).append(j)

    counts = {k: np.zeros(N) for k in ["playoffs", "division", "bye", "conference", "champion"]}
    seed_counts = np.zeros((N, 7))
    win_hist = np.zeros((N, 18))
    made = np.zeros((n_sims, N), bool)
    got_bye = np.zeros((n_sims, N), bool)
    won_sb = np.zeros((n_sims, N), bool)
    for s in range(n_sims):
        noise = rng.random(N)

        def h2h(group):
            out = []
            for t in group:
                w = n = 0.0
                for o in group:
                    if o == t:
                        continue
                    for j in pair_games.get((min(t, o), max(t, o)), []):
                        r = R[s, j] if h[j] == t else 1 - R[s, j]
                        w += r
                        n += 1
                out.append(w / n if n else 0.5)
            return out

        def order(group, division_race):
            """NFL-style ordering: record, then head-to-head, division record (division
            races), conference record, strength of victory, then a coin flip."""
            group = sorted(group, key=lambda t: -pct[s, t])
            out, i = [], 0
            while i < len(group):
                tied = [t for t in group[i:] if abs(pct[s, t] - pct[s, group[i]]) < 1e-9]
                if len(tied) > 1:
                    hh = dict(zip(tied, h2h(tied)))
                    tied = sorted(tied, key=lambda t: (-hh[t], -(dpct[s, t] if division_race else 0),
                                                       -cpct[s, t], -sov[s, t], noise[t]))
                out += tied
                i += len(tied)
            return out

        conf_seeds = {}
        for conf in ["AFC", "NFC"]:
            leaders = []
            for dname, teams in DIVISIONS.items():
                if dname.startswith(conf):
                    ranked = order([IDX[t] for t in teams], True)
                    leaders.append(ranked[0])
                    counts["division"][ranked[0]] += 1
            leaders = order(leaders, False)
            others = [i for i in range(N) if CONF[i] == conf and i not in leaders]
            wild = order(others, False)[:3]
            seeds = leaders + wild
            conf_seeds[conf] = seeds
            for k, t in enumerate(seeds):
                counts["playoffs"][t] += 1
                made[s, t] = True
                seed_counts[t, k] += 1
            counts["bye"][seeds[0]] += 1
            got_bye[s, seeds[0]] = True

        # Playoffs: higher seed hosts; NFL re-seeds after the wild-card round.
        e = elo[s]

        def play(home, away, neutral=False):
            known = actual_winner.get(frozenset((home, away)))
            if known is not None:  # playoff game already played
                return known
            p = win_prob(e[home] + (0 if neutral else params.hfa) - e[away])
            return home if rng.random() < p else away

        champs = {}
        for conf, seeds in conf_seeds.items():
            alive = [seeds[0]] + [play(seeds[i], seeds[7 - i]) for i in (1, 2, 3)]
            alive.sort(key=seeds.index)
            alive = [play(alive[0], alive[3]), play(alive[1], alive[2])]
            alive.sort(key=seeds.index)
            champs[conf] = play(alive[0], alive[1])
            counts["conference"][champs[conf]] += 1
        sb_winner = play(champs["AFC"], champs["NFC"], neutral=True)
        counts["champion"][sb_winner] += 1
        won_sb[s, sb_winner] = True
        for t in range(N):
            win_hist[t, min(int(round(wins[s, t])), 17)] += 1

    table = pd.DataFrame({k: v / n_sims for k, v in counts.items()}, index=TEAMS)
    table["mean_wins"] = wins.mean(0)
    table["conference_name"] = [CONFERENCE_OF[t] for t in TEAMS]
    table["division_name"] = [DIVISION_OF[t] for t in TEAMS]
    table["current_wins"] = [((reg.home_team == t) & done & (reg.home_score > reg.away_score)).sum()
                             + ((reg.away_team == t) & done & (reg.away_score > reg.home_score)).sum()
                             for t in TEAMS]
    table["current_losses"] = [((reg.home_team == t) & done & (reg.home_score < reg.away_score)).sum()
                               + ((reg.away_team == t) & done & (reg.away_score < reg.home_score)).sum()
                               for t in TEAMS]
    return {"table": table, "seeds": pd.DataFrame(seed_counts / n_sims, index=TEAMS,
                                                    columns=[f"seed_{i}" for i in range(1, 8)]),
            "wins_dist": pd.DataFrame(win_hist / n_sims, index=TEAMS),
            "results": R, "reg": reg, "made": made, "bye": got_bye, "won_sb": won_sb}


def leverage(sim: dict, team: str, n_games: int = 3) -> list[dict]:
    """Playoff and bye odds if the team wins or loses each of its next games."""
    reg, R = sim["reg"], sim["results"]
    t = IDX[team]
    upcoming = reg[(~reg.final) & ((reg.home_team == team) | (reg.away_team == team))].head(n_games)
    out = []
    for j, row in upcoming.iterrows():
        home = row.home_team == team
        won = R[:, j] == (1.0 if home else 0.0)
        rec = {"week": int(row.week), "opponent": row.away_team if home else row.home_team,
               "home": bool(home), "gameday": row.gameday, "p_win": float(won.mean())}
        for key in ["made", "bye", "won_sb"]:
            col = sim[key][:, t]
            rec[f"{key}_if_win"] = float(col[won].mean()) if won.any() else float("nan")
            rec[f"{key}_if_loss"] = float(col[~won].mean()) if (~won).any() else float("nan")
        out.append(rec)
    return out
