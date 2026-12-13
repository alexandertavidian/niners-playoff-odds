import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import elo  # noqa: E402
from data import load_games, mark_final  # noqa: E402
from pipeline import as_of, completed_week, snapshot  # noqa: E402
from teams import CONFERENCE_OF, TEAMS  # noqa: E402


def test_win_prob_is_symmetric():
    for d in [0, 50, 200, -120]:
        assert elo.win_prob(d) + elo.win_prob(-d) == pytest.approx(1.0)
    assert elo.win_prob(0) == pytest.approx(0.5)
    assert elo.win_prob(100) > 0.6


def test_spread_prob():
    assert elo.spread_prob(0) == pytest.approx(0.5)
    assert 0.57 < elo.spread_prob(3) < 0.61  # a 3-point favourite wins about 59% of the time


def test_live_game_is_not_final():
    df = pd.DataFrame({"home_score": [21.0, 14.0, np.nan],
                       "kickoff_utc": pd.to_datetime(["2026-12-13 18:00", "2026-12-13 21:00", "2026-12-12 18:00"], utc=True)})
    now = datetime(2026, 12, 13, 23, 30, tzinfo=timezone.utc)
    assert mark_final(df, now).final.tolist() == [True, False, False]


def test_32_teams_16_per_conference():
    assert len(TEAMS) == 32
    assert sum(CONFERENCE_OF[t] == "NFC" for t in TEAMS) == 16


@pytest.fixture(scope="module")
def games():
    return mark_final(load_games(refresh=False))


def test_simulation_is_consistent(games):
    season = int(games.season.max())
    week = completed_week(games, season)
    sim = snapshot(as_of(games, season, week), season, elo.EloParams(), n_sims=400, seed=1, market_max_week=week + 1)
    t = sim["table"]
    # exactly 7 playoff teams and one champion per conference in every simulation
    for conf in ["NFC", "AFC"]:
        assert t.loc[t.conference_name == conf, "playoffs"].sum() == pytest.approx(7.0)
        assert t.loc[t.conference_name == conf, "bye"].sum() == pytest.approx(1.0)
        assert t.loc[t.conference_name == conf, "conference"].sum() == pytest.approx(1.0)
    assert t.champion.sum() == pytest.approx(1.0)
    assert (t.bye <= t.division + 1e-9).all() and (t.division <= t.playoffs + 1e-9).all()
    seeds = sim["seeds"]
    assert np.allclose(seeds.sum(axis=1), t.playoffs, atol=1e-9)


def test_elo_beats_coin_flip(games):
    c = elo.calibrate(games, seasons=range(2019, 2022))
    assert c["brier_elo"] < 0.24 and c["brier_market"] < c["brier_coinflip"]
