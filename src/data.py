"""Load every NFL game since 1999 from nflverse (public, updated during the season)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from teams import RELOCATED

GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
CACHE = Path(__file__).resolve().parents[1] / "data" / "games.csv"
ET = ZoneInfo("America/New_York")


def load_games(refresh: bool = True) -> pd.DataFrame:
    """Download the schedule and results; fall back to the cached copy if offline."""
    CACHE.parent.mkdir(exist_ok=True)
    if refresh or not CACHE.exists():
        try:
            df = pd.read_csv(GAMES_URL)
            df.to_csv(CACHE, index=False)
        except Exception:  # noqa: BLE001 - offline: use the last good copy
            if not CACHE.exists():
                raise
    df = pd.read_csv(CACHE)
    for col in ["home_team", "away_team"]:
        df[col] = df[col].replace(RELOCATED)
    kickoff = pd.to_datetime(df.gameday + " " + df.gametime.fillna("13:00"))
    df["kickoff_utc"] = kickoff.dt.tz_localize(ET, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    return df


def mark_final(df: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """A game counts as final once it has a score and kicked off more than 4.5 hours ago.

    The second condition keeps a live score from being read as a result.
    """
    now = now or datetime.now(timezone.utc)
    df = df.copy()
    df["final"] = df.home_score.notna() & (df.kickoff_utc < pd.Timestamp(now) - timedelta(hours=4.5))
    return df
