# 49ers Playoff Odds

**Live forecast: [alexandertavidian.github.io/niners-playoff-odds](https://alexandertavidian.github.io/niners-playoff-odds/)**

A weekly NFL playoff forecast built around the San Francisco 49ers. Every Tuesday a GitHub Action downloads the latest scores, re-rates all 32 teams, plays out the rest of the season 20,000 times with the real NFL tiebreakers and playoff bracket, and commits the new odds to the dashboard.

![49ers odds by week](docs/img/sf_trend.png)

## What it answers

- **What are the 49ers' chances** of making the playoffs, earning the No. 1 seed and the bye, winning the NFC and winning the Super Bowl?
- **What is each upcoming game worth?** For the next three games the simulation splits every outcome by win or loss, so you can see that, for example, beating the Rams moves the bye from 69% to 94%.
- **How did the odds move** week by week? Each point on the chart is a fresh simulation using only the results that were known at the time, so the history isn't rewritten with hindsight.
- **Where do they finish?** Seed and win-total distributions, plus odds for every team in both conferences.

![NFC playoff chances](docs/img/nfc_odds.png)

## How it works

| Step | What happens | Code |
|---|---|---|
| Data | Every game since 1999 from the public [nflverse](https://github.com/nflverse/nfldata) schedule file, with relocated franchises mapped to their current team. A game only counts once it has a score and kicked off more than 4.5 hours ago, so a live score is never read as a result. | `src/data.py` |
| Ratings | Elo with a margin-of-victory multiplier, home-field advantage and a one-third pull back to average between seasons. K and home-field advantage are chosen by grid search on 2005-2025. | `src/elo.py` |
| Game odds | The coming week's games use the betting market's point spread, converted to a win probability with a normal curve (SD 13.45 points). Later games use Elo. | `src/elo.py` |
| Season | 20,000 simulated seasons, fully vectorized in NumPy. Ratings update inside each simulation, so a team that gets hot stays hot. | `src/simulate.py` |
| Standings | NFL tiebreakers in order: head-to-head, division record, conference record, strength of victory, then a coin flip. Four division winners plus three wild cards per conference. | `src/simulate.py` |
| Playoffs | 7-team bracket with a bye for the No. 1 seed and reseeding after each round. Playoff games already played are honored. | `src/simulate.py` |
| Leverage | Each simulation is split on the result of the 49ers' next three games to show the swing in playoff, bye and title odds. | `src/simulate.py` |
| Automation | `.github/workflows/update.yml` runs `update.py` and the tests every Tuesday and commits the new numbers. | `update.py` |

## How good is it?

Tested on every regular-season and playoff game from 2005 to 2025 (5,698 games), scoring each probability with the Brier score (lower is better):

| Forecast | Brier score | Picks the winner |
|---|---|---|
| Coin flip | 0.250 | 50.0% |
| This Elo model | 0.219 | 64.6% |
| Betting market spread | 0.211 | 66.7% |

The market is the sharper forecast for a single game, which is why the simulation uses it for the coming week. Elo does the work further out, where no spreads exist yet.

## Run it yourself

```bash
pip install -r requirements.txt
python update.py              # download results, simulate, redraw figures
python update.py --backfill   # also rebuild the week-by-week history and recalibrate Elo
python -m pytest -q tests     # checks: 7 playoff teams per conference, one champion, sane odds
```

To follow another team, change `TEAM` in `src/pipeline.py` and in `docs/index.html`.

## Repository layout

```
src/        data loading, Elo, season simulation, weekly pipeline, figures
docs/       the dashboard (GitHub Pages) and the JSON/CSV it reads
tests/      model and simulation checks
update.py   the weekly entry point the GitHub Action runs
```

Fan project for learning and fun. Not affiliated with the NFL or the San Francisco 49ers.

Built by [Alexander Tavidian](https://alexandertavidian.github.io/).
