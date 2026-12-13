"""README figures from the files the pipeline writes."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from teams import NINERS_GOLD, NINERS_RED  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data"
IMG = ROOT / "docs" / "img"
INK = "#1b1212"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left", "axes.titleweight": "bold",
                     "axes.titlesize": 14, "figure.dpi": 150})


def trend(hist, latest):
    sf = hist[(hist.team == "SF") & (hist.season == latest["season"])].sort_values("week")
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for col, c, lab, lw in [("playoffs", NINERS_RED, "Make playoffs", 3), ("bye", NINERS_GOLD, "No. 1 seed and bye", 3),
                            ("champion", INK, "Win Super Bowl", 2)]:
        ax.plot(sf.week, sf[col], color=c, lw=lw, marker="o", ms=4)
        last = sf.iloc[-1]
        ax.annotate(f"{lab}  {last[col]:.0%}", (last.week, last[col]), xytext=(8, 0), textcoords="offset points",
                    va="center", color=c, fontweight="bold", fontsize=10)
    ax.set_ylim(0, 1.04)
    ax.set_xlim(-0.3, sf.week.max() + 4.2)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xticks(range(0, int(sf.week.max()) + 1))
    ax.set_xticklabels(["Start"] + [str(w) for w in range(1, int(sf.week.max()) + 1)])
    ax.set_xlabel("After week")
    ax.grid(axis="y", color="#e6ddd0")
    ax.set_title(f"49ers odds through week {int(sf.week.max())}, {latest['season']}", pad=22)
    fig.tight_layout()
    ax.text(0, 1.035, "Each point is a fresh simulation using only the results known that week",
            transform=ax.transAxes, fontsize=10, color="#6b5f57")
    fig.savefig(IMG / "sf_trend.png", bbox_inches="tight")
    plt.close(fig)


def conference(latest, conf="NFC"):
    t = pd.DataFrame(latest["teams"])
    t = t[t.conf == conf].sort_values("playoffs")
    t = t[t.playoffs >= 0.005]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(t) + 1.3))
    colors = [NINERS_RED if x == "SF" else "#c9bfb2" for x in t.team]
    ax.barh(t.name + "  (" + t.wins.astype(str) + "-" + t.losses.astype(str) + ")", t.playoffs, color=colors, height=0.62)
    ax.barh(t.name + "  (" + t.wins.astype(str) + "-" + t.losses.astype(str) + ")", t.champion, color=NINERS_GOLD, height=0.62)
    for i, (p, c) in enumerate(zip(t.playoffs, t.champion)):
        ax.text(p + 0.01, i, f"{p:.0%}", va="center", fontsize=9)
    ax.set_xlim(0, 1.1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title(f"{conf} playoff chances (gold: Super Bowl chances)", pad=12)
    ax.grid(axis="x", color="#e6ddd0")
    fig.tight_layout()
    fig.savefig(IMG / f"{conf.lower()}_odds.png", bbox_inches="tight")
    plt.close(fig)


def main():
    IMG.mkdir(parents=True, exist_ok=True)
    latest = json.loads((DATA / "latest.json").read_text())
    hist = pd.read_csv(DATA / "history.csv")
    trend(hist, latest)
    conference(latest, "NFC")


if __name__ == "__main__":
    main()
