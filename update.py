"""Run the weekly update: python update.py [--backfill] [--offline]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import figures  # noqa: E402
import pipeline  # noqa: E402

if __name__ == "__main__":
    latest = pipeline.run(backfill="--backfill" in sys.argv, refresh="--offline" not in sys.argv)
    figures.main()
    sf = next(t for t in latest["teams"] if t["team"] == "SF")
    print(f"49ers {sf['wins']}-{sf['losses']}: playoffs {sf['playoffs']:.1%}, "
          f"No. 1 seed {sf['bye']:.1%}, Super Bowl {sf['champion']:.1%}")
