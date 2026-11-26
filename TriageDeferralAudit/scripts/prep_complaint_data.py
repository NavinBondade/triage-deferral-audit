"""Export chief-complaint-only text (the one genuine free-text field) for text-only models. System Python.
complaint_train.csv.gz (2008-13, all stays), complaint_cal.csv.gz (2014-16), complaint_p4.csv.gz (2017-19): columns row, y, text.
Row order matches the walk-forward frames (period_frame seeds 4 and 5)."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import baseline as BL  # noqa: E402

D = ROOT / "data/processed"
df = pd.read_pickle(D / "cohort.pkl")
frames = {"train": BL.period_frame(df, ["2008 - 2010", "2011 - 2013"], dedup=False).reset_index(drop=True),
          "cal": BL.period_frame(df, ["2014 - 2016"], 4).reset_index(drop=True),
          "p4": BL.period_frame(df, ["2017 - 2019"], 5).reset_index(drop=True)}
for k, f in frames.items():
    t = f["chiefcomplaint"].fillna("").astype(str).str.strip().replace("", "unknown")
    pd.DataFrame({"row": range(len(f)), "y": f["critical"].astype(int), "text": t}).to_csv(D / f"complaint_{k}.csv.gz", index=False)
    print(k, len(f), "stays; unique complaints", t.nunique(), "; mean words", round(t.str.split().str.len().mean(), 2))
