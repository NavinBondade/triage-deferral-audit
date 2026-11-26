"""Export staged clinical text for language-model fine-tuning (system Python; the GPU venv only reads these CSVs).

train : stays from 2008-13 (all critical + a sample of non-critical), 4 stage-texts each
cal   : 2014-16 stays (same order as the walk-forward 'cal' frame)
p4    : 2017-19 stays (same order as the walk-forward 'p4' frame)
Text contains NO ESI acuity and no outcome information. Data stays on this machine.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import baseline as BL  # noqa: E402
from seqtriage import llm  # noqa: E402

N_NEG_TRAIN = 46000
df = pd.read_pickle(ROOT / "data/processed/cohort.pkl")
out = ROOT / "data/processed"


def explode(frame: pd.DataFrame, name: str):
    recs = frame.to_dict("records")
    rows = []
    for i, r in enumerate(recs):
        for s in range(4):
            rows.append((i, s, int(r["critical"]), llm.stage_text(r, s, with_question=False)))
    pd.DataFrame(rows, columns=["row", "stage", "y", "text"]).to_csv(out / f"text_{name}.csv.gz", index=False)
    print(name, len(frame), "stays ->", len(rows), "texts", flush=True)


train = BL.period_frame(df, ["2008 - 2010", "2011 - 2013"], dedup=False)
pos = train[train.critical == 1]
neg = train[train.critical == 0].sample(N_NEG_TRAIN, random_state=0)
train_s = pd.concat([pos, neg]).sample(frac=1.0, random_state=1).reset_index(drop=True)
explode(train_s, "train")
explode(BL.period_frame(df, ["2014 - 2016"], 4).reset_index(drop=True), "cal")
explode(BL.period_frame(df, ["2017 - 2019"], 5).reset_index(drop=True), "p4")
print(pd.read_csv(out / "text_train.csv.gz").groupby("stage").text.apply(lambda s: s.str.split().str.len().mean()).round(1).to_dict(),
      "<- mean words per stage text")
