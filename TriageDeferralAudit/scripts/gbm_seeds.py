"""Extra random seeds for the gradient-boosting scorer (walk-forward fold B), for seed-variance comparison. CPU only.
Saves outputs/scores_gbm_s<seed>.npz in the same format as the fine-tuned models (S_cal, y_cal, S_p4, y_p4).
Seed 0 is the walk-forward scores already in data/processed/walkforward_scores.pkl."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import baseline as BL  # noqa: E402

df = pd.read_pickle(ROOT / "data/processed/cohort.pkl")
train = BL.period_frame(df, ["2008 - 2010", "2011 - 2013"], dedup=False)
evals = {"cal": BL.period_frame(df, ["2014 - 2016"], 4), "p4": BL.period_frame(df, ["2017 - 2019"], 5)}
for seed in (1, 2):
    res = BL.fit_stage_scores(train, evals, seed=seed)
    np.savez(ROOT / f"outputs/scores_gbm_s{seed}.npz", S_cal=res["cal"][0], y_cal=res["cal"][1], S_p4=res["p4"][0], y_p4=res["p4"][1])
    print("saved gbm seed", seed, flush=True)
