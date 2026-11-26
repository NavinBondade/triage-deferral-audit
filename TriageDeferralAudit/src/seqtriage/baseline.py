"""Per-stage risk models (gradient boosting on staged features) for walk-forward experiments."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer

from . import data as D


def one_stay_per_patient(d: pd.DataFrame, seed: int) -> pd.DataFrame:
    return d.sample(frac=1.0, random_state=seed).drop_duplicates("subject_id")


def period_frame(df: pd.DataFrame, periods: list[str], seed: int = 0, dedup: bool = True) -> pd.DataFrame:
    d = df[df["eligible"] & df["period"].isin(periods)]
    return one_stay_per_patient(d, seed) if dedup else d


def fit_stage_scores(train: pd.DataFrame, evals: dict[str, pd.DataFrame], max_tokens: int = 150, seed: int = 0):
    """Train one model per stage on `train`; return {name: (scores N x T, y)} for each eval frame."""
    cv = CountVectorizer(binary=True, max_features=max_tokens, token_pattern=r"[a-z]{3,}")
    cv.fit(train["chiefcomplaint"].fillna("").str.lower())
    tok = [f"tok_{t}" for t in cv.get_feature_names_out()]

    def prep(d):
        X = cv.transform(d["chiefcomplaint"].fillna("").str.lower()).toarray().astype(np.float32)
        return pd.concat([d.reset_index(drop=True), pd.DataFrame(X, columns=tok)], axis=1)

    tr = prep(train)
    ev = {k: prep(v) for k, v in evals.items()}
    stage_cols = list(D.stage_columns(tok).values())
    out = {k: np.zeros((len(v), len(stage_cols))) for k, v in ev.items()}
    for i, cols in enumerate(stage_cols):
        clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, max_leaf_nodes=31,
                                             early_stopping=True, validation_fraction=0.1, random_state=seed)
        clf.fit(tr[cols], tr["critical"])
        for k, v in ev.items():
            out[k][:, i] = clf.predict_proba(v[cols])[:, 1]
    return {k: (out[k], ev[k]["critical"].to_numpy()) for k in ev}
