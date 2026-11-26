"""Shared context for the audit scripts: 2014-16 / 2017-19 frames, subgroup attributes, stage scores per scorer."""
from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import baseline as BL

ROOT = Path(__file__).resolve().parents[2]
NAMED = re.compile(r"\b(?:cva|sah|ich|sdh|arrest|stemi|nstemi|dka|sepsis|stroke|hemorrhage|bleed|gib|overdose|gunshot|stab|seizure|"
                   r"unresponsive|transfer|intubat\w*|hypox\w*|bradycardia|tachycardia|respiratory|code)\b", re.I)
SPEC_GROUPS = ["named emergency term", "3+ words, no named term", "2 words", "1 word / empty"]


def attributes(p: pd.DataFrame) -> dict:
    txt = p["chiefcomplaint"].fillna("").str.lower()
    nw = txt.str.findall(r"[a-z]+").str.len().to_numpy()
    named = txt.str.contains(NAMED).to_numpy()
    return {
        "arrival": np.where(p["arrival_transport"].isin(["AMBULANCE", "WALK IN"]), p["arrival_transport"], "Other"),
        "age band": pd.cut(p["age"], [0, 40, 65, 80, 200], right=False, labels=["<40", "40-64", "65-79", "80+"]).astype(str).to_numpy(),
        "sex": p["gender"].map({"M": "Male", "F": "Female"}).fillna("?").to_numpy(),
        "specificity": np.where(named, SPEC_GROUPS[0], np.where(nw >= 3, SPEC_GROUPS[1], np.where(nw == 2, SPEC_GROUPS[2], SPEC_GROUPS[3]))),
    }


def context():
    df = pd.read_pickle(ROOT / "data/processed/cohort.pkl")
    p3 = BL.period_frame(df, ["2014 - 2016"], 4).reset_index(drop=True)
    p4 = BL.period_frame(df, ["2017 - 2019"], 5).reset_index(drop=True)
    return p3, p4, attributes(p4)


def staged_scores() -> dict:
    """name -> (S_cal, y_cal, S_p4, y_p4), staged scorers, seed 0."""
    F = pickle.load(open(ROOT / "data/processed/walkforward_scores.pkl", "rb"))
    out = {"GBM": (*F["B"]["cal"], *F["B"]["p4"])}
    z = np.load(ROOT / "outputs/scores_clinicalbert.npz")
    out["Bio_ClinicalBERT"] = (z["S_cal"], z["y_cal"], z["S_p4"], z["y_p4"])
    return out
