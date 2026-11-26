"""Controlled text/feature edits for probing scorers.

1. Counterfactual evidence flips: change ONLY the newest stage's vital signs to clearly abnormal ("bad") or clearly normal
   ("good") values. A scorer that integrates evidence should raise risk for bad and lower it for good.
2. Linguistic perturbations of the chief complaint that do not change its meaning: upper-casing, abbreviation expansion /
   contraction, typos, reordering of the listed complaints.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

ABBR = {"n/v/d": "nausea vomiting diarrhea", "n/v": "nausea vomiting", "abd": "abdominal", "sob": "shortness of breath",
        "cp": "chest pain", "etoh": "alcohol intoxication", "mvc": "motor vehicle collision", "htn": "hypertension",
        "ams": "altered mental status", "loc": "loss of consciousness", "uti": "urinary tract infection",
        "dib": "difficulty breathing", "gib": "gastrointestinal bleed", "dka": "diabetic ketoacidosis", "cva": "stroke",
        "sah": "subarachnoid hemorrhage", "ich": "intracranial hemorrhage", "sdh": "subdural hematoma"}
_ABBR_RE = [(re.compile(r"(?<![a-z/])" + re.escape(k) + r"(?![a-z/])", re.I), v)
            for k, v in sorted(ABBR.items(), key=lambda kv: -len(kv[0]))]
CONTRACT = [("shortness of breath", "sob"), ("abdominal pain", "abd pain"), ("chest pain", "cp"),
            ("altered mental status", "ams"), ("nausea and vomiting", "n/v"), ("difficulty breathing", "dib")]
COMPLAINT_VARIANTS = ["clean", "upper", "abbr_expand", "abbr_contract", "typo", "reorder"]


def perturb(text, kind: str, rng: np.random.Generator):
    if not isinstance(text, str) or kind == "clean":
        return text
    if kind == "upper":
        return text.upper()
    if kind == "abbr_expand":
        for pat, rep in _ABBR_RE:
            text = pat.sub(rep, text)
        return text
    if kind == "abbr_contract":
        for phrase, ab in CONTRACT:
            text = re.sub(re.escape(phrase), ab, text, flags=re.I)
        return text
    if kind == "typo":
        out = []
        for w in text.split(" "):
            if len(w) >= 4 and w.isalpha() and rng.random() < 0.25:
                pos = int(rng.integers(1, len(w) - 1))
                w = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2:] if rng.random() < 0.5 else w[:pos] + w[pos + 1:]
            out.append(w)
        return " ".join(out)
    if kind == "reorder":
        items = [t.strip() for t in text.split(",")]
        rng.shuffle(items)
        return ", ".join(items)
    raise ValueError(kind)


_TRI = {"bad": dict(heartrate=135, sbp=72, dbp=40, resprate=30, o2sat=85),
        "good": dict(heartrate=76, sbp=124, dbp=76, resprate=16, o2sat=98)}


def _window(prefix, kind):
    bad = {"heartrate_last": 135, "sbp_last": 72, "o2sat_last": 85, "resprate_last": 30}
    good = {"heartrate_last": 76, "sbp_last": 124, "o2sat_last": 98, "resprate_last": 16}
    ext_bad = {"sbp_min": 68, "hr_max": 140, "o2_min": 82}
    ext_good = {"sbp_min": 118, "hr_max": 82, "o2_min": 96}
    d = {**(bad if kind == "bad" else good), **(ext_bad if kind == "bad" else ext_good)}
    return {f"{prefix}_{k}": v for k, v in d.items()}


VALUES = {1: _TRI, 2: {k: _window("h1", k) for k in ("bad", "good")}, 3: {k: _window("h3", k) for k in ("bad", "good")}}
REQUIRED = {1: ["heartrate", "sbp", "resprate", "o2sat"],
            2: ["h1_heartrate_last", "h1_sbp_last", "h1_o2sat_last", "h1_resprate_last"],
            3: ["h3_heartrate_last", "h3_sbp_last", "h3_o2sat_last", "h3_resprate_last"]}


def cf_applicable(rec: dict, stage: int) -> bool:
    if stage == 2 and not rec["h1_n"] > 0:
        return False
    if stage == 3 and not rec["h3_n"] > 0:
        return False
    return all(not pd.isna(rec[k]) for k in REQUIRED[stage])


def cf_edit(rec: dict, stage: int, kind: str) -> dict:
    new = dict(rec)
    new.update(VALUES[stage][kind])
    return new
