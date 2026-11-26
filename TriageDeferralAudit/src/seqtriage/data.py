"""Cohort, outcome labels, temporal splits and staged features from MIMIC-IV-ED + MIMIC-IV.

Primary label `critical` (outcome based, NOT the nurse's ESI score):
    ICU admission within `icu_hours` of ED arrival, OR death in the ED,
    OR in-hospital death within `death_hours` of ED arrival.
Secondary `critical_hosp`: any ICU stay or in-hospital death in the linked admission.

Known limitation: patients sent home have outcome 0 unless they died in the ED;
bounce-backs after discharge are not observed here.

Stages (information available at each step; ESI `acuity` is never a feature):
    S0 complaint + age + sex + arrival mode
    S1 + triage vital signs and pain
    S2 + vital signs charted in the first hour
    S3 + vital signs charted in the first 3 hours + medications dispensed (Pyxis) in 3 hours
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

STAGE_NAMES = ["S0_complaint", "S1_triage", "S2_first_hour", "S3_three_hours"]
VITALS = ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp"]

# approximate calendar periods of the patient's anchor year (MIMIC date-shifts hide exact years)
DEFAULT_SPLIT = {
    "train": ["2008 - 2010", "2011 - 2013"],
    "tune_cal": ["2014 - 2016"],
    "test": ["2017 - 2019", "2020 - 2022"],
}


def _read(path, **kw):
    return pd.read_csv(path, **kw)


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def build_cohort(ed_dir, hosp_dir, icu_hours=24, death_hours=24) -> pd.DataFrame:
    ed_dir, hosp_dir = Path(ed_dir), Path(hosp_dir)
    stays = _read(ed_dir / "edstays.csv.gz", parse_dates=["intime", "outtime"])
    tri = _read(ed_dir / "triage.csv.gz")
    for c in VITALS + ["pain"]:
        tri[c] = _num(tri[c])
    adm = _read(hosp_dir / "admissions.csv", parse_dates=["admittime", "deathtime"],
                usecols=["subject_id", "hadm_id", "admittime", "deathtime", "hospital_expire_flag"])
    icu = _read(hosp_dir / "icustays.csv", parse_dates=["intime"], usecols=["hadm_id", "intime"])
    pat = _read(hosp_dir / "patients.csv",
                usecols=["subject_id", "anchor_age", "anchor_year", "anchor_year_group"])

    df = stays.merge(tri.drop(columns=["subject_id"]), on="stay_id", how="left")
    df = df.merge(pat, on="subject_id", how="left")
    df = df.merge(adm.drop(columns=["subject_id", "admittime"]), on="hadm_id", how="left")
    df["age"] = df["anchor_age"] + (df["intime"].dt.year - df["anchor_year"])

    first_icu = icu.groupby("hadm_id")["intime"].min().rename("icu_in")
    df = df.merge(first_icu, on="hadm_id", how="left")
    hrs_to_icu = (df["icu_in"] - df["intime"]).dt.total_seconds() / 3600
    hrs_to_death = (df["deathtime"] - df["intime"]).dt.total_seconds() / 3600

    icu_early = hrs_to_icu.between(0, icu_hours)
    died_ed = df["disposition"].eq("EXPIRED")
    died_early = hrs_to_death.between(0, death_hours)
    df["critical"] = (icu_early | died_ed | died_early).astype(int)
    df["critical_hosp"] = (df["icu_in"].notna() | df["hospital_expire_flag"].eq(1) | died_ed).astype(int)
    # outcomes are unobserved when the patient left before care
    df["eligible"] = ~df["disposition"].isin(["LEFT WITHOUT BEING SEEN", "ELOPED"])
    df["period"] = df["anchor_year_group"]
    return df.drop(columns=["icu_in", "deathtime", "hospital_expire_flag"])


def _window_vitals(vs: pd.DataFrame, hours: float, tag: str) -> pd.DataFrame:
    w = vs[(vs["dt_h"] >= 0) & (vs["dt_h"] <= hours)].sort_values(["stay_id", "charttime"])
    g = w.groupby("stay_id")
    out = pd.DataFrame({f"{tag}_n": g.size()})
    for c in ["heartrate", "sbp", "o2sat", "resprate", "temperature"]:
        out[f"{tag}_{c}_last"] = g[c].last()
    out[f"{tag}_sbp_min"] = g["sbp"].min()
    out[f"{tag}_hr_max"] = g["heartrate"].max()
    out[f"{tag}_o2_min"] = g["o2sat"].min()
    return out


def add_stage_features(df: pd.DataFrame, ed_dir) -> pd.DataFrame:
    """Adds time-windowed features. Only rows charted within each window are used."""
    ed_dir = Path(ed_dir)
    vs = _read(ed_dir / "vitalsign.csv.gz", parse_dates=["charttime"],
               usecols=["stay_id", "charttime"] + VITALS)
    for c in VITALS:
        vs[c] = _num(vs[c])
    vs = vs.merge(df[["stay_id", "intime"]], on="stay_id", how="inner")
    vs["dt_h"] = (vs["charttime"] - vs["intime"]).dt.total_seconds() / 3600
    f1 = _window_vitals(vs, 1.0, "h1")
    f3 = _window_vitals(vs, 3.0, "h3")

    px = _read(ed_dir / "pyxis.csv.gz", parse_dates=["charttime"], usecols=["stay_id", "charttime", "name"])
    px = px.merge(df[["stay_id", "intime"]], on="stay_id", how="inner")
    px["dt_h"] = (px["charttime"] - px["intime"]).dt.total_seconds() / 3600
    px3 = px[(px["dt_h"] >= 0) & (px["dt_h"] <= 3.0)].groupby("stay_id")["name"].agg(
        pyxis3_n="size", pyxis3_distinct="nunique")

    out = df.merge(f1, on="stay_id", how="left").merge(f3, on="stay_id", how="left").merge(px3, on="stay_id", how="left")
    out[["pyxis3_n", "pyxis3_distinct", "h1_n", "h3_n"]] = out[["pyxis3_n", "pyxis3_distinct", "h1_n", "h3_n"]].fillna(0)
    return out


def stage_columns(complaint_cols: list[str]) -> dict[str, list[str]]:
    s0 = ["age", "is_male", "arr_ambulance", "arr_walkin", "arr_helicopter"] + complaint_cols
    s1 = s0 + VITALS + ["pain"]
    s2 = s1 + [c for c in ["h1_n", "h1_heartrate_last", "h1_sbp_last", "h1_o2sat_last", "h1_resprate_last",
                            "h1_temperature_last", "h1_sbp_min", "h1_hr_max", "h1_o2_min"]]
    s3 = s2 + [c for c in ["h3_n", "h3_heartrate_last", "h3_sbp_last", "h3_o2sat_last", "h3_resprate_last",
                            "h3_temperature_last", "h3_sbp_min", "h3_hr_max", "h3_o2_min",
                            "pyxis3_n", "pyxis3_distinct"]]
    return dict(zip(STAGE_NAMES, [s0, s1, s2, s3]))


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_male"] = (df["gender"] == "M").astype(int)
    for k, v in {"arr_ambulance": "AMBULANCE", "arr_walkin": "WALK IN", "arr_helicopter": "HELICOPTER"}.items():
        df[k] = (df["arrival_transport"] == v).astype(int)
    return df


def split_by_period(df: pd.DataFrame, split=None, seed=0, one_stay_per_patient_eval=True):
    """Temporal split. The middle period is divided (by patient) into tune and calibration.

    Tune/cal/test keep ONE random stay per patient so the conformal exchangeability
    assumption is not broken by repeat visits. Train keeps all stays.
    """
    split = split or DEFAULT_SPLIT
    rng = np.random.default_rng(seed)
    df = df[df["eligible"]]

    def dedup(d):
        if not one_stay_per_patient_eval:
            return d
        return d.sample(frac=1.0, random_state=int(rng.integers(1e9))).drop_duplicates("subject_id")

    train = df[df["period"].isin(split["train"])]
    mid = df[df["period"].isin(split["tune_cal"])]
    test = dedup(df[df["period"].isin(split["test"])])
    subj = mid["subject_id"].drop_duplicates().sample(frac=1.0, random_state=seed)
    half = len(subj) // 2
    tune = dedup(mid[mid["subject_id"].isin(set(subj.iloc[:half]))])
    cal = dedup(mid[mid["subject_id"].isin(set(subj.iloc[half:]))])
    # same-period holdout from the calibration period would be exchangeable with cal; build it too
    return {"train": train, "tune": tune, "cal": cal, "test": test}
