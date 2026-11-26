"""Build the outcome-labelled ED cohort with staged features (local only; data never leaves disk)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import data as D  # noqa: E402

ED = ROOT / "data/raw/mimic-iv-ed/x/mimic-iv-ed-2.2/ed"
HOSP = Path(__import__("os").environ.get("MIMIC_IV_HOSP_DIR", ROOT / "data/raw/mimic-iv-hosp"))  # MIMIC-IV hosp tables (admissions, patients, icustays)
OUT = ROOT / "data/processed"
OUT.mkdir(parents=True, exist_ok=True)

df = D.build_cohort(ED, HOSP)
df = D.add_stage_features(df, ED)
df = D.add_basic_features(df)
df.to_pickle(OUT / "cohort.pkl")

e = df[df["eligible"]]
print(f"stays: {len(df):,}  eligible: {len(e):,}  subjects: {e.subject_id.nunique():,}")
print(f"critical (primary, ICU<=24h or early death): {e.critical.mean():.3%}   critical_hosp: {e.critical_hosp.mean():.3%}")
print(e.groupby("period").agg(stays=("stay_id", "size"), critical=("critical", "mean"),
                              esi12=("acuity", lambda a: (a <= 2).mean())).round(4).to_string())
print("\nESI vs outcome (share critical by nurse acuity):")
print(e.groupby("acuity")["critical"].agg(["size", "mean"]).round(4).to_string())
sp = D.split_by_period(df)
print("\nsplit sizes / critical cases:")
for k, v in sp.items():
    print(f"  {k:6s} n={len(v):>8,}  critical={int(v.critical.sum()):>6,}  rate={v.critical.mean():.3%}")
