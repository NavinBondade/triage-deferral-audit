import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from seqtriage import data as D  # noqa: E402


def _write(tmp, ed_dir, hosp_dir):
    ed_dir.mkdir(parents=True), hosp_dir.mkdir(parents=True)
    t0 = pd.Timestamp("2150-01-01 08:00")
    stays = pd.DataFrame({
        "subject_id": [1, 2, 3, 4], "hadm_id": [10, 20, 30, None], "stay_id": [100, 200, 300, 400],
        "intime": [t0] * 4, "outtime": [t0 + pd.Timedelta(hours=3)] * 4,
        "gender": ["M", "F", "M", "F"], "race": ["X"] * 4, "arrival_transport": ["AMBULANCE", "WALK IN", "WALK IN", "WALK IN"],
        "disposition": ["ADMITTED", "ADMITTED", "ADMITTED", "HOME"]})
    stays.to_csv(ed_dir / "edstays.csv.gz", index=False)
    pd.DataFrame({"subject_id": [1, 2, 3, 4], "stay_id": [100, 200, 300, 400], "temperature": [98] * 4,
                  "heartrate": [90] * 4, "resprate": [16] * 4, "o2sat": [97] * 4, "sbp": [120] * 4, "dbp": [70] * 4,
                  "pain": ["5"] * 4, "acuity": [2, 3, 3, 4], "chiefcomplaint": ["chest pain"] * 4}
                 ).to_csv(ed_dir / "triage.csv.gz", index=False)
    pd.DataFrame({"subject_id": [1, 2, 3], "hadm_id": [10, 20, 30],
                  "admittime": [t0] * 3,
                  "deathtime": [None, t0 + pd.Timedelta(hours=60), None],
                  "hospital_expire_flag": [0, 1, 0]}).to_csv(hosp_dir / "admissions.csv", index=False)
    pd.DataFrame({"hadm_id": [10, 30], "intime": [t0 + pd.Timedelta(hours=5), t0 + pd.Timedelta(hours=80)]}
                 ).to_csv(hosp_dir / "icustays.csv", index=False)
    pd.DataFrame({"subject_id": [1, 2, 3, 4], "anchor_age": [60] * 4, "anchor_year": [2150] * 4,
                  "anchor_year_group": ["2014 - 2016"] * 4}).to_csv(hosp_dir / "patients.csv", index=False)


def test_outcome_labels(tmp_path):
    ed, hosp = tmp_path / "ed", tmp_path / "hosp"
    _write(tmp_path, ed, hosp)
    df = D.build_cohort(ed, hosp).set_index("stay_id")
    assert df.loc[100, "critical"] == 1        # ICU 5h after arrival
    assert df.loc[200, "critical"] == 0        # died at 60h: not within 24h ...
    assert df.loc[200, "critical_hosp"] == 1   # ... but counts in the broader label
    assert df.loc[300, "critical"] == 0        # ICU at 80h: not early
    assert df.loc[300, "critical_hosp"] == 1
    assert df.loc[400, "critical"] == 0 and df.loc[400, "critical_hosp"] == 0  # sent home
    assert df.loc[100, "age"] == 60
