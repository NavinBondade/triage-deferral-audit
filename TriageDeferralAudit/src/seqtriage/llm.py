"""Zero-shot LLM risk scorer over staged ED information (local Ollama only; data never leaves the machine).

Score = P(Yes) for "ICU admission or death within 24 hours", read from first-token probabilities.
ESI acuity is never shown to the model.
"""
from __future__ import annotations

import math

import pandas as pd
import requests

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"   # localhost only: MIMIC text must not leave this machine
MODEL = "llama3.2:3b"

SYSTEM = ("You are an experienced emergency physician helping with triage research. "
          "You only see the information given so far. Be realistic about uncertainty.")
SYSTEM_CHECKLIST = (SYSTEM + " Before answering, mentally check these red flags: systolic BP below 90 or falling; "
                    "heart rate above 120; respiratory rate above 24; SpO2 below 92%; temperature above 101F or below 96F; "
                    "altered consciousness; chest pain, stroke symptoms, severe bleeding, sepsis, overdose, or respiratory "
                    "distress in the complaint; advanced age. Later information (repeat vitals, treatments given) should "
                    "change your estimate in the direction it points: worsening or persistent abnormal values raise the "
                    "risk, normalising values lower it.")
SYSTEMS = {"base": SYSTEM, "checklist": SYSTEM_CHECKLIST}
QUESTION = ("Question: Will this patient be admitted to the intensive care unit or die within 24 hours "
            "of arrival? Answer with exactly one word: Yes or No.")


def _v(x, nd=0):
    return None if pd.isna(x) else (f"{x:.{nd}f}" if nd else f"{x:.0f}")


def _vitals_line(prefix, hr, sbp, dbp, rr, o2, temp, pain=None):
    parts = []
    if _v(hr): parts.append(f"HR {_v(hr)}")
    if _v(sbp) and _v(dbp): parts.append(f"BP {_v(sbp)}/{_v(dbp)}")
    elif _v(sbp): parts.append(f"SBP {_v(sbp)}")
    if _v(rr): parts.append(f"RR {_v(rr)}")
    if _v(o2): parts.append(f"SpO2 {_v(o2)}%")
    if _v(temp): parts.append(f"Temp {_v(temp, 1)}F")
    if pain is not None and _v(pain): parts.append(f"pain {_v(pain)}/10")
    return f"- {prefix}: " + (", ".join(parts) if parts else "not recorded")


def stage_text(r: pd.Series, stage: int, with_question: bool = True) -> str:
    sex = "male" if r["gender"] == "M" else "female"
    arr = str(r["arrival_transport"]).lower().replace("walk in", "walked in")
    lines = [f"- {_v(r['age'])}-year-old {sex}, arrived by {arr}" if arr != "walked in"
             else f"- {_v(r['age'])}-year-old {sex}, walked in",
             f"- Chief complaint: {r['chiefcomplaint'] if isinstance(r['chiefcomplaint'], str) else 'not recorded'}"]
    if stage >= 1:
        lines.append(_vitals_line("Triage vitals", r["heartrate"], r["sbp"], r["dbp"], r["resprate"],
                                  r["o2sat"], r["temperature"], r["pain"]))
    if stage >= 2:
        if r["h1_n"] > 0:
            lines.append(f"- First hour: {int(r['h1_n'])} vital sign set(s); latest HR {_v(r['h1_heartrate_last'])}, "
                         f"SBP {_v(r['h1_sbp_last'])}, SpO2 {_v(r['h1_o2sat_last'])}%, RR {_v(r['h1_resprate_last'])}; "
                         f"lowest SBP {_v(r['h1_sbp_min'])}, highest HR {_v(r['h1_hr_max'])}, lowest SpO2 {_v(r['h1_o2_min'])}%")
        else:
            lines.append("- First hour: no repeat vital signs charted")
    if stage >= 3:
        if r["h3_n"] > 0:
            lines.append(f"- First 3 hours: {int(r['h3_n'])} vital sign set(s); latest HR {_v(r['h3_heartrate_last'])}, "
                         f"SBP {_v(r['h3_sbp_last'])}, SpO2 {_v(r['h3_o2sat_last'])}%, RR {_v(r['h3_resprate_last'])}; "
                         f"lowest SBP {_v(r['h3_sbp_min'])}, highest HR {_v(r['h3_hr_max'])}, lowest SpO2 {_v(r['h3_o2_min'])}%")
        else:
            lines.append("- First 3 hours: no repeat vital signs charted")
        lines.append(f"- Medications dispensed in first 3 hours: {int(r['pyxis3_n'])}")
    body = "Information available so far:\n" + "\n".join(lines)
    return body + "\n\n" + QUESTION if with_question else body


def score_prompt(prompt: str, timeout: float = 120.0, session: requests.Session | None = None,
                 system: str = SYSTEM) -> float:
    """P(Yes) from first-token log-probabilities. Returns NaN if neither Yes nor No is in the top tokens."""
    body = {"model": MODEL, "stream": False, "logprobs": True, "top_logprobs": 8,
            "options": {"temperature": 0, "num_predict": 1},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
    r = (session or requests).post(OLLAMA_URL, json=body, timeout=timeout)
    r.raise_for_status()
    tops = r.json()["logprobs"][0]["top_logprobs"]
    lp = {"yes": -math.inf, "no": -math.inf}
    for t in tops:
        k = t["token"].strip().lower()
        if k in lp:
            lp[k] = max(lp[k], t["logprob"])
    if lp["yes"] == -math.inf and lp["no"] == -math.inf:
        return float("nan")
    d = lp["no"] - lp["yes"]
    return 1.0 / (1.0 + math.exp(max(min(d, 50), -50)))
