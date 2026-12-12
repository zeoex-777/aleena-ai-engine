import os
import re
from typing import List, Optional
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

app = FastAPI()
API_KEY = os.getenv("ALEENA_API_KEY", "")

class Answer(BaseModel):
    id: str
    value: str  # "yes" | "no" | "unknown"

class TriageRequest(BaseModel):
    text: str
    answers: List[Answer] = []
    patient_age: int = -1
    pregnant: bool = False
    language: str = "ml"

CLAUSE_SPLIT = re.compile(r"[,.;?!/\n]|\b(?:but|and|however|pakshe)\b")
NEG_WORDS = {"no", "not", "without", "never", "don't", "dont"}
NEG_AFTER = {"illa", "ഇല്ല", "അല്ല"}
SEVERE_WORDS = ("severe", "cannot breathe", "can't breathe", "കടുത്ത", "കഠിന", "വല്ലാത്ത")

HARD_FLAGS = [
    ("unconscious", "Loss of consciousness", False),
    ("ബോധരഹിത", "Loss of consciousness", False),
    ("ബോധം പോയി", "Loss of consciousness", False),
    ("seizure", "Seizure", False),
    ("അപസ്മാരം", "Seizure", False),
    ("vomiting blood", "GI bleeding", False),
    ("രക്തം ഛർദ്ദി", "GI bleeding", False),
    ("face droop", "Stroke warning (FAST)", False),
    ("slurred speech", "Stroke warning (FAST)", False),
    ("മുഖം കോടൽ", "Stroke warning (FAST)", False),
    ("സംസാരം കുഴയൽ", "Stroke warning (FAST)", False),
    ("പെട്ടെന്ന് കാഴ്ച", "Sudden vision loss", False),
    ("throat swelling", "Anaphylaxis", False),
    ("തൊണ്ട വീർ", "Anaphylaxis", False),
    ("suicide", "Mental health crisis", True),
    ("self harm", "Mental health crisis", True),
    ("മരിക്കാൻ തോന്നുന്നു", "Mental health crisis", True),
]

SOFT_FLAGS = {
    "ശ്വാസംമുട്ടൽ": "breath_severe",
    "ശ്വാസം മുട്ടൽ": "breath_severe",
    "shortness of breath": "breath_severe",
    "breathless": "breath_severe",
    "നെഞ്ചുവേദന": "chest_pain_now",
    "chest pain": "chest_pain_now",
    "രക്തസ്രാവം": "heavy_bleeding",
    "bleeding": "heavy_bleeding",
}

SCREEN = {
    "breath_severe": {
        "en": "Are you having severe difficulty breathing right now?",
        "ml": "ഇപ്പോൾ കഠിനമായ ശ്വാസംമുട്ടൽ ഉണ്ടോ?",
        "reason": "Severe breathing difficulty",
    },
    "chest_pain_now": {
        "en": "Do you have chest pain at rest right now?",
        "ml": "ഇപ്പോൾ വിശ്രമിക്കുമ്പോൾ നെഞ്ചുവേദന ഉണ്ടോ?",
        "reason": "Chest pain at rest",
    },
    "heavy_bleeding": {
        "en": "Is there heavy bleeding that will not stop?",
        "ml": "നിൽക്കാത്ത അമിത രക്തസ്രാവം ഉണ്ടോ?",
        "reason": "Heavy bleeding",
    },
}

def positive_clauses(t: str, kw: str) -> List[str]:
    out = []
    for clause in CLAUSE_SPLIT.split(t):
        i = clause.find(kw)
        if i == -1:
            continue
        before = clause[:i].split()[-3:]
        after = clause[i + len(kw):].split()[:2]
        if any(w in NEG_WORDS for w in before) or any(w in NEG_AFTER for w in after):
            continue
        out.append(clause)
    return out

def decide_urgency(text: str, answers: List[Answer], age: int, pregnant: bool):
    t = text.lower()
    ans = {a.id: a.value for a in answers}

    for qid, v in ans.items():
        if qid in SCREEN and v == "yes":
            return "emergency", SCREEN[qid]["reason"], False, None

    for kw, reason, mh in HARD_FLAGS:
        if positive_clauses(t, kw):
            return "emergency", reason, mh, None

    urgency, reason, pending = "routine", "", None
    for kw, qid in SOFT_FLAGS.items():
        for clause in positive_clauses(t, kw):
            if any(w in clause for w in SEVERE_WORDS) or (pregnant and qid == "heavy_bleeding"):
                return "emergency", SCREEN[qid]["reason"], False, None
            if ans.get(qid) != "no":
                urgency = "urgent"
                reason = f"{SCREEN[qid]['reason']} reported — needs same-day review"
                if qid not in ans:
                    pending = qid

    if 0 < age < 1 and (positive_clauses(t, "പനി") or positive_clauses(t, "fever")):
        urgency, reason = "urgent", "Fever in infant"

    if ans.get("fever_days") == "3plus" and urgency == "routine":
        urgency, reason = "urgent", "Fever for 3+ days"

    if not t.strip() and not ans:
        return "insufficient_info", "No symptoms provided", False, None

    if pending is None and "breath_severe" not in ans:
        pending = "breath_severe"

    return urgency, reason, False, pending

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/triage")
def triage(req: TriageRequest, x_api_key: Optional[str] = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")

    text = (req.text or "").strip()
    urgency, reason, is_mh, next_q = decide_urgency(text, req.answers, req.patient_age, req.pregnant)

    # Department suggestion (never allowed to escalate urgency to Emergency)
    pred_dept = suggest_department(text, req.patient_age)  # existing ML/keyword dept classifier
    if urgency == "emergency":
        pred_dept = "Emergency"

    pred_urgency = {
        "emergency": "Emergency",
        "urgent": "Urgent",
        "routine": "Routine",
        "insufficient_info": "Insufficient",
    }[urgency]

    advice_en = reason if reason else f"Recommended department: {pred_dept}."
    advice_ml = reason if reason else f"നിർദ്ദേശിക്കുന്ന വിഭാഗം: {pred_dept}."

    return {
        "urgency_code": urgency,
        "next_question": ({"id": next_q, **SCREEN[next_q]} if next_q else None),
        "red_flag_reason": reason if urgency == "emergency" else "",
        "is_mental_health_crisis": is_mh,
        "patient_view": {
            "recommended_department": pred_dept,
            "urgency": pred_urgency,
            "red_flag_alert": urgency == "emergency",
            "advice_en": advice_en,
            "advice_ml": advice_ml,
        },
    }
