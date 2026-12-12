import os
import re
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Aleena Care AI Engine")
API_KEY = os.getenv("ALEENA_API_KEY", "")


# ---------------------------------------------------------
# 1. REQUEST MODELS
# ---------------------------------------------------------
class Answer(BaseModel):
    id: str
    value: str  # "yes" | "no" | "unknown"


class TriageRequest(BaseModel):
    text: str = ""
    answers: List[Answer] = []
    patient_age: int = -1
    pregnant: bool = False
    language: str = "ml"


class RiskRequest(BaseModel):
    disease: str
    inputs: Dict[str, Any] = {}


# ---------------------------------------------------------
# 2. RULE-BASED TRIAGE ENGINE (SEVERITY, CLAUSE & NEGATION AWARE)
# ---------------------------------------------------------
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
    ("marikkaan thonnunnu", "Mental health crisis", True),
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

DEPT_KEYWORDS = {
    "Cardiology": [
        "നെഞ്ചുവേദന", "നെഞ്ചിടിപ്പ്", "ഹൃദയമിടിപ്പ്", "nenju vedana",
        "chest pain", "palpitation", "irregular heartbeat", "heart"
    ],
    "Dental": [
        "പല്ലുവേദന", "പല്ല് വേദന", "പല്ലിന് വേദന", "മോണയിൽ നീര്", "മോണയ്ക്ക് നീര്",
        "pallu vedana", "palu vedana", "tooth", "toothache", "dental", "gum"
    ],
    "Dermatology": [
        "മുഖക്കുരു", "ചൊറിച്ചിൽ", "തടിപ്പ്", "മുടികൊഴിച്ചിൽ", "താരൻ",
        "mukhakuru", "chorichil", "acne", "pimple", "rash", "itching", "skin"
    ],
    "Endocrinology": [
        "പ്രമേഹം", "ഷുഗർ", "തൈറോയ്ഡ്", "sugar", "diabetes", "thyroid"
    ],
    "ENT": [
        "ചെവിവേദന", "തൊണ്ടവേദന", "മൂക്കടപ്പ്", "ടോൺസിൽ", "സൈനസ്",
        "chevi vedana", "thonda vedana", "ear pain", "sore throat", "sinus"
    ],
    "Gastroenterology": [
        "വയറുവേദന", "അസിഡിറ്റി", "ഗ്യാസ്", "ഛർദ്ദി", "വയറിളക്കം", "മലബന്ധം",
        "vayar vedana", "stomach pain", "acidity", "vomiting", "diarrhea", "gastric"
    ],
    "General Surgery": [
        "ഹെർണിയ", "മുഴ", "പൈൽസ്", "ഫിസ്റ്റുല", "hernia", "piles", "lump", "surgery"
    ],
    "Pediatrics": [
        "കുട്ടികൾക്ക് പനി", "കുഞ്ഞിന് പനി", "kunjinu pani", "child fever", "pediatric"
    ],
    "General Medicine": [
        "പനി", "ചുമ", "ജലദോഷം", "തലവേദന", "മൂക്കൊലിപ്പ്", "ക്ഷീണം",
        "pani", "chuma", "fever", "cough", "cold", "headache", "fatigue"
    ],
}


def has_keyword_match(clause: str, kw: str) -> int:
    """Use word boundaries for ASCII terms so 'fits' never matches 'benefits'."""
    if kw.isascii():
        m = re.search(r"\b" + re.escape(kw) + r"\b", clause)
        return m.start() if m else -1
    return clause.find(kw)


def positive_clauses(t: str, kw: str) -> List[str]:
    out = []
    for clause in CLAUSE_SPLIT.split(t):
        i = has_keyword_match(clause, kw)
        if i == -1:
            continue
        before = clause[:i].split()[-3:]
        after = clause[i + len(kw):].split()[:2]
        if any(w in NEG_WORDS for w in before) or any(w in NEG_AFTER for w in after):
            continue
        out.append(clause)
    return out


def suggest_department(text: str, age: int = -1) -> str:
    t = text.lower()
    if 0 < age < 15:
        return "Pediatrics"

    best_dept = "General Medicine"
    best_score = 0
    for dept, kws in DEPT_KEYWORDS.items():
        score = sum(1 for kw in kws if positive_clauses(t, kw.lower()))
        if score > best_score:
            best_score = score
            best_dept = dept
    return best_dept


def decide_urgency(text: str, answers: List[Answer], age: int, pregnant: bool):
    t = text.lower()
    ans = {a.id: a.value for a in answers}

    # Check if mental health crisis is also present even when physical emergency triggers first
    is_mh = any(positive_clauses(t, kw) for kw, _, mh in HARD_FLAGS if mh)

    for qid, v in ans.items():
        if qid in SCREEN and v == "yes":
            return "emergency", SCREEN[qid]["reason"], is_mh, None

    for kw, reason, mh in HARD_FLAGS:
        if positive_clauses(t, kw):
            return "emergency", reason, (mh or is_mh), None

    urgency, reason, pending = "routine", "", None
    for kw, qid in SOFT_FLAGS.items():
        for clause in positive_clauses(t, kw):
            # Unanswered direct chest pain in single-turn triage escalates to emergency unless negated
            if (
                any(w in clause for w in SEVERE_WORDS)
                or (pregnant and qid == "heavy_bleeding")
                or (qid == "chest_pain_now" and "chest_pain_now" not in ans)
            ):
                return "emergency", SCREEN[qid]["reason"], is_mh, None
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

    return urgency, reason, is_mh, pending


def verify_api_key(x_api_key: Optional[str]):
    expected = os.getenv("ALEENA_API_KEY", API_KEY)
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid API Key")


# ---------------------------------------------------------
# 3. ROUTES (/health, /triage, /risk)
# ---------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/triage")
def triage(req: TriageRequest, x_api_key: Optional[str] = Header(default=None)):
    verify_api_key(x_api_key)

    text = (req.text or "").strip()
    urgency, reason, is_mh, next_q = decide_urgency(
        text, req.answers, req.patient_age, req.pregnant
    )

    pred_dept = suggest_department(text, req.patient_age)
    if urgency == "emergency":
        pred_dept = "Emergency"

    pred_urgency = {
        "emergency": "Emergency",
        "urgent": "Urgent",
        "routine": "Routine",
        "insufficient_info": "Insufficient",
    }[urgency]

    if is_mh:
        advice_en = (
            f"{reason}. Immediate support is available: call Tele-MANAS 14416 or emergency 108/112."
            if reason else "Immediate mental health support is available: call Tele-MANAS 14416."
        )
        advice_ml = (
            "അടിയന്തര സഹായത്തിന് ഉടൻ Tele-MANAS 14416 അല്ലെങ്കിൽ 108 / 112 വിളിക്കുക."
        )
    else:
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
        "doctor_view": {
            "probable_conditions": [
                {"condition": f"{pred_dept} clinical evaluation", "match_tier": pred_urgency}
            ]
        },
    }


@app.post("/risk")
def assess_risk(req: RiskRequest, x_api_key: Optional[str] = Header(default=None)):
    verify_api_key(x_api_key)

    disease = (req.disease or "heart").lower().strip()
    inp = req.inputs or {}

    try:
        age = float(inp.get("age", 45))
    except (ValueError, TypeError):
        age = 45.0

    sex = inp.get("sex", 0)
    acute_symptoms = int(inp.get("acute_symptoms", 0) or 0)
    exang = int(inp.get("exang", 0) or 0)

    # 1. Acute resting symptoms -> Emergency suppression
    if acute_symptoms == 1:
        return {
            "disease": disease,
            "severity_tier": "emergency",
            "prediction_status": "Not Available",
            "show_score": False,
            "show_percent": False,
            "reduced_reliability": False,
            "risk_band": "Emergency",
            "message": "Acute resting symptoms detected. Seek immediate emergency care.",
        }

    # 2. Exercise-induced angina -> Urgent suppression
    if exang == 1:
        return {
            "disease": disease,
            "severity_tier": "urgent",
            "prediction_status": "Not Available",
            "show_score": False,
            "show_percent": False,
            "reduced_reliability": False,
            "risk_band": "Urgent",
            "message": "Exertional symptoms detected. Same-day clinical review recommended.",
        }

    # 3. Domain / Demographic calibration guards
    if disease == "heart" and age < 25:
        return {
            "disease": disease,
            "severity_tier": "routine",
            "prediction_status": "Not Available",
            "show_score": False,
            "show_percent": False,
            "reduced_reliability": False,
            "risk_band": "Not Available",
            "message": "Adult cardiovascular screening is calibrated for ages 25 and above.",
        }

    if disease == "diabetes" and sex == 1:
        return {
            "disease": disease,
            "severity_tier": "routine",
            "prediction_status": "Not Available",
            "show_score": False,
            "show_percent": False,
            "reduced_reliability": False,
            "risk_band": "Not Available",
            "message": "Model cohort is calibrated for female screening records only.",
        }

    # 4. Optional laboratory fields check
    optional_keys = ["chol", "fbs", "thalach"]
    missing_optional = any(inp.get(k) is None for k in optional_keys)

    score = 0
    if age >= 55:
        score += 2
    elif age >= 45:
        score += 1

    trestbps = float(inp.get("trestbps") or 120)
    if trestbps >= 145:
        score += 2
    elif trestbps >= 130:
        score += 1

    if inp.get("chol") is not None and float(inp["chol"]) >= 240:
        score += 2
    if inp.get("fbs") is not None and int(inp["fbs"]) == 1:
        score += 1
    if inp.get("thalach") is not None and float(inp["thalach"]) <= 130:
        score += 1

    risk_band = "High" if score >= 5 else ("Moderate" if score >= 3 else "Low")

    return {
        "disease": disease,
        "severity_tier": "routine",
        "prediction_status": "Validated",
        "show_score": True,
        "show_percent": not missing_optional,
        "reduced_reliability": missing_optional,
        "risk_band": risk_band,
        "factors": [
            {"feature": "Age", "impact": "High" if age >= 55 else "Low"},
            {"feature": "Blood Pressure", "impact": "High" if trestbps >= 145 else "Low"},
        ],
    }
