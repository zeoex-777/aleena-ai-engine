import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Aleena Care AI Engine V4 — Hybrid Healthcare Assistant")
API_KEY = os.getenv("ALEENA_API_KEY", "")
GEMINI_MODELS = ["gemini-4-hydrogen", "gemini-3.8-flash"]


# ---------------------------------------------------------
# 1. LOAD MEDICAL KNOWLEDGE BASE (23 DEPARTMENTS)
# ---------------------------------------------------------
def load_knowledge_base() -> List[Dict[str, Any]]:
    kb_path = Path(__file__).parent / "knowledge_base.json"
    if kb_path.exists():
        try:
            data = json.loads(kb_path.read_text(encoding="utf-8"))
            return data.get("departments", [])
        except Exception:
            pass
    return []


DEPARTMENTS_KB = load_knowledge_base()
VALID_DEPT_IDS = {d["id"] for d in DEPARTMENTS_KB} | {
    "General Medicine", "Cardiology", "Gastroenterology", "Pulmonology",
    "Neurology", "Orthopedics", "Dermatology", "ENT", "Ophthalmology",
    "Pediatrics", "Gynecology & Obstetrics", "Endocrinology", "Urology",
    "Nephrology", "Dental", "Psychiatry", "General Surgery", "Oncology",
    "Rheumatology", "Hematology", "Infectious Diseases",
    "Physical Medicine & Rehabilitation", "Emergency Medicine", "Emergency"
}


# ---------------------------------------------------------
# 2. REQUEST & RESPONSE MODELS
# ---------------------------------------------------------
class ChatTurn(BaseModel):
    role: str  # "user" | "assistant"
    text: str


class Answer(BaseModel):
    id: str
    value: str


class TriageRequest(BaseModel):
    text: str = ""
    history: List[ChatTurn] = []
    answers: List[Answer] = []
    patient_age: int = -1
    pregnant: bool = False
    language: str = "ml"


class RiskRequest(BaseModel):
    disease: str
    inputs: Dict[str, Any] = {}


# ---------------------------------------------------------
# 3. INDEPENDENT MEDICAL SAFETY ENGINE (DETERMINISTIC)
# ---------------------------------------------------------
CLAUSE_SPLIT = re.compile(r"[,.;?!/\n]|\b(?:but|and|however|pakshe)\b")
NEG_WORDS = {"no", "not", "without", "never", "don't", "dont", "denies", "denied"}
NEG_AFTER = {"illa", "ഇല്ല", "അല്ല"}
SEVERE_WORDS = ("severe", "cannot breathe", "can't breathe", "crushing", "കടുത്ത", "കഠിന", "വല്ലാത്ത", "സഹിക്കാൻ പറ്റാത്ത")

HARD_FLAGS = [
    ("unconscious", "Loss of consciousness", False),
    ("ബോധരഹിത", "Loss of consciousness", False),
    ("ബോധം പോയി", "Loss of consciousness", False),
    ("seizure", "Seizure", False),
    ("അപസ്മാരം", "Seizure", False),
    ("vomiting blood", "GI bleeding", False),
    ("രക്തം ഛർദ്ദി", "GI bleeding", False),
    ("black stool", "GI bleeding (melena)", False),
    ("കറുത്ത മലം", "GI bleeding (melena)", False),
    ("face droop", "Stroke warning (FAST)", False),
    ("slurred speech", "Stroke warning (FAST)", False),
    ("മുഖം കോടൽ", "Stroke warning (FAST)", False),
    ("സംസാരം കുഴയൽ", "Stroke warning (FAST)", False),
    ("പെട്ടെന്ന് കാഴ്ച", "Sudden vision loss", False),
    ("sudden vision loss", "Sudden vision loss", False),
    ("throat swelling", "Anaphylaxis", False),
    ("തൊണ്ട വീർ", "Anaphylaxis", False),
    ("suicide", "Mental health crisis", True),
    ("self harm", "Mental health crisis", True),
    ("മരിക്കാൻ തോന്നുന്നു", "Mental health crisis", True),
    ("marikkaan thonnunnu", "Mental health crisis", True),
]

DIRECT_EMERGENCY_SYMPTOMS = [
    ("chest pain", "Chest pain reported"),
    ("നെഞ്ചുവേദന", "Chest pain reported"),
    ("nenju vedana", "Chest pain reported"),
    ("cannot breathe", "Severe breathing difficulty"),
    ("can't breathe", "Severe breathing difficulty"),
    ("കടുത്ത ശ്വാസംമുട്ടൽ", "Severe breathing difficulty"),
    ("കഠിനമായ ശ്വാസംമുട്ടൽ", "Severe breathing difficulty"),
]


def has_keyword_match(clause: str, kw: str) -> int:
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


def check_safety_red_flags(patient_text: str, answers: List[Answer], age: int, pregnant: bool):
    t = patient_text.lower()
    ans = {a.id: a.value.lower() for a in answers}

    is_mh = any(positive_clauses(t, kw) for kw, _, mh in HARD_FLAGS if mh)

    for qid, val in ans.items():
        if val == "yes" and qid in {"breath_severe", "chest_pain_now", "heavy_bleeding"}:
            return "emergency", f"Confirmed red flag: {qid}", is_mh

    for kw, reason, mh in HARD_FLAGS:
        if positive_clauses(t, kw):
            return "emergency", reason, (mh or is_mh)

    for kw, reason in DIRECT_EMERGENCY_SYMPTOMS:
        if positive_clauses(t, kw):
            return "emergency", reason, is_mh

    if pregnant and (positive_clauses(t, "bleeding") or positive_clauses(t, "രക്തസ്രാവം")):
        return "emergency", "Bleeding during pregnancy", is_mh

    if (positive_clauses(t, "ശ്വാസംമുട്ടൽ") or positive_clauses(t, "shortness of breath")) and ans.get("breath_severe") != "no":
        for clause in positive_clauses(t, "ശ്വാസംമുട്ടൽ") + positive_clauses(t, "shortness of breath"):
            if any(w in clause for w in SEVERE_WORDS):
                return "emergency", "Severe breathing difficulty", is_mh
        return "urgent", "Breathing difficulty reported — needs same-day review", is_mh

    if 0 < age < 1 and (positive_clauses(t, "പനി") or positive_clauses(t, "fever")):
        return "urgent", "Fever in infant under 1 year", is_mh

    return None, "", is_mh


# ---------------------------------------------------------
# 4. RAG KNOWLEDGE RETRIEVER + GEMINI API CONVERSATION ENGINE
# ---------------------------------------------------------
def retrieve_relevant_kb(text: str, age: int) -> List[Dict[str, Any]]:
    t = text.lower()
    scored = []
    for dept in DEPARTMENTS_KB:
        score = sum(1 for alias in dept.get("aliases", []) if alias.lower() in t)
        if 0 < age < 15 and dept["id"] == "Pediatrics":
            score += 3
        if score > 0:
            scored.append((score, dept))
    scored.sort(key=lambda x: x[0], reverse=True)
    top = [d for _, d in scored[:4]]
    if not top:
        top = [d for d in DEPARTMENTS_KB if d["id"] in {"General Medicine", "Gastroenterology", "Cardiology", "Neurology"}]
    return top


def call_gemini_conversational_triage(
    patient_text: str,
    history: List[ChatTurn],
    answers: List[Answer],
    age: int,
    pregnant: bool,
    lang: str,
) -> Optional[Dict[str, Any]]:
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        return None

    relevant_kb = retrieve_relevant_kb(patient_text, age)
    patient_turns_count = sum(1 for h in history if h.role == "user")
    if patient_turns_count == 0 and patient_text.strip():
        patient_turns_count = 1

    system_prompt = (
        "You are Aleena AI, a safe, empathetic clinical triage assistant for Kerala patients. "
        "Understand natural Malayalam, English, Manglish, and mixed-language inputs. "
        "NEVER diagnose diseases or prescribe medicines. "
        "Ask ONE clear, symptom-specific clinical follow-up question at a time (about exact location, onset, duration, severity, or associated red flags). "
        "CRITICAL RULE: Do NOT ask about breathing difficulty when the user reports abdominal pain unless clinically linked, and NEVER conclude 'routine' just because breathing difficulty is denied. "
        "Set assessmentComplete=true ONLY after collecting at least location/nature, duration, and severity (typically 2-3 patient turns), unless symptoms are completely clear and minor. "
        f"Current patient age: {age if age > 0 else 'unknown'}, pregnant: {pregnant}, preferred language: {lang}.\n"
        f"Relevant Medical Knowledge Base:\n{json.dumps(relevant_kb, ensure_ascii=False)}"
    )

    convo_lines = []
    for turn in history[-10:]:
        role_label = "Patient" if turn.role == "user" else "Aleena AI"
        convo_lines.append(f"{role_label}: {turn.text}")
    if not history and patient_text:
        convo_lines.append(f"Patient: {patient_text}")
    if answers:
        ans_str = ", ".join(f"{a.id}={a.value}" for a in answers)
        convo_lines.append(f"Structured Answers: {ans_str}")

    response_schema = {
        "type": "OBJECT",
        "properties": {
            "responseType": {"type": "STRING", "enum": ["follow_up", "assessment", "clarification"]},
            "assistantMessage": {"type": "STRING"},
            "detectedSymptoms": {"type": "ARRAY", "items": {"type": "STRING"}},
            "confirmedSymptoms": {"type": "ARRAY", "items": {"type": "STRING"}},
            "deniedSymptoms": {"type": "ARRAY", "items": {"type": "STRING"}},
            "unknownSymptoms": {"type": "ARRAY", "items": {"type": "STRING"}},
            "followUpQuestion": {"type": "STRING", "nullable": True},
            "answerOptions": {"type": "ARRAY", "items": {"type": "STRING"}},
            "urgency": {"type": "STRING", "enum": ["emergency", "urgent", "routine", "insufficient_info"]},
            "recommendedDepartment": {"type": "STRING"},
            "recommendationReason": {"type": "STRING"},
            "assessmentComplete": {"type": "BOOLEAN"},
        },
        "required": [
            "responseType", "assistantMessage", "detectedSymptoms",
            "confirmedSymptoms", "deniedSymptoms", "unknownSymptoms",
            "answerOptions", "urgency", "recommendedDepartment",
            "recommendationReason", "assessmentComplete"
        ],
    }

    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": "\n".join(convo_lines)}]}],
        "generationConfig": {
            "temperature": 0.2,
            "response_mime_type": "application/json",
            "response_schema": response_schema,
        },
    }

    for model_id in GEMINI_MODELS:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
            f"?key={urllib.parse.quote(gemini_key)}"
        )
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": gemini_key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
                text_out = raw["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(text_out)

                # Backend validation guardrails
                if parsed.get("recommendedDepartment") not in VALID_DEPT_IDS:
                    top_kb = relevant_kb[0]["id"] if relevant_kb else "General Medicine"
                    parsed["recommendedDepartment"] = top_kb

                # Prevent premature termination on single-turn vague complaint
                if patient_turns_count < 2 and parsed.get("urgency") not in {"emergency", "insufficient_info"}:
                    if parsed.get("assessmentComplete") and parsed.get("followUpQuestion"):
                        parsed["assessmentComplete"] = False
                        parsed["responseType"] = "follow_up"

                return parsed
        except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError):
            continue
    return None


def fallback_rule_triage(patient_text: str, answers: List[Answer], age: int, lang: str) -> Dict[str, Any]:
    t = patient_text.lower()
    ans = {a.id: a.value for a in answers}
    kb_matches = retrieve_relevant_kb(patient_text, age)
    dept = "Pediatrics" if 0 < age < 15 else (kb_matches[0]["id"] if kb_matches else "General Medicine")

    if not t.strip() and not ans:
        return {
            "responseType": "clarification",
            "assistantMessage": "രോഗലക്ഷണങ്ങൾ വ്യക്തമായി പറയൂ." if lang == "ml" else "Please describe your symptoms.",
            "detectedSymptoms": [],
            "confirmedSymptoms": [],
            "deniedSymptoms": [],
            "unknownSymptoms": [],
            "followUpQuestion": None,
            "answerOptions": [],
            "urgency": "insufficient_info",
            "recommendedDepartment": "General Medicine",
            "recommendationReason": "No symptoms provided",
            "assessmentComplete": False,
        }

    # Symptom-specific follow-up when abdominal pain is reported without location/duration
    if (positive_clauses(t, "വയറുവേദന") or positive_clauses(t, "abdominal pain") or positive_clauses(t, "stomach pain")):
        if "abd_location" not in ans and len(answers) == 0:
            q = "വയറിന്റെ ഏത് ഭാഗത്താണ് വേദന? എത്ര ദിവസമായി തുടങ്ങിയിട്ട്?" if lang == "ml" else "Which part of your abdomen hurts, and how long has it lasted?"
            opts = ["മുകൾഭാഗത്ത് · 1-2 ദിവസമായി", "താഴ്ഭാഗത്ത് · കടുത്ത വേദന", "വയർ മുഴുവൻ · ഛർദ്ദിയുണ്ട്"] if lang == "ml" else ["Upper abdomen · 1-2 days", "Lower abdomen · Severe", "All over · With vomiting"]
            return {
                "responseType": "follow_up",
                "assistantMessage": q,
                "detectedSymptoms": ["Abdominal pain"],
                "confirmedSymptoms": ["Abdominal pain"],
                "deniedSymptoms": [],
                "unknownSymptoms": [],
                "followUpQuestion": q,
                "answerOptions": opts,
                "urgency": "routine",
                "recommendedDepartment": "Gastroenterology",
                "recommendationReason": "Needs abdominal pain location and duration details",
                "assessmentComplete": False,
            }

    if "breath_severe" not in ans and len(answers) == 0:
        q = "ഇപ്പോൾ കഠിനമായ ശ്വാസംമുട്ടൽ ഉണ്ടോ?" if lang == "ml" else "Are you having severe difficulty breathing right now?"
        opts = ["ഉണ്ട് (Yes)", "ഇല്ല (No)", "അറിയില്ല (Unknown)"] if lang == "ml" else ["Yes", "No", "Unknown"]
        return {
            "responseType": "follow_up",
            "assistantMessage": q,
            "detectedSymptoms": [patient_text],
            "confirmedSymptoms": [patient_text],
            "deniedSymptoms": [],
            "unknownSymptoms": [],
            "followUpQuestion": q,
            "answerOptions": opts,
            "urgency": "routine",
            "recommendedDepartment": dept,
            "recommendationReason": "Initial safety screening",
            "assessmentComplete": False,
        }

    msg = f"നിർദ്ദേശിക്കുന്ന വിഭാഗം: {dept}." if lang == "ml" else f"Recommended department: {dept}."
    return {
        "responseType": "assessment",
        "assistantMessage": msg,
        "detectedSymptoms": [patient_text],
        "confirmedSymptoms": [patient_text],
        "deniedSymptoms": [k for k, v in ans.items() if v == "no"],
        "unknownSymptoms": [k for k, v in ans.items() if v == "unknown"],
        "followUpQuestion": None,
        "answerOptions": [],
        "urgency": "routine",
        "recommendedDepartment": dept,
        "recommendationReason": f"Symptoms align with {dept} consultation.",
        "assessmentComplete": True,
    }


def verify_api_key(x_api_key: Optional[str]):
    expected = os.getenv("ALEENA_API_KEY", API_KEY)
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid API Key")


# ---------------------------------------------------------
# 5. API ENDPOINTS (/health, /triage, /risk)
# ---------------------------------------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": "v4-hybrid",
        "llm_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "departments_loaded": len(DEPARTMENTS_KB),
    }


@app.post("/triage")
def triage(req: TriageRequest, x_api_key: Optional[str] = Header(default=None)):
    verify_api_key(x_api_key)

    patient_only_lines = [h.text for h in req.history if h.role == "user" and h.text.strip()]
    if req.text.strip() and (not patient_only_lines or patient_only_lines[-1] != req.text.strip()):
        patient_only_lines.append(req.text.strip())
    combined_patient_text = ", ".join(patient_only_lines)

    # Step 1: Independent Safety Engine runs on EVERY message BEFORE LLM
    safety_urgency, safety_reason, is_mh = check_safety_red_flags(
        combined_patient_text, req.answers, req.patient_age, req.pregnant
    )

    if safety_urgency in {"emergency", "urgent"}:
        is_emg = safety_urgency == "emergency"
        dept = "Emergency" if is_emg else (retrieve_relevant_kb(combined_patient_text, req.patient_age)[0]["id"] if retrieve_relevant_kb(combined_patient_text, req.patient_age) else "General Medicine")
        if is_mh:
            advice_en = f"{safety_reason}. Immediate support: call Tele-MANAS 14416 or emergency 108/112."
            advice_ml = "അടിയന്തര സഹായത്തിന് ഉടൻ Tele-MANAS 14416 അല്ലെങ്കിൽ 108 / 112 വിളിക്കുക."
        else:
            advice_en = f"{safety_reason}. {'Seek immediate emergency care (108/112).' if is_emg else 'Same-day medical review recommended.'}"
            advice_ml = f"{safety_reason}. {'ഉടൻ 108 / 112 വിളിക്കുക.' if is_emg else 'ഇന്ന് തന്നെ ഡോക്ടറെ കാണുക.'}"

        return {
            "responseType": "assessment",
            "assistantMessage": advice_ml if req.language == "ml" else advice_en,
            "detectedSymptoms": patient_only_lines,
            "confirmedSymptoms": patient_only_lines,
            "deniedSymptoms": [],
            "unknownSymptoms": [],
            "followUpQuestion": None,
            "answerOptions": [],
            "urgency": safety_urgency,
            "urgency_code": safety_urgency,
            "recommendedDepartment": dept,
            "recommendationReason": safety_reason,
            "assessmentComplete": True,
            "emergencyAction": is_emg,
            "next_question": None,
            "red_flag_reason": safety_reason if is_emg else "",
            "is_mental_health_crisis": is_mh,
            "patient_view": {
                "recommended_department": dept,
                "urgency": "Emergency" if is_emg else "Urgent",
                "red_flag_alert": is_emg,
                "advice_en": advice_en,
                "advice_ml": advice_ml,
            },
        }

    # Step 2: Conversational LLM + RAG (falls back cleanly if no GEMINI_API_KEY)
    ai_out = call_gemini_conversational_triage(
        combined_patient_text, req.history, req.answers, req.patient_age, req.pregnant, req.language
    )
    if ai_out is None:
        ai_out = fallback_rule_triage(combined_patient_text, req.answers, req.patient_age, req.language)

    urgency = ai_out["urgency"]
    dept = ai_out["recommendedDepartment"]
    follow_q = ai_out.get("followUpQuestion")
    ans_opts = ai_out.get("answerOptions") or []
    complete = bool(ai_out.get("assessmentComplete", False))

    # Backward-compatible fields for existing Android client & sanity tests
    next_q_obj = None
    if not complete and follow_q:
        next_q_obj = {
            "id": f"q_{len(req.answers) + 1}",
            "en": follow_q,
            "ml": follow_q,
            "options": ans_opts,
        }

    return {
        **ai_out,
        "urgency_code": urgency,
        "emergencyAction": urgency == "emergency",
        "next_question": next_q_obj,
        "red_flag_reason": "",
        "is_mental_health_crisis": is_mh,
        "patient_view": {
            "recommended_department": dept,
            "urgency": urgency.capitalize() if urgency != "insufficient_info" else "Insufficient",
            "red_flag_alert": False,
            "advice_en": ai_out["assistantMessage"],
            "advice_ml": ai_out["assistantMessage"],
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
