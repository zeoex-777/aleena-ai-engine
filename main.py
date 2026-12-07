import re
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List

app = FastAPI(
    title="Aleena AI Engine",
    description="Central AI/ML Microservice for Aleena Care Smart Healthcare Platform",
    version="3.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BUNDLES = {
    "heart": joblib.load("models/heart_bundle.pkl"),
    "diabetes": joblib.load("models/diabetes_bundle.pkl"),
    "kidney": joblib.load("models/kidney_bundle.pkl"),
}
TRIAGE_BUNDLE = joblib.load("models/triage_bundle.pkl")

FEATURE_LABELS = {
    "age": ("Age", "പ്രായം"),
    "sex": ("Gender", "ലിംഗഭേദം"),
    "cp": ("Chest Pain Type", "നെഞ്ചുവേദനയുടെ തീവ്രത"),
    "trestbps": ("Blood Pressure (mmHg)", "രക്തസമ്മർദ്ദം (BP)"),
    "chol": ("Cholesterol (mg/dL)", "കൊളസ്ട്രോൾ"),
    "fbs": ("Fasting Blood Sugar", "ഫാസ്റ്റിംഗ് ഷുഗർ"),
    "thalach": ("Max Heart Rate", "ഹൃദയമിടിപ്പ് നിരക്ക്"),
    "exang": ("Exercise Angina", "വ്യായാമ സമയത്തെ നെഞ്ചുവേദന"),
    "pregnancies": ("Pregnancies", "ഗർഭധാരണ എണ്ണം"),
    "glucose": ("Glucose Level (mg/dL)", "ഗ്ലൂക്കോസ് അളവ്"),
    "bp": ("Blood Pressure (mmHg)", "രക്തസമ്മർദ്ദം (BP)"),
    "bmi": ("BMI", "ശരീരഭാര സൂചിക (BMI)"),
    "dpf": ("Genetic Risk Factor", "പാരമ്പര്യ ഘടകം"),
    "sg": ("Urine Specific Gravity", "മൂത്രത്തിന്റെ സാന്ദ്രത"),
    "al": ("Urine Albumin", "മൂത്രത്തിലെ ആൽബുമിൻ"),
    "bgr": ("Blood Glucose Random", "ബ്ലഡ് ഗ്ലൂക്കോസ്"),
    "bu": ("Blood Urea (mg/dL)", "ബ്ലഡ് യൂറിയ"),
    "sc": ("Serum Creatinine (mg/dL)", "സെറം ക്രിയാറ്റിനിൻ"),
    "hemo": ("Hemoglobin (g/dL)", "ഹീമോഗ്ലോബിൻ അളവ്"),
}

# Deterministic Clinical Red-Flag Rules (Always override ML to Emergency)
RED_FLAG_KEYWORDS = [
    ("chest pain", "Cardiology", "Acute Coronary Syndrome / Angina"),
    ("നെഞ്ചുവേദന", "Cardiology", "Acute Coronary Syndrome / Angina"),
    ("നെഞ്ചിൽ വേദന", "Cardiology", "Acute Coronary Syndrome / Angina"),
    ("nenju vedana", "Cardiology", "Acute Coronary Syndrome / Angina"),
    ("breathing difficulty", "Emergency", "Acute Respiratory Distress / Bleeding / Stroke"),
    ("shortness of breath", "Emergency", "Acute Respiratory Distress / Bleeding / Stroke"),
    ("ശ്വാസംമുട്ടൽ", "Emergency", "Acute Respiratory Distress / Bleeding / Stroke"),
    ("ശ്വാസം മുട്ടൽ", "Emergency", "Acute Respiratory Distress / Bleeding / Stroke"),
    ("shwasam muttal", "Emergency", "Acute Respiratory Distress / Bleeding / Stroke"),
    ("vomiting blood", "Emergency", "Acute Respiratory Distress / Bleeding / Stroke"),
    ("രക്തം ഛർദ്ദി", "Emergency", "Acute Respiratory Distress / Bleeding / Stroke"),
    ("raktham chardhi", "Emergency", "Acute Respiratory Distress / Bleeding / Stroke"),
    ("unconscious", "Emergency", "Acute Respiratory Distress / Bleeding / Stroke"),
    ("fainting", "Emergency", "Acute Respiratory Distress / Bleeding / Stroke"),
    ("ബോധരഹിത", "Emergency", "Acute Respiratory Distress / Bleeding / Stroke"),
    ("ബോധം കെട്ടു", "Emergency", "Acute Respiratory Distress / Bleeding / Stroke"),
    ("heavy bleeding", "Emergency", "Acute Respiratory Distress / Bleeding / Stroke"),
    ("രക്തസ്രാവം", "Emergency", "Acute Respiratory Distress / Bleeding / Stroke"),
]


class RiskRequest(BaseModel):
    disease: str
    inputs: Dict[str, float]
    language: str = "ml"


class TriageRequest(BaseModel):
    text: str
    patient_age: int = -1
    language: str = "ml"


def extract_shap_values(explainer, scaled_row: np.ndarray) -> np.ndarray:
    sv = explainer.shap_values(scaled_row)
    if isinstance(sv, list):
        return np.array(sv[1][0], dtype=float)
    sv_arr = np.array(sv, dtype=float)
    if sv_arr.ndim == 3:
        return sv_arr[0, :, 1]
    return sv_arr[0]


def extract_structured_symptoms(text: str) -> Dict[str, str]:
    clean = text.strip()
    lower = clean.lower()

    duration = "Not specified"
    dur_patterns = [
        r"(\d+\s*(?:days?|weeks?|months?|hours?))",
        r"(since\s+(?:yesterday|morning|last\s+night))",
        r"(\d+\s*(?:ദിവസമായി|ദിവസം|ആഴ്ചയായി|മണിക്കൂറായി))",
        r"(ഇന്നലെ\s*മുതൽ|രാവിലെ\s*മുതൽ|ഒരാഴ്ചയായി)"
    ]
    for pat in dur_patterns:
        m = re.search(pat, clean, flags=re.IGNORECASE)
        if m:
            duration = m.group(1)
            break

    severe_words = ["severe", "unbearable", "high", "heavy", "കഠിനമായ", "വല്ലാതെ", "അമിതമായി", "കൂടുതലാണ്", "കടുത്ത"]
    mild_words = ["mild", "slight", "little", "ചെറിയ", "സാധാരണ", "കുറച്ച്"]
    if any(w in lower for w in severe_words):
        severity = "Severe"
    elif any(w in lower for w in mild_words):
        severity = "Mild"
    else:
        severity = "Moderate"

    core_symptom = re.sub(
        r"\b(for\s+\d+\s*(?:days?|weeks?|months?|hours?)|since\s+(?:yesterday|morning)|\d+\s*(?:ദിവസമായി|ആഴ്ചയായി)|ഇന്നലെ\s*മുതൽ|രാവിലെ\s*മുതൽ)\b",
        "", clean, flags=re.IGNORECASE
    ).strip(" ,.-")
    if not core_symptom:
        core_symptom = clean

    return {
        "symptom": core_symptom,
        "duration": duration,
        "severity": severity
    }


def score_to_tier(score: float) -> str:
    if score >= 0.65:
        return "High Match"
    elif score >= 0.35:
        return "Medium Match"
    return "Low Match"


@app.get("/")
def health_check():
    return {
        "status": "online",
        "engine": "Aleena AI Engine v3.0 (Role-Split Clinical Safety Enabled)",
        "endpoints": ["/risk", "/triage", "/metrics"]
    }


@app.get("/metrics")
def get_model_metrics():
    data = {
        disease: {
            "selected_model": bundle["model_name"],
            "evaluation": bundle["metrics"]
        }
        for disease, bundle in BUNDLES.items()
    }
    data["symptom_triage_nlp"] = TRIAGE_BUNDLE["metrics"]
    return data


@app.post("/risk")
def predict_disease_risk(req: RiskRequest):
    disease = req.disease.lower().strip()
    if disease not in BUNDLES:
        raise HTTPException(status_code=400, detail="Invalid disease. Use 'heart', 'diabetes', or 'kidney'.")

    bundle = BUNDLES[disease]
    features: List[str] = bundle["features"]
    scaler = bundle["scaler"]
    model = bundle["model"]
    explainer = bundle["explainer"]

    raw_values = []
    for f in features:
        if f not in req.inputs:
            raise HTTPException(status_code=422, detail=f"Missing required clinical input: {f}")
        raw_values.append(float(req.inputs[f]))

    X_raw = np.array([raw_values])
    X_scaled = scaler.transform(X_raw)

    prob = float(model.predict_proba(X_scaled)[0][1])
    risk_percent = round(prob * 100, 1)

    if risk_percent >= 65.0:
        risk_level = "High Risk"
        risk_level_ml = "ഉയർന്ന റിസ്ക് (High Risk)"
        recommended_dept = "Cardiology" if disease == "heart" else ("Endocrinology" if disease == "diabetes" else "General Medicine")
    elif risk_percent >= 35.0:
        risk_level = "Moderate Risk"
        risk_level_ml = "മിതമായ റിസ്ക് (Moderate Risk)"
        recommended_dept = "Cardiology" if disease == "heart" else ("Endocrinology" if disease == "diabetes" else "General Medicine")
    else:
        risk_level = "Low Risk"
        risk_level_ml = "കുറഞ്ഞ റിസ്ക് (Low Risk)"
        recommended_dept = "General Medicine"

    shap_vals = extract_shap_values(explainer, X_scaled)
    contributions = []
    for idx, feat in enumerate(features):
        en_label, ml_label = FEATURE_LABELS.get(feat, (feat, feat))
        impact = round(float(shap_vals[idx]), 3)
        contributions.append({
            "feature": feat,
            "label_en": en_label,
            "label_ml": ml_label,
            "value": raw_values[idx],
            "shap_impact": impact,
            "direction": "Increases Risk" if impact > 0 else "Reduces Risk"
        })

    contributions.sort(key=lambda x: abs(x["shap_impact"]), reverse=True)
    top_factors = contributions[:3]

    en_reasons = []
    ml_reasons = []
    for item in top_factors:
        if item["shap_impact"] > 0:
            en_reasons.append(f"{item['label_en']} ({item['value']}) increased risk (+{item['shap_impact']})")
            ml_reasons.append(f"{item['label_ml']} ({item['value']}) കൂടിയത് റിസ്ക് വർദ്ധിപ്പിച്ചു")
        else:
            en_reasons.append(f"{item['label_en']} ({item['value']}) helped lower risk ({item['shap_impact']})")
            ml_reasons.append(f"{item['label_ml']} ({item['value']}) സാധാരണ നിലയിലായതിനാൽ റിസ്ക് കുറച്ചു")

    explanation_en = f"Assessment ({risk_level} - {risk_percent}%): " + "; ".join(en_reasons) + "."
    explanation_ml = f"പരിശോധനാ ഫലം ({risk_level_ml} - {risk_percent}%): " + ", ".join(ml_reasons) + "."

    return {
        "disease": disease,
        "model_used": bundle["model_name"],
        "risk_percent": risk_percent,
        "risk_level": risk_level,
        "risk_level_ml": risk_level_ml,
        "recommended_department": recommended_dept,
        "top_shap_factors": top_factors,
        "explanation_en": explanation_en,
        "explanation_ml": explanation_ml,
        "disclaimer": "Educational AI risk screening only — not a medical diagnosis. Please consult a doctor at Aleena Care."
    }


@app.post("/triage")
def smart_triage(req: TriageRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Symptom text cannot be empty.")

    dept_pipe = TRIAGE_BUNDLE["dept_pipeline"]
    urg_pipe = TRIAGE_BUNDLE["urg_pipeline"]
    disease_pipe = TRIAGE_BUNDLE["disease_pipeline"]

    # 1. Department Prediction + Match Score Threshold (< 0.40 -> General Medicine)
    dept_probs = dept_pipe.predict_proba([text])[0]
    best_idx = int(np.argmax(dept_probs))
    max_score = float(dept_probs[best_idx])
    pred_dept = str(dept_pipe.classes_[best_idx])
    unclear_fallback = False

    if max_score < 0.40:
        pred_dept = "General Medicine"
        unclear_fallback = True

    # 2. Urgency Prediction
    pred_urgency = str(urg_pipe.predict([text])[0])

    # 3. Doctor-Only Probable Conditions (Never exposed to Patient UI!)
    cond_probs = disease_pipe.predict_proba([text])[0]
    top3_idx = np.argsort(cond_probs)[::-1][:3]
    doctor_suggestions = []
    for idx in top3_idx:
        cond_name = str(disease_pipe.classes_[idx])
        if "Unclear" in cond_name:
            continue
        score = round(float(cond_probs[idx]), 2)
        doctor_suggestions.append({
            "condition": cond_name,
            "match_tier": score_to_tier(score),
            "match_score": score
        })

    # 4. Deterministic Red-Flag Override (Highest Priority)
    red_flag_triggered = False
    red_flag_reason = ""
    lower_text = text.lower()
    for kw, override_dept, override_cond in RED_FLAG_KEYWORDS:
        if kw in lower_text:
            red_flag_triggered = True
            pred_urgency = "Emergency"
            pred_dept = override_dept
            unclear_fallback = False
            red_flag_reason = f"Critical symptom detected ('{kw}'). Immediate emergency attention required!"
            doctor_suggestions.insert(0, {
                "condition": override_cond,
                "match_tier": "Red-Flag Rule Triggered",
                "match_score": 1.0
            })
            doctor_suggestions = doctor_suggestions[:3]
            break

    # 5. Pediatric Age Rule (Age < 14 -> Route general symptoms to Pediatrics unless Emergency/Dental/ENT/Dermatology)
    pediatric_routed = False
    if 0 <= req.patient_age < 14 and not red_flag_triggered:
        if pred_dept in ["General Medicine", "Cardiology", "Endocrinology"]:
            pred_dept = "Pediatrics"
            pediatric_routed = True

    structured = extract_structured_symptoms(text)

    if red_flag_triggered or pred_urgency == "Emergency":
        advice_ml = "🚨 അടിയന്തര ശ്രദ്ധ ആവശ്യമാണ്! ഉടൻ തന്നെ Aleena Care എമർജൻസി വിഭാഗത്തിൽ എത്തുക."
        advice_en = "🚨 Red-Flag Emergency Alert! Please visit Aleena Care Emergency Department immediately."
    elif unclear_fallback:
        advice_ml = "ℹ️ ലക്ഷണങ്ങൾ വ്യക്തമല്ലാത്തതിനാൽ പ്രാഥമിക പരിശോധനയ്ക്കായി General Medicine വിഭാഗം നിർദ്ദേശിക്കുന്നു."
        advice_en = "ℹ️ Symptoms unclear — recommending General Medicine for initial clinical evaluation."
    elif pred_urgency == "Urgent":
        advice_ml = f"⚠️ ഇന്ന് തന്നെ {pred_dept} വിഭാഗത്തിലെ ഡോക്ടറെ കാണുന്നത് ഉചിതമായിരിക്കും."
        advice_en = f"⚠️ Urgent consultation advised today with {pred_dept} specialist."
    else:
        advice_ml = f"✅ {pred_dept} വിഭാഗത്തിൽ അപ്പോയിന്റ്മെന്റ് ബുക്ക് ചെയ്യാവുന്നതാണ്."
        advice_en = f"✅ Routine appointment recommended under {pred_dept} department."

    return {
        "patient_view": {
            "recommended_department": pred_dept,
            "match_tier": "Rule Override" if red_flag_triggered else score_to_tier(max_score),
            "urgency": pred_urgency,
            "red_flag_alert": red_flag_triggered,
            "red_flag_reason": red_flag_reason,
            "pediatric_routed": pediatric_routed,
            "unclear_fallback": unclear_fallback,
            "structured_symptoms": structured,
            "advice_ml": advice_ml,
            "advice_en": advice_en
        },
        "doctor_view": {
            "clinical_disclaimer": "AI Suggestion — Clinical judgement required. Not a confirmed diagnosis.",
            "probable_conditions": doctor_suggestions
        }
    }