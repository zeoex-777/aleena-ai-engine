import re
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Optional

app = FastAPI(
    title="Aleena AI Engine",
    description="Hybrid Clinical AI (Calibrated ML + CKD-EPI 2021 eGFR + Reference Rules + SHAP + Triage)",
    version="5.0.0"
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

DISEASE_TITLES = {
    "heart": ("Cardiovascular / Heart Disease Screening", "ഹൃദ്രോഗ സാധ്യതാ പരിശോധന (Heart Screening)"),
    "diabetes": ("Type 2 Diabetes Mellitus Screening", "പ്രമേഹ സാധ്യതാ പരിശോധന (Diabetes Screening)"),
    "kidney": ("Chronic Kidney Disease (CKD) Screening", "വൃക്കരോഗ സാധ്യതാ പരിശോധന (CKD Screening)"),
}

FEATURE_LABELS = {
    "age": ("Age", "പ്രായം"),
    "sex": ("Gender", "ലിംഗഭേദം"),
    "cp": ("Chest Pain Type", "നെഞ്ചുവേദന"),
    "trestbps": ("Resting BP (mmHg)", "രക്തസമ്മർദ്ദം (BP)"),
    "chol": ("Cholesterol (mg/dL)", "കൊളസ്ട്രോൾ"),
    "fbs": ("Fasting Sugar > 120", "ഫാസ്റ്റിംഗ് ഷുഗർ"),
    "thalach": ("Max Heart Rate (bpm)", "ഹൃദയമിടിപ്പ്"),
    "exang": ("Exercise Angina", "വ്യായാമ നെഞ്ചുവേദന"),
    "pregnancies": ("Pregnancies", "ഗർഭധാരണ എണ്ണം"),
    "glucose": ("Glucose (mg/dL)", "ഗ്ലൂക്കോസ് അളവ്"),
    "bp": ("Blood Pressure (mmHg)", "രക്തസമ്മർദ്ദം (BP)"),
    "bmi": ("BMI (kg/m²)", "ശരീരഭാര സൂചിക (BMI)"),
    "dpf": ("Family Genetic Score", "പാരമ്പര്യ ഘടകം"),
    "sg": ("Urine Specific Gravity", "മൂത്രത്തിന്റെ സാന്ദ്രത"),
    "al": ("Urine Albumin", "മൂത്രത്തിലെ ആൽബുമിൻ"),
    "bgr": ("Random Blood Glucose (mg/dL)", "റാൻഡം ബ്ലഡ് ഗ്ലൂക്കോസ്"),
    "bu": ("Blood Urea (mg/dL)", "ബ്ലഡ് യൂറിയ"),
    "sc": ("Serum Creatinine (mg/dL)", "സെറം ക്രിയാറ്റിനിൻ"),
    "hemo": ("Hemoglobin (g/dL)", "ഹീമോഗ്ലോബിൻ"),
}

RED_FLAG_KEYWORDS = [
    ("chest pain", "Cardiology", "Acute Coronary Syndrome / Angina"),
    ("നെഞ്ചുവേദന", "Cardiology", "Acute Coronary Syndrome / Angina"),
    ("നെഞ്ചിൽ വേദന", "Cardiology", "Acute Coronary Syndrome / Angina"),
    ("nenju vedana", "Cardiology", "Acute Coronary Syndrome / Angina"),
    ("breathing difficulty", "Emergency", "Acute Respiratory Distress"),
    ("shortness of breath", "Emergency", "Acute Respiratory Distress"),
    ("ശ്വാസംമുട്ടൽ", "Emergency", "Acute Respiratory Distress"),
    ("ശ്വാസം മുട്ടൽ", "Emergency", "Acute Respiratory Distress"),
    ("shwasam muttal", "Emergency", "Acute Respiratory Distress"),
    ("vomiting blood", "Emergency", "Acute GI Bleeding"),
    ("രക്തം ഛർദ്ദി", "Emergency", "Acute GI Bleeding"),
    ("unconscious", "Emergency", "Syncope / Neurological Emergency"),
    ("fainting", "Emergency", "Syncope / Neurological Emergency"),
    ("ബോധരഹിത", "Emergency", "Syncope / Neurological Emergency"),
    ("heavy bleeding", "Emergency", "Acute Hemorrhage"),
    ("രക്തസ്രാവം", "Emergency", "Acute Hemorrhage"),
]


class RiskRequest(BaseModel):
    disease: str
    inputs: Dict[str, float]
    language: str = "ml"


class TriageRequest(BaseModel):
    text: str
    patient_age: int = -1
    language: str = "ml"


def compute_ckd_epi_2021_egfr(sc: float, age: float, sex: int) -> Dict[str, object]:
    """Race-free CKD-EPI 2021 Creatinine Equation."""
    sc = max(sc, 0.2)
    age = max(age, 18.0)
    if sex == 0:  # Female
        kappa, alpha, mult = 0.7, -0.241, 143.704
    else:  # Male
        kappa, alpha, mult = 0.9, -0.302, 142.0

    ratio = sc / kappa
    egfr = mult * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200) * (0.9938 ** age)
    egfr_val = round(float(egfr))

    if egfr_val >= 90:
        stage, desc_en, desc_ml = "G1", "Normal or high kidney filtration", "സാധാരണ വൃക്ക പ്രവർത്തനം (G1)"
    elif egfr_val >= 60:
        stage, desc_en, desc_ml = "G2", "Mildly reduced kidney filtration", "നേരിയ കുറവ് (Mildly reduced · G2)"
    elif egfr_val >= 45:
        stage, desc_en, desc_ml = "G3a", "Mild to moderately reduced", "മിതമായ കുറവ് (G3a)"
    elif egfr_val >= 30:
        stage, desc_en, desc_ml = "G3b", "Moderate to severely reduced", "കൂടുതൽ കുറവ് (G3b)"
    elif egfr_val >= 15:
        stage, desc_en, desc_ml = "G4", "Severely reduced kidney function", "ഗുരുതരമായ കുറവ് (G4)"
    else:
        stage, desc_en, desc_ml = "G5", "Kidney failure range", "വൃക്ക സ്തംഭന പരിധി (G5)"

    return {
        "value": egfr_val,
        "stage": stage,
        "description_en": desc_en,
        "description_ml": desc_ml,
    }


def extract_shap_values(explainer, scaled_row: np.ndarray, pos_idx: int) -> np.ndarray:
    sv = explainer.shap_values(scaled_row)
    if isinstance(sv, list):
        return np.array(sv[pos_idx][0], dtype=float)
    sv_arr = np.array(sv, dtype=float)
    if sv_arr.ndim == 3:
        return sv_arr[0, :, pos_idx]
    return sv_arr[0]


def run_clinical_rule_engine(disease: str, inputs: Dict[str, float]) -> List[Dict[str, str]]:
    obs = []
    if disease == "kidney":
        sc = inputs.get("sc", 0)
        obs.append({
            "parameter": "Serum Creatinine",
            "value": f"{sc} mg/dL",
            "status_en": "Elevated (>1.5)" if sc > 1.5 else ("Borderline (1.2–1.5; age/sex dependent)" if sc > 1.2 else "Within normal range (0.6–1.2)"),
            "status_ml": "ഉയർന്ന നിലയിൽ (>1.5)" if sc > 1.5 else ("ബോർഡർലൈൻ (1.2–1.5; പ്രായവും ലിംഗവും പരിഗണിക്കണം)" if sc > 1.2 else "സാധാരണ പരിധിയിൽ (0.6–1.2)"),
        })
        bu = inputs.get("bu", 0)
        obs.append({
            "parameter": "Blood Urea",
            "value": f"{bu} mg/dL",
            "status_en": "Elevated (>45)" if bu > 45 else ("Borderline (20–45; verify lab range)" if bu > 20 else "Normal lab range (7–20)"),
            "status_ml": "ഉയർന്ന നിരക്ക് (>45)" if bu > 45 else ("ബോർഡർലൈൻ (20–45; ലാബ് റേഞ്ച് നോക്കുക)" if bu > 20 else "സാധാരണ ലാബ് പരിധിയിൽ"),
        })
        hemo = inputs.get("hemo", 0)
        obs.append({
            "parameter": "Hemoglobin",
            "value": f"{hemo} g/dL",
            "status_en": "Low (<11.5; check anemia)" if hemo < 11.5 else ("Age & sex dependent (11.5–13.5)" if hemo <= 13.5 else "Normal range (>13.5)"),
            "status_ml": "കുറഞ്ഞ അളവ് (<11.5)" if hemo < 11.5 else ("പ്രായവും ലിംഗഭേദവും അനുസരിച്ച് മാറാം (പുരുഷന്മാരിൽ കുറവാകാം; സ്ത്രീകളിൽ സാധാരണം)" if hemo <= 13.5 else "സാധാരണ നിലയിൽ"),
        })
        bgr = inputs.get("bgr", 0)
        obs.append({
            "parameter": "Random Blood Glucose",
            "value": f"{bgr} mg/dL",
            "status_en": "High (>=200; confirm with HbA1c)" if bgr >= 200 else ("Needs context (140–199; single value cannot confirm diabetes)" if bgr >= 140 else "Normal random range (<140)"),
            "status_ml": "ഉയർന്ന നിരക്ക് (>=200)" if bgr >= 200 else ("കൂടുതൽ പരിശോധന ആവശ്യമാണ് (ഒറ്റ റീഡിംഗ് കൊണ്ട് പ്രമേഹം ഉറപ്പിക്കാനാവില്ല)" if bgr >= 140 else "സാധാരണ പരിധിയിൽ (<140)"),
        })
    elif disease == "heart":
        bp = inputs.get("trestbps", 0)
        obs.append({
            "parameter": "Resting Blood Pressure",
            "value": f"{int(bp)} mmHg",
            "status_en": "Elevated (>=130 mmHg)" if bp >= 130 else "Normal (<130 mmHg)",
            "status_ml": "ഉയർന്ന രക്തസമ്മർദ്ദം (>=130)" if bp >= 130 else "സാധാരണ രക്തസമ്മർദ്ദം (<130)",
        })
        chol = inputs.get("chol", 0)
        obs.append({
            "parameter": "Serum Cholesterol",
            "value": f"{int(chol)} mg/dL",
            "status_en": "High (>=240)" if chol >= 240 else ("Borderline (200–239)" if chol >= 200 else "Desirable (<200)"),
            "status_ml": "ഉയർന്ന കൊളസ്ട്രോൾ (>=240)" if chol >= 240 else ("ബോർഡർലൈൻ (200–239)" if chol >= 200 else "സാധാരണ നിലയിൽ (<200)"),
        })
    elif disease == "diabetes":
        glu = inputs.get("glucose", 0)
        obs.append({
            "parameter": "Plasma Glucose",
            "value": f"{int(glu)} mg/dL",
            "status_en": "Elevated (>=140; confirm with HbA1c/Fasting)" if glu >= 140 else "Normal range (<140)",
            "status_ml": "ഉയർന്ന നിരക്ക് — HbA1c/ഫാസ്റ്റിംഗ് ടെസ്റ്റ് വഴി ഉറപ്പിക്കുക" if glu >= 140 else "സാധാരണ പരിധിയിൽ (<140)",
        })
        bmi = inputs.get("bmi", 0)
        obs.append({
            "parameter": "BMI",
            "value": f"{bmi} kg/m²",
            "status_en": "Overweight/Obese (>=25)" if bmi >= 25 else "Healthy BMI (18.5–24.9)",
            "status_ml": "അമിതഭാര പരിധി (>=25)" if bmi >= 25 else "സാധാരണ ശരീരഭാരം (18.5–24.9)",
        })
    return obs


@app.get("/")
def health_check():
    return {"status": "online", "engine": "Aleena Hybrid AI Engine v5.0"}


@app.get("/metrics")
def get_model_metrics():
    data = {d: {"selected_model": b["model_name"], "evaluation": b["metrics"]} for d, b in BUNDLES.items()}
    data["symptom_triage_nlp"] = TRIAGE_BUNDLE["metrics"]
    return data


@app.post("/risk")
def predict_disease_risk(req: RiskRequest):
    disease = req.disease.lower().strip()
    if disease not in BUNDLES:
        raise HTTPException(status_code=400, detail="Invalid disease.")

    bundle = BUNDLES[disease]
    features: List[str] = bundle["features"]
    scaler = bundle["scaler"]
    model = bundle["model"]
    explainer = bundle["explainer"]
    pos_idx = int(bundle.get("pos_class_idx", 1))

    raw_values = []
    for f in features:
        if f not in req.inputs:
            raise HTTPException(status_code=422, detail=f"Missing input: {f}")
        raw_values.append(float(req.inputs[f]))

    X_scaled = scaler.transform(np.array([raw_values]))
    prob = float(model.predict_proba(X_scaled)[0][pos_idx])
    score = round(prob, 2)
    risk_percent = round(prob * 100, 1)

    if prob >= 0.65:
        risk_band = "High"
        risk_band_ml = "ഉയർന്ന സാധ്യത (High Screening Band)"
    elif prob >= 0.35:
        risk_band = "Moderate"
        risk_band_ml = "മിതമായ സാധ്യത (Moderate Screening Band)"
    else:
        risk_band = "Low"
        risk_band_ml = "കുറഞ്ഞ സാധ്യത (Low Screening Band)"

    title_en, title_ml = DISEASE_TITLES[disease]
    clinical_obs = run_clinical_rule_engine(disease, req.inputs)

    egfr_data: Optional[Dict[str, object]] = None
    discordance_en = ""
    discordance_ml = ""

    if disease == "kidney":
        sex_val = int(req.inputs.get("sex", 1))
        egfr_data = compute_ckd_epi_2021_egfr(req.inputs["sc"], req.inputs["age"], sex_val)
        if risk_band == "High" and egfr_data["stage"] in ["G1", "G2"]:
            discordance_en = "⚠️ Clinical Rule vs ML Notice: eGFR indicates normal/mildly reduced filtration (G1/G2), while ML screening score is elevated due to urine/secondary markers. Do not rely on ML alone — consult a physician."
            discordance_ml = "⚠️ ശ്രദ്ധിക്കുക: eGFR പ്രകാരം വൃക്ക പ്രവർത്തനം സാധാരണം/നേരിയ കുറവ് (G1/G2) മാത്രമാണ്; മറ്റ് മാർക്കറുകൾ കാരണമാണ് ML സ്കോർ ഉയർന്നത്. ML മാത്രം വിശ്വസിക്കരുത് — ഡോക്ടറെ കാണുക."

    recommended_dept = "Cardiology" if disease == "heart" else ("Endocrinology" if disease == "diabetes" else "General Medicine")

    shap_vals = extract_shap_values(explainer, X_scaled, pos_idx)
    drivers_up = []
    drivers_down = []
    all_shap = []

    for idx, feat in enumerate(features):
        en_lbl, ml_lbl = FEATURE_LABELS.get(feat, (feat, feat))
        imp = round(float(shap_vals[idx]), 3)
        entry = {
            "feature": en_lbl,
            "feature_ml": ml_lbl,
            "value": raw_values[idx],
            "impact": imp,
            "plain_en": f"{en_lbl} ({raw_values[idx]}) increases screening score" if imp > 0 else f"{en_lbl} ({raw_values[idx]}) lowers screening score",
            "plain_ml": f"{ml_lbl} ({raw_values[idx]}) സ്കോർ ഉയർത്തുന്നു" if imp > 0 else f"{ml_lbl} ({raw_values[idx]}) സ്കോർ കുറയ്ക്കുന്നു"
        }
        all_shap.append(entry)
        if imp > 0.005:
            drivers_up.append(entry)
        elif imp < -0.005:
            drivers_down.append(entry)

    drivers_up.sort(key=lambda x: x["impact"], reverse=True)
    drivers_down.sort(key=lambda x: x["impact"])
    all_shap.sort(key=lambda x: abs(x["impact"]), reverse=True)

    message_en = f"{title_en}: {risk_band} Screening Band (Calibrated Score: {score})."
    message_ml = f"{title_ml}: {risk_band_ml} (Score: {score})."

    return {
        "disease": disease,
        "disease_title_en": title_en,
        "disease_title_ml": title_ml,
        "risk_band": risk_band,
        "risk_band_ml": risk_band_ml,
        "score": score,
        "risk_percent": risk_percent,
        "model_used": bundle["model_name"],
        "egfr": egfr_data,
        "discordance_en": discordance_en,
        "discordance_ml": discordance_ml,
        "clinical_observations": clinical_obs,
        "drivers_up": drivers_up,
        "drivers_down": drivers_down,
        "all_shap_features": all_shap,
        "message_en": message_en,
        "message_ml": message_ml,
        "suggested_department": recommended_dept,
        "disclaimer": "Educational AI screening only — not a confirmed medical diagnosis. Please consult a doctor."
    }


def extract_structured_symptoms(text: str) -> Dict[str, str]:
    clean = text.strip()
    lower = clean.lower()
    duration = "Not specified"
    for pat in [r"(\d+\s*(?:days?|weeks?|months?|hours?))", r"(\d+\s*(?:ദിവസമായി|ദിവസം|ആഴ്ചയായി))", r"(ഇന്നലെ\s*മുതൽ|രാവിലെ\s*മുതൽ)"]:
        m = re.search(pat, clean, flags=re.IGNORECASE)
        if m:
            duration = m.group(1)
            break

    if any(w in lower for w in ["severe", "unbearable", "high", "heavy", "കഠിനമായ", "വല്ലാതെ", "കടുത്ത"]):
        severity = "Severe"
    elif any(w in lower for w in ["mild", "slight", "little", "ചെറിയ", "കുറച്ച്"]):
        severity = "Mild"
    else:
        severity = "Moderate"

    core = re.sub(r"\b(for\s+\d+\s*(?:days?|weeks?|months?|hours?)|\d+\s*(?:ദിവസമായി|ആഴ്ചയായി)|ഇന്നലെ\s*മുതൽ)\b", "", clean, flags=re.IGNORECASE).strip(" ,.-")
    return {"symptom": core or clean, "duration": duration, "severity": severity}


def score_to_tier(score: float) -> str:
    return "High Match" if score >= 0.65 else ("Medium Match" if score >= 0.35 else "Low Match")


@app.post("/triage")
def smart_triage(req: TriageRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Symptom text cannot be empty.")

    dept_pipe = TRIAGE_BUNDLE["dept_pipeline"]
    urg_pipe = TRIAGE_BUNDLE["urg_pipeline"]
    disease_pipe = TRIAGE_BUNDLE["disease_pipeline"]

    dept_probs = dept_pipe.predict_proba([text])[0]
    best_idx = int(np.argmax(dept_probs))
    max_score = float(dept_probs[best_idx])
    pred_dept = str(dept_pipe.classes_[best_idx])
    unclear_fallback = max_score < 0.40
    if unclear_fallback:
        pred_dept = "General Medicine"

    pred_urgency = str(urg_pipe.predict([text])[0])
    cond_probs = disease_pipe.predict_proba([text])[0]
    top3_idx = np.argsort(cond_probs)[::-1][:3]
    doctor_suggestions = []
    for idx in top3_idx:
        cond_name = str(disease_pipe.classes_[idx])
        if "Unclear" not in cond_name:
            sc_val = round(float(cond_probs[idx]), 2)
            doctor_suggestions.append({"condition": cond_name, "match_tier": score_to_tier(sc_val), "match_score": sc_val})

    red_flag_triggered = False
    red_flag_reason = ""
    for kw, override_dept, override_cond in RED_FLAG_KEYWORDS:
        if kw in text.lower():
            red_flag_triggered = True
            pred_urgency = "Emergency"
            pred_dept = override_dept
            unclear_fallback = False
            red_flag_reason = f"Critical symptom detected ('{kw}')."
            doctor_suggestions.insert(0, {"condition": override_cond, "match_tier": "Red-Flag Rule", "match_score": 1.0})
            doctor_suggestions = doctor_suggestions[:3]
            break

    pediatric_routed = False
    if 0 <= req.patient_age < 14 and not red_flag_triggered and pred_dept in ["General Medicine", "Cardiology", "Endocrinology"]:
        pred_dept = "Pediatrics"
        pediatric_routed = True

    structured = extract_structured_symptoms(text)
    if red_flag_triggered or pred_urgency == "Emergency":
        advice_ml = "🚨 അടിയന്തര ശ്രദ്ധ ആവശ്യമാണ്! ഉടൻ തന്നെ Aleena Care എമർജൻസി വിഭാഗത്തിൽ എത്തുക."
        advice_en = "🚨 Emergency Alert! Visit Aleena Care Emergency Department immediately."
    elif unclear_fallback:
        advice_ml = "ℹ️ ലക്ഷണങ്ങൾ വ്യക്തമല്ലാത്തതിനാൽ പ്രാഥമിക പരിശോധനയ്ക്കായി General Medicine നിർദ്ദേശിക്കുന്നു."
        advice_en = "ℹ️ Unclear symptoms — recommending General Medicine for initial evaluation."
    elif pred_urgency == "Urgent":
        advice_ml = f"⚠️ ഇന്ന് തന്നെ {pred_dept} വിഭാഗത്തിലെ ഡോക്ടറെ കാണുന്നത് ഉചിതമായിരിക്കും."
        advice_en = f"⚠️ Urgent consultation advised today with {pred_dept}."
    else:
        advice_ml = f"✅ {pred_dept} വിഭാഗത്തിൽ അപ്പോയിന്റ്മെന്റ് ബുക്ക് ചെയ്യാവുന്നതാണ്."
        advice_en = f"✅ Routine appointment recommended under {pred_dept}."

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
            "clinical_disclaimer": "AI Suggestion — Clinical judgement required.",
            "probable_conditions": doctor_suggestions
        }
    }
