import math
import os
import re
from datetime import datetime, timezone
import joblib
import numpy as np
from fastapi import FastAPI, Header, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Optional

API_SECRET_KEY = os.getenv("ALEENA_API_KEY", "aleena-care-v1-secret-2026")
MODEL_VERSION = "v8.1.0-safety-gated"

app = FastAPI(
    title="Aleena / Cura7 AI Engine",
    description="Safety-Gated Hybrid Clinical AI (Red-Flag Gate -> OOD/Missing Gate -> Calibrated ML + SHAP)",
    version=MODEL_VERSION
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def verify_api_key(x_api_key: Optional[str] = Header(default=None)):
    if x_api_key != API_SECRET_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized: Invalid or missing X-API-Key header.")


BUNDLES = {
    "heart": joblib.load("models/heart_bundle.pkl"),
    "diabetes": joblib.load("models/diabetes_bundle.pkl"),
    "kidney": joblib.load("models/kidney_bundle.pkl"),
}
TRIAGE_BUNDLE = joblib.load("models/triage_bundle.pkl")

DISEASE_TITLES = {
    "heart": ("Heart Health Screening", "ഹൃദയാരോഗ്യ പരിശോധന"),
    "diabetes": ("Diabetes Health Screening", "പ്രമേഹ ആരോഗ്യ പരിശോധന"),
    "kidney": ("Kidney Health Screening", "വൃക്കരോഗ ആരോഗ്യ പരിശോധന"),
}

REQUIRED_FEATURES = {
    "heart": ["age", "cp", "trestbps", "exang"],
    "diabetes": ["glucose", "bmi", "age"],
    "kidney": ["age", "sc", "bu", "hemo"],
}

VALIDATED_AGE_RANGES = {
    "heart": (29, 77),
    "diabetes": (21, 75),
    "kidney": (18, 80),
}

FEATURE_LABELS = {
    "age": ("Age", "പ്രായം"),
    "sex": ("Biological sex", "ലിംഗഭേദം"),
    "cp": ("Chest pain type", "നെഞ്ചുവേദനയുടെ സ്വഭാവം"),
    "trestbps": ("Resting systolic BP", "വിശ്രമിക്കുമ്പോഴുള്ള രക്തസമ്മർദ്ദം (BP)"),
    "chol": ("Serum cholesterol", "കൊളസ്ട്രോൾ"),
    "fbs": ("Fasting blood sugar > 120", "വെറുംവയറ്റിലെ ഷുഗർ > 120"),
    "thalach": ("Max exercise heart rate", "വ്യായാമ ടെസ്റ്റിലെ പരമാവധി ഹൃദയമിടിപ്പ്"),
    "exang": ("Exercise-induced chest pain", "വ്യായാമ സമയത്തെ നെഞ്ചുവേദന"),
    "pregnancies": ("Pregnancies", "ഗർഭധാരണ എണ്ണം"),
    "glucose": ("2-Hour OGTT glucose", "2-മണിക്കൂർ OGTT ഗ്ലൂക്കോസ്"),
    "bp": ("Diastolic BP", "താഴത്തെ രക്തസമ്മർദ്ദം (Diastolic BP)"),
    "bmi": ("BMI", "ശരീരഭാര സൂചിക (BMI)"),
    "dpf": ("Family genetic score", "പാരമ്പര്യ ഘടകം"),
    "sg": ("Urine specific gravity", "മൂത്രത്തിന്റെ സാന്ദ്രത"),
    "al": ("Urine albumin", "മൂത്രത്തിലെ ആൽബുമിൻ"),
    "bgr": ("Random blood glucose", "റാൻഡം ബ്ലഡ് ഗ്ലൂക്കോസ്"),
    "bu": ("Blood urea", "ബ്ലഡ് യൂറിയ"),
    "sc": ("Serum creatinine", "സെറം ക്രിയാറ്റിനിൻ"),
    "hemo": ("Hemoglobin", "ഹീമോഗ്ലോബിൻ"),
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
    inputs: Dict[str, Optional[float]]
    language: str = "ml"


class TriageRequest(BaseModel):
    text: str
    patient_age: int = -1
    language: str = "ml"


def format_human_value(feat: str, val: Optional[float], lang: str) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "Unavailable" if lang == "en" else "ലഭ്യമല്ല"
    iv = int(round(val))
    if feat == "sex":
        return ("Male" if iv == 1 else "Female") if lang == "en" else ("പുരുഷൻ" if iv == 1 else "സ്ത്രീ")
    if feat == "cp":
        en_map = {0: "None", 1: "Non-anginal pain", 2: "Atypical angina", 3: "Typical angina"}
        ml_map = {0: "ഇല്ല", 1: "ഹൃദയസംബന്ധമല്ലാത്ത വേദന", 2: "അസാധാരണ നെഞ്ചുവേദന", 3: "നടക്കുമ്പോൾ നെഞ്ച് മുറുകുന്ന വേദന"}
        return en_map.get(iv, str(iv)) if lang == "en" else ml_map.get(iv, str(iv))
    if feat in ("exang", "fbs"):
        return ("Yes" if iv == 1 else "No") if lang == "en" else ("ഉണ്ട്" if iv == 1 else "ഇല്ല")
    if feat == "al":
        return ("Negative" if iv == 0 else f"Positive (+{iv})") if lang == "en" else ("ഇല്ല" if iv == 0 else f"ഉണ്ട് (+{iv})")
    if feat == "age":
        return f"{iv} years" if lang == "en" else f"{iv} വയസ്സ്"
    if feat in ("trestbps", "bp"):
        return f"{iv} mmHg"
    if feat in ("chol", "glucose", "bgr", "bu"):
        return f"{iv} mg/dL"
    if feat == "thalach":
        return f"{iv} bpm"
    if feat == "sc":
        return f"{val} mg/dL"
    if feat == "hemo":
        return f"{val} g/dL"
    return str(iv if val == iv else val)


def build_clinical_observations(disease: str, inputs: Dict[str, Optional[float]]) -> List[Dict[str, str]]:
    """Includes bilingual parameter names (parameter + parameter_ml) for clean localization."""
    obs = []
    if disease == "heart":
        exang = inputs.get("exang")
        cp = inputs.get("cp")
        if exang == 1.0:
            obs.append({
                "parameter": "Exercise-induced chest pain",
                "parameter_ml": "വ്യായാമ സമയത്തെ നെഞ്ചുവേദന",
                "value": "Yes",
                "value_ml": "ഉണ്ട്",
                "status_en": "Reported — requires prompt medical evaluation",
                "status_ml": "റിപ്പോർട്ട് ചെയ്തിട്ടുണ്ട് — ഡോക്ടറുടെ പരിശോധന ആവശ്യമാണ്"
            })
        if cp is not None and cp > 0:
            obs.append({
                "parameter": "Chest pain type",
                "parameter_ml": "നെഞ്ചുവേദനയുടെ സ്വഭാവം",
                "value": format_human_value("cp", cp, "en"),
                "value_ml": format_human_value("cp", cp, "ml"),
                "status_en": "Active symptom — clinical check advised",
                "status_ml": "ലക്ഷണം നിലവിലുണ്ട് — വൈദ്യപരിശോധന വേണം"
            })

        bp = inputs.get("trestbps")
        if bp is not None:
            s_en = "High (≥130 mmHg)" if bp >= 130 else ("Elevated (120–129 mmHg)" if bp >= 120 else "Normal (<120 mmHg)")
            s_ml = "ഉയർന്ന നില (≥130 mmHg)" if bp >= 130 else ("അല്പം ഉയർന്നത് (120–129 mmHg)" if bp >= 120 else "സാധാരണ നില (<120 mmHg)")
            obs.append({
                "parameter": "Resting Systolic BP",
                "parameter_ml": "വിശ്രമിക്കുമ്പോഴുള്ള രക്തസമ്മർദ്ദം (BP)",
                "value": f"{int(bp)} mmHg",
                "value_ml": f"{int(bp)} mmHg",
                "status_en": s_en,
                "status_ml": s_ml
            })

        chol = inputs.get("chol")
        if chol is None:
            obs.append({
                "parameter": "Serum Cholesterol",
                "parameter_ml": "കൊളസ്ട്രോൾ",
                "value": "Unavailable",
                "value_ml": "ലഭ്യമല്ല",
                "status_en": "Data not provided",
                "status_ml": "വിവരം നൽകിയിട്ടില്ല"
            })
        else:
            s_en = "High (≥240 mg/dL)" if chol >= 240 else ("Borderline (200–239 mg/dL)" if chol >= 200 else "Normal (<200 mg/dL)")
            s_ml = "ഉയർന്ന നില (≥240 mg/dL)" if chol >= 240 else ("ബോർഡർലൈൻ (200–239 mg/dL)" if chol >= 200 else "സാധാരണ നില (<200 mg/dL)")
            obs.append({
                "parameter": "Serum Cholesterol",
                "parameter_ml": "കൊളസ്ട്രോൾ",
                "value": f"{int(chol)} mg/dL",
                "value_ml": f"{int(chol)} mg/dL",
                "status_en": s_en,
                "status_ml": s_ml
            })

        hr = inputs.get("thalach")
        if hr is None:
            obs.append({
                "parameter": "Max Exercise Heart Rate",
                "parameter_ml": "വ്യായാമ ടെസ്റ്റിലെ പരമാവധി ഹൃദയമിടിപ്പ്",
                "value": "Unavailable",
                "value_ml": "ലഭ്യമല്ല",
                "status_en": "Data not provided",
                "status_ml": "വിവരം നൽകിയിട്ടില്ല"
            })
        else:
            obs.append({
                "parameter": "Max Exercise Heart Rate",
                "parameter_ml": "വ്യായാമ ടെസ്റ്റിലെ പരമാവധി ഹൃദയമിടിപ്പ്",
                "value": f"{int(hr)} bpm",
                "value_ml": f"{int(hr)} bpm",
                "status_en": "Recorded from exercise test",
                "status_ml": "വ്യായാമ ടെസ്റ്റിൽ രേഖപ്പെടുത്തിയത്"
            })

    elif disease == "diabetes":
        glu = inputs.get("glucose")
        if glu is not None:
            s_en = "High (≥200 mg/dL)" if glu >= 200 else ("Borderline (140–199 mg/dL)" if glu >= 140 else "Normal (<140 mg/dL)")
            s_ml = "ഉയർന്ന നിരക്ക് (≥200 mg/dL)" if glu >= 200 else ("ബോർഡർലൈൻ (140–199 mg/dL)" if glu >= 140 else "സാധാരണ നില (<140 mg/dL)")
            obs.append({
                "parameter": "2-Hour OGTT Glucose",
                "parameter_ml": "2-മണിക്കൂർ OGTT ഗ്ലൂക്കോസ്",
                "value": f"{int(glu)} mg/dL",
                "value_ml": f"{int(glu)} mg/dL",
                "status_en": s_en,
                "status_ml": s_ml
            })
        bmi = inputs.get("bmi")
        if bmi is not None:
            obs.append({
                "parameter": "Body Mass Index (BMI)",
                "parameter_ml": "ശരീരഭാര സൂചിക (BMI)",
                "value": f"{bmi} kg/m²",
                "value_ml": f"{bmi} kg/m²",
                "status_en": "Overweight/Obese (≥25)" if bmi >= 25 else "Healthy range (18.5–24.9)",
                "status_ml": "അമിതഭാര പരിധി (≥25)" if bmi >= 25 else "സാധാരണ ശരീരഭാരം (18.5–24.9)"
            })

    elif disease == "kidney":
        sc = inputs.get("sc")
        if sc is not None:
            obs.append({
                "parameter": "Serum Creatinine",
                "parameter_ml": "സെറം ക്രിയാറ്റിനിൻ",
                "value": f"{sc} mg/dL",
                "value_ml": f"{sc} mg/dL",
                "status_en": "Elevated (>1.5 mg/dL)" if sc > 1.5 else ("Borderline (1.2–1.5)" if sc > 1.2 else "Normal (0.6–1.2 mg/dL)"),
                "status_ml": "ഉയർന്ന നില (>1.5 mg/dL)" if sc > 1.5 else ("ബോർഡർലൈൻ (1.2–1.5)" if sc > 1.2 else "സാധാരണ നില (0.6–1.2 mg/dL)")
            })
        bu = inputs.get("bu")
        if bu is not None:
            obs.append({
                "parameter": "Blood Urea",
                "parameter_ml": "ബ്ലഡ് യൂറിയ",
                "value": f"{int(bu)} mg/dL",
                "value_ml": f"{int(bu)} mg/dL",
                "status_en": "Elevated (>45 mg/dL)" if bu > 45 else ("Borderline (40–45)" if bu > 40 else "Normal (15–40 mg/dL)"),
                "status_ml": "ഉയർന്ന നിരക്ക് (>45 mg/dL)" if bu > 45 else ("ബോർഡർലൈൻ (40–45)" if bu > 40 else "സാധാരണ നില (15–40 mg/dL)")
            })
        hemo = inputs.get("hemo")
        if hemo is not None:
            obs.append({
                "parameter": "Hemoglobin",
                "parameter_ml": "ഹീമോഗ്ലോബിൻ",
                "value": f"{hemo} g/dL",
                "value_ml": f"{hemo} g/dL",
                "status_en": "Low (<11.5 g/dL)" if hemo < 11.5 else ("Borderline (11.5–13.5)" if hemo <= 13.5 else "Normal (>13.5 g/dL)"),
                "status_ml": "കുറഞ്ഞ അളവ് (<11.5 g/dL)" if hemo < 11.5 else ("പ്രായവും ലിംഗവും അനുസരിച്ച് മാറാം" if hemo <= 13.5 else "സാധാരണ നില (>13.5 g/dL)")
            })

    return obs


def compute_ckd_epi_2021_egfr(sc: float, age: float, sex: int) -> Dict[str, object]:
    sc = max(sc, 0.2)
    age = max(age, 18.0)
    kappa, alpha, mult = (0.7, -0.241, 143.704) if sex == 0 else (0.9, -0.302, 142.0)
    ratio = sc / kappa
    egfr_val = round(float(mult * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200) * (0.9938 ** age)))

    if egfr_val >= 90:
        stage, desc_en, desc_ml = "G1", "Normal kidney filtration", "സാധാരണ വൃക്ക പ്രവർത്തനം"
    elif egfr_val >= 60:
        stage, desc_en, desc_ml = "G2", "Mildly reduced filtration", "നേരിയ കുറവ്"
    elif egfr_val >= 45:
        stage, desc_en, desc_ml = "G3a", "Mild to moderately reduced", "മിതമായ കുറവ്"
    elif egfr_val >= 30:
        stage, desc_en, desc_ml = "G3b", "Moderate to severely reduced", "കൂടുതൽ കുറവ്"
    elif egfr_val >= 15:
        stage, desc_en, desc_ml = "G4", "Severely reduced kidney function", "ഗുരുതരമായ കുറവ്"
    else:
        stage, desc_en, desc_ml = "G5", "Kidney failure range", "വൃക്ക സ്തംഭന പരിധി"

    return {"value": egfr_val, "stage": stage, "description_en": desc_en, "description_ml": desc_ml}


def extract_shap_values(explainer, row_for_shap: np.ndarray, pos_idx: int) -> np.ndarray:
    sv = explainer.shap_values(row_for_shap)
    if isinstance(sv, list):
        return np.array(sv[pos_idx][0], dtype=float)
    sv_arr = np.array(sv, dtype=float)
    if sv_arr.ndim == 3:
        return sv_arr[0, :, pos_idx]
    return sv_arr[0]


def score_vector(bundle, raw_vals: List[float]) -> float:
    scaler = bundle["scaler"]
    imputer = bundle.get("imputer")
    model = bundle["model"]
    pos_idx = int(bundle.get("pos_class_idx", 1))
    X_scaled = scaler.transform(np.array([raw_vals], dtype=float))
    if imputer is not None:
        X_scaled = imputer.transform(X_scaled)
    return float(model.predict_proba(X_scaled)[0][pos_idx])


@app.get("/")
def health_check():
    return {"status": "online", "engine": "Aleena / Cura7 Safety-Gated AI Engine", "version": MODEL_VERSION}


@app.get("/metrics")
def get_model_metrics():
    data = {
        d: {
            "selected_model": b["model_name"],
            "model_version": MODEL_VERSION,
            "validated_age_range": VALIDATED_AGE_RANGES[d],
            "training_ranges": b.get("ranges", {}),
            "evaluation": b["metrics"]
        }
        for d, b in BUNDLES.items()
    }
    data["symptom_triage_nlp"] = TRIAGE_BUNDLE["metrics"]
    return data


@app.post("/risk", dependencies=[Depends(verify_api_key)])
def predict_disease_risk(req: RiskRequest):
    disease = req.disease.lower().strip()
    if disease not in BUNDLES:
        raise HTTPException(status_code=400, detail="Invalid disease module.")

    for req_feat in REQUIRED_FEATURES[disease]:
        if req.inputs.get(req_feat) is None:
            raise HTTPException(status_code=422, detail=f"Missing required field: {req_feat}")

    bundle = BUNDLES[disease]
    features: List[str] = bundle["features"]
    ranges = bundle.get("ranges", {})
    title_en, title_ml = DISEASE_TITLES[disease]
    recommended_dept = "Cardiology" if disease == "heart" else ("Endocrinology" if disease == "diabetes" else "General Medicine")

    age_val = int(round(float(req.inputs["age"])))
    min_age, max_age = VALIDATED_AGE_RANGES[disease]
    age_range_str = f"{min_age}–{max_age} years"
    age_range_ml = f"{min_age}–{max_age} വയസ്സ്"
    clinical_obs = build_clinical_observations(disease, req.inputs)

    egfr_data = None
    if disease == "kidney" and age_val >= 18:
        sex_in = req.inputs.get("sex")
        sc_f = float(req.inputs["sc"])
        if sex_in is None:
            e_m = compute_ckd_epi_2021_egfr(sc_f, float(age_val), 1)
            e_f = compute_ckd_epi_2021_egfr(sc_f, float(age_val), 0)
            egfr_data = {
                "is_range": True,
                "value": e_m["value"],
                "stage": f"{e_f['stage']}–{e_m['stage']}",
                "description_en": f"Male: {e_m['value']} ({e_m['stage']}) | Female: {e_f['value']} ({e_f['stage']})",
                "description_ml": f"പുരുഷൻ: {e_m['value']} ({e_m['stage']}) | സ്ത്രീ: {e_f['value']} ({e_f['stage']})"
            }
        else:
            egfr_data = compute_ckd_epi_2021_egfr(sc_f, float(age_val), int(sex_in))

    # =========================================================================
    # GATE 1: CLINICAL RED FLAG CHECK (SUPPRESSES SCORE IMMEDIATELY)
    # =========================================================================
    red_flags = []
    critical_alert_en, critical_alert_ml = "", ""

    if disease == "heart":
        exang = req.inputs.get("exang") or 0
        cp = req.inputs.get("cp") or 0
        bp = req.inputs.get("trestbps") or 0
        if exang == 1:
            red_flags.append("exercise_induced_chest_pain")
            critical_alert_en = "Exercise-induced chest pain reported. Prompt medical evaluation is required. If accompanied by severe chest pain, shortness of breath, sweating, or dizziness, call 108 or 112 immediately."
            critical_alert_ml = "വ്യായാമ സമയത്തെ നെഞ്ചുവേദന റിപ്പോർട്ട് ചെയ്തിട്ടുണ്ട്. വൈദ്യപരിശോധന ആവശ്യമാണ്. കഠിനമായ നെഞ്ചുവേദനയോ ശ്വാസതടസ്സമോ വിയർപ്പോ തലകറക്കമോ ഉണ്ടെങ്കിൽ ഉടൻ 108 അല്ലെങ്കിൽ 112 വിളിക്കുക."
        elif cp >= 2:
            red_flags.append("anginal_chest_pain")
            critical_alert_en = "Active anginal chest pain reported. Prompt medical evaluation is required. Call 108 or 112 immediately if pain worsens."
            critical_alert_ml = "നെഞ്ചുവേദന ലക്ഷണങ്ങൾ റിപ്പോർട്ട് ചെയ്തിട്ടുണ്ട്. ഉടൻ ഡോക്ടറുടെ പരിശോധന തേടുക. വേദന കൂടിയാൽ 108 അല്ലെങ്കിൽ 112 വിളിക്കുക."
        elif bp >= 180:
            red_flags.append("hypertensive_crisis")
            critical_alert_en = "Severely elevated blood pressure (>=180 mmHg). Seek urgent medical care or call 108 / 112."
            critical_alert_ml = "രക്തസമ്മർദ്ദം അപകടകരമാംവിധം ഉയർന്ന നിലയിലാണ് (>=180 mmHg). ഉടൻ വൈദ്യസഹായം തേടുക (108 / 112)."

    elif disease == "diabetes":
        glu = req.inputs.get("glucose") or 0
        if glu >= 300:
            red_flags.append("severe_hyperglycemia")
            critical_alert_en = "Severely elevated blood glucose (>=300 mg/dL). Prompt medical evaluation is required."
            critical_alert_ml = "രക്തത്തിലെ ഗ്ലൂക്കോസ് വളരെ ഉയർന്ന നിലയിലാണ് (>=300 mg/dL). ഉടൻ ഡോക്ടറെ കാണുക."

    elif disease == "kidney":
        sc = req.inputs.get("sc") or 0
        hemo = req.inputs.get("hemo") or 12
        if sc >= 4.0 or hemo <= 7.5:
            red_flags.append("critical_renal_or_anemia_marker")
            critical_alert_en = "Critical laboratory marker detected. Prompt specialist evaluation is required."
            critical_alert_ml = "ഗുരുതരമായ ലാബ് വ്യതിയാനം കാണുന്നു. ഉടൻ ഡോക്ടറുടെ പരിശോധന ആവശ്യമാണ്."

    if red_flags:
        return {
            "disease": disease,
            "disease_title_en": title_en,
            "disease_title_ml": title_ml,
            "prediction_status": "Suppressed",
            "show_score": False,
            "urgent_triage_alert": True,
            "status_badge_en": "Suppressed (Clinical Red Flag)",
            "status_badge_ml": "ഒഴിവാക്കി (അടിയന്തര ലക്ഷണം)",
            "headline_en": "Medical Attention Required",
            "headline_ml": "വൈദ്യപരിശോധന ആവശ്യമാണ്",
            "critical_alert_en": critical_alert_en,
            "critical_alert_ml": critical_alert_ml,
            "caution_range_en": "",
            "caution_range_ml": "",
            "info_missing_en": "",
            "info_missing_ml": "",
            "patient_age_en": f"{age_val} years",
            "patient_age_ml": f"{age_val} വയസ്സ്",
            "training_age_range_en": age_range_str,
            "training_age_range_ml": age_range_ml,
            "risk_probability_en": "Not calculated",
            "risk_probability_ml": "കണക്കാക്കിയിട്ടില്ല",
            "risk_band": "RedFlag",
            "score": None,
            "model_used": bundle["model_name"],
            "egfr": egfr_data,
            "clinical_observations": clinical_obs,
            "drivers_up": [],
            "drivers_down": [],
            "minor_factors": [],
            "all_shap_features": [],
            "suggested_department": recommended_dept,
            "disclaimer_en": "AI-assisted screening. Not a medical diagnosis.",
            "disclaimer_ml": "AI സഹായത്തോടെയുള്ള പ്രാഥമിക പരിശോധന മാത്രം. ഇതൊരു വൈദ്യശാസ്ത്ര രോഗനിർണ്ണയമല്ല.",
            "audit_log": {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_version": MODEL_VERSION,
                "gate_outcome": "SUPPRESSED_RED_FLAG",
                "red_flags": red_flags
            }
        }

    # =========================================================================
    # GATE 2: OUT-OF-DISTRIBUTION (OOD) & MISSING DATA VALIDATION (BEFORE ML)
    # =========================================================================
    missing_fields = [f for f in features if req.inputs.get(f) is None]
    ood_reasons_en = []
    ood_reasons_ml = []

    if age_val < min_age or age_val > max_age:
        ood_reasons_en.append(f"Patient is outside the model's validated age range ({age_range_str}).")
        ood_reasons_ml.append(f"രോഗിയുടെ പ്രായം മോഡൽ പരിശീലിച്ച പരിധിക്ക് ({age_range_ml}) പുറത്താണ്.")

    if disease == "diabetes" and req.inputs.get("sex") == 1.0:
        ood_reasons_en.append("Diabetes screening model is validated only for females aged 21–75.")
        ood_reasons_ml.append("ഈ പ്രമേഹ മോഡൽ 21–75 വയസ്സുള്ള സ്ത്രീകളിൽ മാത്രമാണ് സാധൂകരിച്ചിട്ടുള്ളത്.")

    for f in features:
        if f == "age":
            continue
        val = req.inputs.get(f)
        if val is not None and f in ranges:
            lo, hi = ranges[f]
            if float(val) < lo or float(val) > hi:
                en_l, ml_l = FEATURE_LABELS.get(f, (f, f))
                ood_reasons_en.append(f"{en_l} value is outside training distribution ({lo}–{hi}).")
                ood_reasons_ml.append(f"{ml_l} മോഡൽ പരിശീലന പരിധിക്ക് ({lo}–{hi}) പുറത്താണ്.")

    max_missing_allowed = 2 if disease == "kidney" else 1
    if len(missing_fields) > max_missing_allowed:
        miss_names_en = [FEATURE_LABELS.get(m, (m, m))[0] for m in missing_fields]
        miss_names_ml = [FEATURE_LABELS.get(m, (m, m))[1] for m in missing_fields]
        ood_reasons_en.append(f"Insufficient clinical data ({', '.join(miss_names_en)} unavailable) for a reliable prediction.")
        ood_reasons_ml.append(f"കൃത്യമായ പ്രവചനത്തിന് ആവശ്യമായ വിവരങ്ങൾ ലഭ്യമല്ല ({', '.join(miss_names_ml)}).")

    if ood_reasons_en:
        miss_en = [FEATURE_LABELS.get(m, (m, m))[0] for m in missing_fields]
        miss_ml = [FEATURE_LABELS.get(m, (m, m))[1] for m in missing_fields]
        return {
            "disease": disease,
            "disease_title_en": title_en,
            "disease_title_ml": title_ml,
            "prediction_status": "Unavailable",
            "show_score": False,
            "urgent_triage_alert": False,
            "status_badge_en": "Unavailable",
            "status_badge_ml": "ലഭ്യമല്ല",
            "headline_en": "AI Prediction Unavailable",
            "headline_ml": "AI പ്രവചനം ലഭ്യമല്ല",
            "critical_alert_en": "",
            "critical_alert_ml": "",
            "caution_range_en": " ".join(ood_reasons_en),
            "caution_range_ml": " ".join(ood_reasons_ml),
            "info_missing_en": f"Unavailable optional data: {', '.join(miss_en)}." if miss_en else "",
            "info_missing_ml": f"ലഭ്യമല്ലാത്ത ഓപ്ഷണൽ വിവരങ്ങൾ: {', '.join(miss_ml)}." if miss_ml else "",
            "patient_age_en": f"{age_val} years",
            "patient_age_ml": f"{age_val} വയസ്സ്",
            "training_age_range_en": age_range_str,
            "training_age_range_ml": age_range_ml,
            "risk_probability_en": "Estimate not reliable for this profile",
            "risk_probability_ml": "ഈ പ്രായത്തിന് / വിവരങ്ങൾക്ക് കണക്ക് വിശ്വസനീയമല്ല",
            "risk_band": "Unavailable",
            "score": None,
            "model_used": bundle["model_name"],
            "egfr": egfr_data,
            "clinical_observations": clinical_obs,
            "drivers_up": [],
            "drivers_down": [],
            "minor_factors": [],
            "all_shap_features": [],
            "suggested_department": recommended_dept,
            "disclaimer_en": "AI-assisted screening. Not a medical diagnosis.",
            "disclaimer_ml": "AI സഹായത്തോടെയുള്ള പ്രാഥമിക പരിശോധന മാത്രം. ഇതൊരു വൈദ്യശാസ്ത്ര രോഗനിർണ്ണയമല്ല.",
            "audit_log": {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_version": MODEL_VERSION,
                "gate_outcome": "UNAVAILABLE_OOD_OR_MISSING_DATA",
                "missing_fields": missing_fields,
                "reasons": ood_reasons_en
            }
        }

    # =========================================================================
    # GATE 3: VALIDATED CALIBRATED ML PREDICTION + SHAP EXPLANATION
    # =========================================================================
    scaler = bundle["scaler"]
    imputer = bundle.get("imputer")
    explainer = bundle["explainer"]
    pos_idx = int(bundle.get("pos_class_idx", 1))

    raw_values = [
        np.nan if req.inputs.get(f) is None else float(req.inputs[f])
        for f in features
    ]

    sex_omitted = ("sex" in features and req.inputs.get("sex") is None)
    if sex_omitted:
        sex_idx = features.index("sex")
        v_m = list(raw_values); v_m[sex_idx] = 1.0
        v_f = list(raw_values); v_f[sex_idx] = 0.0
        p_m, p_f = score_vector(bundle, v_m), score_vector(bundle, v_f)
        prob = max(p_m, p_f)
        lo_p, hi_p = int(round(min(p_m, p_f) * 100)), int(round(max(p_m, p_f) * 100))
        prob_en = f"~{lo_p}% – {hi_p}% (Male/Female range)"
        prob_ml = f"~{lo_p}% – {hi_p}% (പുരുഷൻ/സ്ത്രീ പരിധി)"
    else:
        prob = score_vector(bundle, raw_values)
        pct = int(round(prob * 100))
        prob_en = f"~{pct}% (Calibrated screening estimate)"
        prob_ml = f"~{pct}% (സ്ക്രീനിംഗ് ഏകദേശ കണക്ക്)"

    score = round(prob, 2)

    if prob >= 0.65:
        risk_band = "High"
        headline_en = "High Screening Risk"
        headline_ml = "ഉയർന്ന രോഗസാധ്യത"
    elif prob >= 0.35:
        risk_band = "Moderate"
        headline_en = "Moderate Screening Risk"
        headline_ml = "മിതമായ രോഗസാധ്യത"
    else:
        risk_band = "Low"
        headline_en = "Low Screening Risk"
        headline_ml = "കുറഞ്ഞ രോഗസാധ്യത"

    miss_en = [FEATURE_LABELS.get(m, (m, m))[0] for m in missing_fields]
    miss_ml = [FEATURE_LABELS.get(m, (m, m))[1] for m in missing_fields]

    X_for_shap = scaler.transform(np.array([raw_values], dtype=float))
    if imputer is not None:
        X_for_shap = imputer.transform(X_for_shap)
    if np.isnan(X_for_shap).any() and "healthy_bg_median" in bundle:
        nan_mask = np.isnan(X_for_shap)
        X_for_shap[nan_mask] = np.take(bundle["healthy_bg_median"], np.where(nan_mask)[1])

    shap_vals = extract_shap_values(explainer, X_for_shap, pos_idx)
    drivers_up, drivers_down, minor_factors, all_shap = [], [], [], []

    for idx, feat in enumerate(features):
        en_lbl, ml_lbl = FEATURE_LABELS.get(feat, (feat, feat))
        val_raw = req.inputs.get(feat)
        val_en = format_human_value(feat, val_raw, "en")
        val_ml = format_human_value(feat, val_raw, "ml")
        imp = round(float(shap_vals[idx]), 3)

        # Short, non-repetitive bullet text (baseline context is shown once in the section header)
        entry = {
            "feature": en_lbl,
            "feature_ml": ml_lbl,
            "display_value_en": val_en,
            "display_value_ml": val_ml,
            "impact_log_odds": imp,
            "plain_en": f"{en_lbl}: {val_en} (increases score)" if imp > 0 else f"{en_lbl}: {val_en} (lowers score)",
            "plain_ml": f"{ml_lbl}: {val_ml} (സ്കോർ ഉയർത്തുന്നു)" if imp > 0 else f"{ml_lbl}: {val_ml} (സ്കോർ കുറയ്ക്കുന്നു)"
        }
        all_shap.append(entry)
        if val_raw is None:
            continue
        if imp >= 0.20:
            drivers_up.append(entry)
        elif imp <= -0.20:
            drivers_down.append(entry)
        elif abs(imp) >= 0.03:
            minor_factors.append(entry)

    drivers_up.sort(key=lambda x: x["impact_log_odds"], reverse=True)
    drivers_down.sort(key=lambda x: x["impact_log_odds"])
    all_shap.sort(key=lambda x: abs(x["impact_log_odds"]), reverse=True)

    return {
        "disease": disease,
        "disease_title_en": title_en,
        "disease_title_ml": title_ml,
        "prediction_status": "Validated",
        "show_score": True,
        "urgent_triage_alert": False,
        "status_badge_en": "Validated",
        "status_badge_ml": "സാധൂകരിച്ചത്",
        "headline_en": headline_en,
        "headline_ml": headline_ml,
        "critical_alert_en": "",
        "critical_alert_ml": "",
        "caution_range_en": "",
        "caution_range_ml": "",
        "info_missing_en": f"Optional data omitted ({', '.join(miss_en)}) — minor uncertainty applies." if miss_en else "",
        "info_missing_ml": f"ഓപ്ഷണൽ വിവരം നൽകിയിട്ടില്ല ({', '.join(miss_ml)}) — നേരിയ വ്യത്യാസം വരാം." if miss_ml else "",
        "patient_age_en": f"{age_val} years",
        "patient_age_ml": f"{age_val} വയസ്സ്",
        "training_age_range_en": age_range_str,
        "training_age_range_ml": age_range_ml,
        "risk_probability_en": prob_en,
        "risk_probability_ml": prob_ml,
        "risk_band": risk_band,
        "score": score,
        "model_used": bundle["model_name"],
        "egfr": egfr_data,
        "clinical_observations": clinical_obs,
        "drivers_up": drivers_up,
        "drivers_down": drivers_down,
        "minor_factors": minor_factors,
        "all_shap_features": all_shap,
        "suggested_department": recommended_dept,
        "disclaimer_en": "AI-assisted screening. Not a medical diagnosis.",
        "disclaimer_ml": "AI സഹായത്തോടെയുള്ള പ്രാഥമിക പരിശോധന മാത്രം. ഇതൊരു വൈദ്യശാസ്ത്ര രോഗനിർണ്ണയമല്ല.",
        "audit_log": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model_version": MODEL_VERSION,
            "gate_outcome": "VALIDATED_PREDICTION",
            "missing_fields": missing_fields
        }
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
        advice_ml = "അടിയന്തര ശ്രദ്ധ ആവശ്യമാണ്. ഉടൻ തന്നെ എമർജൻസി വിഭാഗത്തിൽ എത്തുക."
        advice_en = "Emergency Alert! Visit the Emergency Department immediately."
    elif unclear_fallback:
        advice_ml = "ലക്ഷണങ്ങൾ വ്യക്തമല്ലാത്തതിനാൽ പ്രാഥമിക പരിശോധനയ്ക്കായി General Medicine നിർദ്ദേശിക്കുന്നു."
        advice_en = "Unclear symptoms — recommending General Medicine for initial evaluation."
    elif pred_urgency == "Urgent":
        advice_ml = f"ഇന്ന് തന്നെ {pred_dept} വിഭാഗത്തിലെ ഡോക്ടറെ കാണുന്നത് ഉചിതമായിരിക്കും."
        advice_en = f"Urgent consultation advised today with {pred_dept}."
    else:
        advice_ml = f"{pred_dept} വിഭാഗത്തിൽ അപ്പോയിന്റ്മെന്റ് ബുക്ക് ചെയ്യാവുന്നതാണ്."
        advice_en = f"Routine appointment recommended under {pred_dept}."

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
