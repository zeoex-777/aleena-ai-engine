import math
import os
import re
import secrets
from datetime import datetime, timezone, timedelta
import joblib
import numpy as np
from fastapi import FastAPI, Header, HTTPException, Depends
from pydantic import BaseModel
from typing import Dict, List, Optional

API_SECRET_KEY = os.environ.get("ALEENA_API_KEY")
if not API_SECRET_KEY:
    raise RuntimeError("ALEENA_API_KEY environment variable must be set before starting server.")

MODEL_VERSION = "Cura7 Hybrid Engine v8.4.0"
IST = timezone(timedelta(hours=5, minutes=30))

app = FastAPI(
    title="Cura7 — AI Disease Prediction & Clinical Risk Assessment",
    description="Safety-Gated Hybrid Clinical AI (3-Tier Clinical Gate -> OOD Gate -> Calibrated Monotonic ML + SHAP)",
    version=MODEL_VERSION
)


def verify_api_key(x_api_key: Optional[str] = Header(default=None)):
    if not x_api_key or not secrets.compare_digest(x_api_key, API_SECRET_KEY):
        raise HTTPException(status_code=401, detail="Unauthorized")


BUNDLES = {
    "heart": joblib.load("models/heart_bundle.pkl"),
    "diabetes": joblib.load("models/diabetes_bundle.pkl"),
    "kidney": joblib.load("models/kidney_bundle.pkl"),
}
TRIAGE_BUNDLE = joblib.load("models/triage_bundle.pkl")

DISEASE_TITLES = {
    "heart": ("Cardiovascular Assessment", "ഹൃദയാരോഗ്യ പരിശോധന"),
    "diabetes": ("Diabetes Risk Assessment", "പ്രമേഹ ആരോഗ്യ പരിശോധന"),
    "kidney": ("Kidney Function Assessment", "വൃക്കരോഗ ആരോഗ്യ പരിശോധന"),
}

DATASET_SOURCES = {
    "heart": "UCI Cleveland Heart Disease Clinical Cohort (Calibrated)",
    "diabetes": "NIDDK Pima Indians Diabetes Clinical Cohort (Calibrated)",
    "kidney": "UCI Chronic Kidney Disease (CKD) Clinical Cohort (Calibrated)",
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
    "cp": ("Chest pain pattern", "നെഞ്ചുവേദനയുടെ സ്വഭാവം"),
    "trestbps": ("Systolic BP", "മുകളിലത്തെ രക്തസമ്മർദ്ദം (Systolic BP)"),
    "diastolic_bp": ("Diastolic BP", "താഴത്തെ രക്തസമ്മർദ്ദം (Diastolic BP)"),
    "chol": ("Total Cholesterol", "മൊത്തം കൊളസ്ട്രോൾ (Total Cholesterol)"),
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

CLAUSE_SPLIT = re.compile(r"[,.;]|\b(?:but|and|however|pakshe)\b", flags=re.IGNORECASE)
NEG_WORDS = {"no", "not", "without", "never", "don't", "dont"}
NEG_AFTER = {"illa", "ഇല്ല", "അല്ല"}

# Mental-health crisis checked first, followed by medical emergencies (collects all matches)
MENTAL_HEALTH_PATTERNS = [
    (r"\bsuicide\b", "Emergency", "Mental Health Crisis — Tele-MANAS 14416"),
    (r"\bself[\s-]?harm\b", "Emergency", "Mental Health Crisis — Tele-MANAS 14416"),
    (r"marikkaan\s+thonnunnu", "Emergency", "Mental Health Crisis — Tele-MANAS 14416"),
    (r"മരിക്കാൻ\s+തോന്നുന്നു", "Emergency", "Mental Health Crisis — Tele-MANAS 14416"),
]

MEDICAL_RED_FLAG_PATTERNS = [
    (r"\bchest\s+pain\b", "Cardiology", "Acute Coronary Syndrome / Angina"),
    (r"നെഞ്ചുവേദന", "Cardiology", "Acute Coronary Syndrome / Angina"),
    (r"നെഞ്ചിൽ\s+വേദന", "Cardiology", "Acute Coronary Syndrome / Angina"),
    (r"nenju\s+vedana", "Cardiology", "Acute Coronary Syndrome / Angina"),
    (r"\bbreathing\s+difficulty\b", "Emergency", "Acute Respiratory Distress"),
    (r"\bshortness\s+of\s+breath\b", "Emergency", "Acute Respiratory Distress"),
    (r"ശ്വാസംമുട്ടൽ", "Emergency", "Acute Respiratory Distress"),
    (r"ശ്വാസം\s+മുട്ടൽ", "Emergency", "Acute Respiratory Distress"),
    (r"\bface\s+droop\b", "Emergency", "Acute Stroke Warning (FAST)"),
    (r"\bslurred\s+speech\b", "Emergency", "Acute Stroke Warning (FAST)"),
    (r"\bone\s+side\s+weak(?:ness)?\b", "Emergency", "Acute Stroke Warning (FAST)"),
    (r"മുഖം\s+കോടൽ", "Emergency", "Acute Stroke Warning (FAST)"),
    (r"സംസാരം\s+കുഴയൽ", "Emergency", "Acute Stroke Warning (FAST)"),
    (r"ഒരു\s+വശം\s+തളർ", "Emergency", "Acute Stroke Warning (FAST)"),
    (r"\bseizures?\b", "Emergency", "Acute Seizure / Neurological Emergency"),
    (r"\bfits\b", "Emergency", "Acute Seizure / Neurological Emergency"),
    (r"അപസ്മാരം", "Emergency", "Acute Seizure / Neurological Emergency"),
    (r"\bthroat\s+swelling\b", "Emergency", "Severe Allergic Reaction / Anaphylaxis"),
    (r"\blip\s+swelling\b", "Emergency", "Severe Allergic Reaction / Anaphylaxis"),
    (r"ചുണ്ട്\s+വീർ", "Emergency", "Severe Allergic Reaction / Anaphylaxis"),
    (r"തൊണ്ട\s+വീർ", "Emergency", "Severe Allergic Reaction / Anaphylaxis"),
    (r"\bvomiting\s+blood\b", "Emergency", "Acute GI Bleeding"),
    (r"രക്തം\s+ഛർദ്ദി", "Emergency", "Acute GI Bleeding"),
    (r"\bunconscious(?:ness)?\b", "Emergency", "Syncope / Unconsciousness"),
    (r"ബോധരഹിത", "Emergency", "Syncope / Unconsciousness"),
    (r"\bheavy\s+bleeding\b", "Emergency", "Acute Hemorrhage"),
    (r"അമിത\s+രക്തസ്രാവം", "Emergency", "Acute Hemorrhage"),
]


def is_pattern_mentioned(text_lower: str, pattern: str) -> bool:
    rx = re.compile(pattern, flags=re.IGNORECASE)
    for clause in CLAUSE_SPLIT.split(text_lower):
        m = rx.search(clause)
        if not m:
            continue
        before = re.findall(r"[a-zA-Z'\u0D00-\u0D7F]+", clause[:m.start()])[-3:]
        after = re.findall(r"[a-zA-Z'\u0D00-\u0D7F]+", clause[m.end():])[:2]
        if not (any(w in NEG_WORDS for w in before) or any(w in NEG_AFTER for w in after)):
            return True
    return False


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
        en_map = {
            0: "No chest pain (patient-reported)",
            1: "Non-anginal chest pain (patient-reported)",
            2: "Atypical angina (patient-reported)",
            3: "Typical exertional chest pain (patient-reported)"
        }
        ml_map = {
            0: "നെഞ്ചുവേദന ഇല്ല (രോഗി നൽകിയ വിവരം)",
            1: "ഹൃദയസംബന്ധമല്ലാത്ത വേദന (രോഗി നൽകിയ വിവരം)",
            2: "അസാധാരണ നെഞ്ചുവേദന (രോഗി നൽകിയ വിവരം)",
            3: "നടക്കുമ്പോൾ നെഞ്ച് മുറുകുന്ന വേദന (രോഗി നൽകിയ വിവരം)"
        }
        return en_map.get(iv, str(iv)) if lang == "en" else ml_map.get(iv, str(iv))
    if feat in ("exang", "fbs"):
        return ("Yes" if iv == 1 else "No") if lang == "en" else ("ഉണ്ട്" if iv == 1 else "ഇല്ല")
    if feat == "al":
        return ("Negative" if iv == 0 else f"Positive (+{iv})") if lang == "en" else ("ഇല്ല" if iv == 0 else f"ഉണ്ട് (+{iv})")
    if feat == "age":
        return f"{iv} years" if lang == "en" else f"{iv} വയസ്സ്"
    if feat in ("trestbps", "diastolic_bp", "bp"):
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
    obs = []
    if disease == "heart":
        if inputs.get("acute_symptoms") == 1.0:
            obs.append({
                "parameter": "Acute Resting Symptoms",
                "parameter_ml": "വിശ്രമിക്കുമ്പോഴുള്ള അടിയന്തര ലക്ഷണങ്ങൾ",
                "value": "Present (patient-reported)",
                "value_ml": "ഉണ്ട് (രോഗി നൽകിയ വിവരം)",
                "status_en": "Emergency evaluation required immediately",
                "status_ml": "ഉടൻ അടിയന്തര വൈദ്യസഹായം തേടണം"
            })
        if inputs.get("exang") == 1.0:
            obs.append({
                "parameter": "Exercise-Induced Chest Pain",
                "parameter_ml": "വ്യായാമ സമയത്തെ നെഞ്ചുവേദന",
                "value": "Yes (patient-reported)",
                "value_ml": "ഉണ്ട് (രോഗി നൽകിയ വിവരം)",
                "status_en": "Urgent doctor evaluation advised",
                "status_ml": "വേഗത്തിൽ വൈദ്യപരിശോധന ആവശ്യമാണ്"
            })
        cp = inputs.get("cp")
        if cp is not None and cp > 0:
            obs.append({
                "parameter": "Reported Chest Pain Pattern",
                "parameter_ml": "രോഗി നൽകിയ നെഞ്ചുവേദന വിവരം",
                "value": format_human_value("cp", cp, "en"),
                "value_ml": format_human_value("cp", cp, "ml"),
                "status_en": "Self-reported symptom (not a diagnosis)",
                "status_ml": "രോഗി നൽകിയ വിവരം (രോഗനിർണയമല്ല)"
            })

        sbp = inputs.get("trestbps")
        dbp = inputs.get("diastolic_bp")
        if sbp is not None:
            if dbp is not None:
                bp_val_str = f"{int(sbp)}/{int(dbp)} mmHg"
                if sbp >= 180 or dbp >= 120:
                    s_en, s_ml = "Hypertensive Crisis Range (≥180/120 — Same-day urgent review)", "വളരെ ഉയർന്ന BP (≥180/120 — ഇന്ന് തന്നെ ഡോക്ടറെ കാണുക)"
                elif sbp >= 130 or dbp >= 80:
                    s_en, s_ml = "High BP (ACC/AHA ≥130/80)", "ഉയർന്ന രക്തസമ്മർദ്ദം (≥130/80)"
                elif 120 <= sbp <= 129 and dbp < 80:
                    s_en, s_ml = "Elevated BP (120–129/<80)", "അല്പം ഉയർന്നത് (120–129/<80)"
                else:
                    s_en, s_ml = "Normal BP (<120/<80)", "സാധാരണ നില (<120/<80)"
            else:
                bp_val_str = f"{int(sbp)} mmHg (Diastolic not entered)"
                if sbp >= 180:
                    s_en, s_ml = "Severely High Systolic (≥180 — Same-day urgent review)", "വളരെ ഉയർന്ന Systolic BP (≥180)"
                elif sbp >= 130:
                    s_en, s_ml = "High Systolic BP (≥130 mmHg)", "ഉയർന്ന Systolic BP (≥130)"
                elif sbp >= 120:
                    s_en, s_ml = "Elevated Systolic (120–129; check Diastolic)", "അല്പം ഉയർന്നത് (Diastolic കൂടി നോക്കുക)"
                else:
                    s_en, s_ml = "Normal Systolic (<120 mmHg)", "സാധാരണ നില (<120 mmHg)"
            obs.append({
                "parameter": "Resting Blood Pressure",
                "parameter_ml": "രക്തസമ്മർദ്ദം (BP)",
                "value": bp_val_str,
                "value_ml": bp_val_str,
                "status_en": s_en,
                "status_ml": s_ml
            })

        chol = inputs.get("chol")
        obs.append({
            "parameter": "Total Cholesterol",
            "parameter_ml": "മൊത്തം കൊളസ്ട്രോൾ (Total Cholesterol)",
            "value": f"{int(chol)} mg/dL" if chol is not None else "Unavailable",
            "value_ml": f"{int(chol)} mg/dL" if chol is not None else "ലഭ്യമല്ല",
            "status_en": ("High (≥240)" if chol >= 240 else ("Borderline (200–239)" if chol >= 200 else "Desirable (<200)")) if chol is not None else "Optional data not provided",
            "status_ml": ("ഉയർന്ന നില (≥240)" if chol >= 240 else ("ബോർഡർലൈൻ (200–239)" if chol >= 200 else "സാധാരണ നില (<200)")) if chol is not None else "ഓപ്ഷണൽ വിവരം നൽകിയിട്ടില്ല"
        })

        hr = inputs.get("thalach")
        obs.append({
            "parameter": "Max Exercise Heart Rate",
            "parameter_ml": "വ്യായാമ ടെസ്റ്റിലെ പരമാവധി ഹൃദയമിടിപ്പ്",
            "value": f"{int(hr)} bpm" if hr is not None else "Unavailable",
            "value_ml": f"{int(hr)} bpm" if hr is not None else "ലഭ്യമല്ല",
            "status_en": "Recorded from exercise test" if hr is not None else "Optional data not provided",
            "status_ml": "ടെസ്റ്റ് വിവരം രേഖപ്പെടുത്തി" if hr is not None else "ഓപ്ഷണൽ വിവരം നൽകിയിട്ടില്ല"
        })

    elif disease == "diabetes":
        glu = inputs.get("glucose")
        if glu is not None:
            s_en = "High (≥200 mg/dL)" if glu >= 200 else ("Borderline (140–199 mg/dL)" if glu >= 140 else "Normal (<140 mg/dL)")
            s_ml = "ഉയർന്ന നിരക്ക് (≥200 mg/dL)" if glu >= 200 else ("ബോർഡർലൈൻ (140–199 mg/dL)" if glu >= 140 else "സാധാരണ നില (<140 mg/dL)")
            obs.append({"parameter": "2-Hour OGTT Glucose", "parameter_ml": "2-മണിക്കൂർ OGTT ഗ്ലൂക്കോസ്", "value": f"{int(glu)} mg/dL", "value_ml": f"{int(glu)} mg/dL", "status_en": s_en, "status_ml": s_ml})
        bmi = inputs.get("bmi")
        if bmi is not None:
            obs.append({"parameter": "Body Mass Index (BMI)", "parameter_ml": "ശരീരഭാര സൂചിക (BMI)", "value": f"{bmi} kg/m²", "value_ml": f"{bmi} kg/m²", "status_en": "Overweight/Obese (≥25)" if bmi >= 25 else "Healthy range (18.5–24.9)", "status_ml": "അമിതഭാര പരിധി (≥25)" if bmi >= 25 else "സാധാരണ ശരീരഭാരം (18.5–24.9)"})

    elif disease == "kidney":
        sc = inputs.get("sc")
        if sc is not None:
            obs.append({"parameter": "Serum Creatinine", "parameter_ml": "സെറം ക്രിയാറ്റിനിൻ", "value": f"{sc} mg/dL", "value_ml": f"{sc} mg/dL", "status_en": "Elevated (>1.5 mg/dL)" if sc > 1.5 else ("Borderline (1.2–1.5)" if sc > 1.2 else "Normal (0.6–1.2 mg/dL)"), "status_ml": "ഉയർന്ന നില (>1.5 mg/dL)" if sc > 1.5 else ("ബോർഡർലൈൻ (1.2–1.5)" if sc > 1.2 else "സാധാരണ നില (0.6–1.2 mg/dL)")})
        bu = inputs.get("bu")
        if bu is not None:
            obs.append({"parameter": "Blood Urea", "parameter_ml": "ബ്ലഡ് യൂറിയ", "value": f"{int(bu)} mg/dL", "value_ml": f"{int(bu)} mg/dL", "status_en": "Elevated (>45 mg/dL)" if bu > 45 else ("Borderline (40–45)" if bu > 40 else "Normal (15–40 mg/dL)"), "status_ml": "ഉയർന്ന നിരക്ക് (>45 mg/dL)" if bu > 45 else ("ബോർഡർലൈൻ (40–45)" if bu > 40 else "സാധാരണ നില (15–40 mg/dL)")})
        hemo = inputs.get("hemo")
        if hemo is not None:
            obs.append({"parameter": "Hemoglobin", "parameter_ml": "ഹീമോഗ്ലോബിൻ", "value": f"{hemo} g/dL", "value_ml": f"{hemo} g/dL", "status_en": "Low (<11.5 g/dL)" if hemo < 11.5 else ("Borderline (11.5–13.5)" if hemo <= 13.5 else "Normal (>13.5 g/dL)"), "status_ml": "കുറഞ്ഞ അളവ് (<11.5 g/dL)" if hemo < 11.5 else ("പ്രായവും ലിംഗവും അനുസരിച്ച് മാറാം" if hemo <= 13.5 else "സാധാരണ നില (>13.5 g/dL)")})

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


def build_technical_metadata(disease: str, bundle: dict, age_range_str: str, eligibility: str,
                             missing_fields: List[str], suppression_reason: str, rule_triggered: str) -> Dict[str, object]:
    top_eval = bundle["metrics"][0] if bundle.get("metrics") else {}
    now_ist = datetime.now(IST).strftime("%d %b %Y, %I:%M %p IST")
    return {
        "model_name_version": MODEL_VERSION,
        "algorithm": bundle.get("model_name", "Calibrated Monotonic XGBoost"),
        "dataset_source": DATASET_SOURCES.get(disease, "Clinical Screening Cohort"),
        "training_age_range": age_range_str,
        "eligibility_status": eligibility,
        "missing_features": missing_fields if missing_fields else ["None"],
        "suppression_reason": suppression_reason,
        "clinical_rule_triggered": rule_triggered,
        "validation_metrics": {
            "Accuracy": f"{top_eval.get('Accuracy', 0)}%",
            "Precision": f"{top_eval.get('Precision', 0)}%",
            "Recall": f"{top_eval.get('Recall (Sensitivity)', 0)}%",
            "F1_Score": f"{top_eval.get('F1-Score', 0)}%",
            "AUROC": f"{top_eval.get('ROC-AUC', 0)}%"
        },
        "calibration_status": f"Sigmoid 5-Fold Calibrated on Study Cohort (Brier Score: {top_eval.get('Brier Score (Held-Out Test)', 'N/A')})",
        "assessment_datetime": now_ist
    }


@app.get("/")
def health_check():
    return {"status": "online", "engine": "Cura7 Hybrid Clinical AI", "version": MODEL_VERSION}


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
    age_ood = (age_val < min_age or age_val > max_age)

    missing_fields = [f for f in features if req.inputs.get(f) is None]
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

    # GATE 1: 3-TIER CLINICAL SEVERITY & RED-FLAG CHECK
    severity_tier = "routine"
    rule_triggered = "None"
    headline_en, headline_ml = "", ""
    sub_en, sub_ml = "", ""

    if disease == "heart":
        acute_rest = req.inputs.get("acute_symptoms") or 0
        exang = req.inputs.get("exang") or 0
        sbp = req.inputs.get("trestbps") or 0
        dbp = req.inputs.get("diastolic_bp") or 0

        if acute_rest == 1:
            severity_tier = "emergency"
            rule_triggered = "Acute Resting Cardiac Symptoms Gate"
            headline_en = "Emergency — Immediate Action"
            headline_ml = "അടിയന്തരാവസ്ഥ — ഉടൻ നടപടി വേണം"
            sub_en = "Resting chest pain, sweating, or breathlessness reported. Call 108 or 112 immediately."
            sub_ml = "വിശ്രമിക്കുമ്പോഴുള്ള നെഞ്ചുവേദനയോ വിയർപ്പോ ശ്വാസതടസ്സമോ റിപ്പോർട്ട് ചെയ്തിട്ടുണ്ട്. ഉടൻ 108 / 112 വിളിക്കുക."
        elif exang == 1:
            severity_tier = "urgent"
            rule_triggered = "Exercise-Induced Chest Pain Gate"
            headline_en = "Urgent Medical Review"
            headline_ml = "വേഗത്തിൽ വൈദ്യപരിശോധന ആവശ്യമാണ്"
            sub_en = "Exercise-induced chest pain reported. Prompt clinical evaluation recommended."
            sub_ml = "വ്യായാമ സമയത്തെ നെഞ്ചുവേദന റിപ്പോർട്ട് ചെയ്തിട്ടുണ്ട്. വേഗത്തിൽ ഡോക്ടറെ കാണുക."
        elif sbp >= 180 or dbp >= 120:
            severity_tier = "urgent"
            rule_triggered = "Asymptomatic Severely Elevated BP Gate (>=180/120)"
            headline_en = "Urgent Medical Review"
            headline_ml = "ഇന്ന് തന്നെ വൈദ്യപരിശോധന ആവശ്യമാണ്"
            sub_en = "Severely elevated blood pressure (>=180/120 mmHg) without acute symptoms. Same-day doctor evaluation recommended."
            sub_ml = "രക്തസമ്മർദ്ദം വളരെ ഉയർന്ന നിലയിലാണ് (>=180/120 mmHg). ഇന്ന് തന്നെ ഡോക്ടറെ കാണുക."

    elif disease == "diabetes":
        glu = req.inputs.get("glucose") or 0
        if glu >= 300:
            severity_tier = "urgent"
            rule_triggered = "Severe Hyperglycemia Gate (>=300 mg/dL)"
            headline_en = "Urgent Medical Review"
            headline_ml = "വേഗത്തിൽ വൈദ്യപരിശോധന ആവശ്യമാണ്"
            sub_en = "Severely elevated glucose reported. Prompt doctor consultation recommended."
            sub_ml = "രക്തത്തിലെ ഗ്ലൂക്കോസ് വളരെ ഉയർന്ന നിലയിലാണ്. ഉടൻ ഡോക്ടറെ കാണുക."

    elif disease == "kidney":
        sc = req.inputs.get("sc") or 0
        hemo = req.inputs.get("hemo") or 12
        if sc >= 4.0 or hemo <= 7.5:
            severity_tier = "urgent"
            rule_triggered = "Critical Renal / Severe Anemia Lab Gate"
            headline_en = "Urgent Medical Review"
            headline_ml = "വേഗത്തിൽ വൈദ്യപരിശോധന ആവശ്യമാണ്"
            sub_en = "Critical laboratory values reported. Prompt specialist evaluation recommended."
            sub_ml = "ഗുരുതരമായ ലാബ് വ്യതിയാനം കാണുന്നു. ഉടൻ ഡോക്ടറുടെ പരിശോധന തേടുക."

    if severity_tier in ("emergency", "urgent"):
        if age_ood:
            reason_en = f"Clinical safety restriction & unsupported age range ({age_range_str})."
            reason_ml = f"ക്ലിനിക്കൽ സുരക്ഷാ നിയന്ത്രണവും മോഡൽ പരിശീലന പരിധിക്ക് ({age_range_ml}) പുറത്തുള്ള പ്രായവും."
        else:
            reason_en = "Clinical safety restriction — active warning signs require doctor evaluation first."
            reason_ml = "ക്ലിനിക്കൽ സുരക്ഷാ നിയന്ത്രണം — ലക്ഷണങ്ങൾ ഉള്ളതിനാൽ ഡോക്ടറുടെ പരിശോധനയാണ് പ്രധാനം."

        tech = build_technical_metadata(
            disease, bundle, age_range_str,
            eligibility="Not Eligible (Suppressed by Safety Gate)" + (" + Age OOD" if age_ood else ""),
            missing_fields=missing_fields,
            suppression_reason=reason_en,
            rule_triggered=rule_triggered
        )
        return {
            "disease": disease,
            "disease_title_en": title_en,
            "disease_title_ml": title_ml,
            "severity_tier": severity_tier,
            "prediction_status": "Not Available",
            "show_score": False,
            "show_percent": False,
            "reduced_reliability": False,
            "status_badge_en": "Not Available",
            "status_badge_ml": "ലഭ്യമല്ല (Not Available)",
            "headline_en": headline_en,
            "headline_ml": headline_ml,
            "subheadline_en": sub_en,
            "subheadline_ml": sub_ml,
            "suppression_reason_en": reason_en,
            "suppression_reason_ml": reason_ml,
            "patient_age_en": f"{age_val} years",
            "patient_age_ml": f"{age_val} വയസ്സ്",
            "training_age_range_en": age_range_str,
            "training_age_range_ml": age_range_ml,
            "risk_probability_en": "Not calculated",
            "risk_probability_ml": "കണക്കാക്കിയിട്ടില്ല",
            "risk_band": "RedFlag",
            "score": None,
            "risk_percent": None,
            "egfr": egfr_data,
            "clinical_observations": clinical_obs,
            "drivers_up": [],
            "drivers_down": [],
            "all_shap_features": [],
            "technical_details": tech,
            "suggested_department": recommended_dept,
            "disclaimer_en": "AI-assisted screening • Not a medical diagnosis",
            "disclaimer_ml": "AI സഹായത്തോടെയുള്ള പ്രാഥമിക പരിശോധന • ഇതൊരു വൈദ്യശാസ്ത്ര രോഗനിർണയമല്ല"
        }

    # GATE 2: OOD VALIDATION (1st-99th PERCENTILE + 10% MARGIN)
    ood_reasons_en = []
    ood_reasons_ml = []

    if age_ood:
        ood_reasons_en.append(f"Unsupported age range ({age_range_str}).")
        ood_reasons_ml.append(f"മോഡൽ പരിശീലിച്ച പ്രായപരിധിക്ക് ({age_range_ml}) പുറത്താണ്.")

    if disease == "diabetes" and req.inputs.get("sex") == 1.0:
        ood_reasons_en.append("Diabetes model is validated only for females aged 21–75.")
        ood_reasons_ml.append("ഈ പ്രമേഹ മോഡൽ 21–75 വയസ്സുള്ള സ്ത്രീകളിൽ മാത്രമാണ് സാധൂകരിച്ചിട്ടുള്ളത്.")

    for f in features:
        if f == "age":
            continue
        val = req.inputs.get(f)
        if val is not None and f in ranges:
            lo, hi = ranges[f]
            span = max(hi - lo, 1e-6)
            lo_m = max(0.0, lo - 0.10 * span)
            hi_m = hi + 0.10 * span
            if float(val) < lo_m or float(val) > hi_m:
                en_l, ml_l = FEATURE_LABELS.get(f, (f, f))
                ood_reasons_en.append(f"{en_l} outside validated bounds ({round(lo_m, 1)}–{round(hi_m, 1)}).")
                ood_reasons_ml.append(f"{ml_l} സാധൂകരിച്ച പരിധിക്ക് ({round(lo_m, 1)}–{round(hi_m, 1)}) പുറത്താണ്.")

    if ood_reasons_en:
        reason_en = " ".join(ood_reasons_en)
        reason_ml = " ".join(ood_reasons_ml)
        tech = build_technical_metadata(
            disease, bundle, age_range_str,
            eligibility="Not Eligible (Out-of-Distribution)",
            missing_fields=missing_fields,
            suppression_reason=reason_en,
            rule_triggered="OOD Boundary Gate"
        )
        return {
            "disease": disease,
            "disease_title_en": title_en,
            "disease_title_ml": title_ml,
            "severity_tier": "routine",
            "prediction_status": "Not Available",
            "show_score": False,
            "show_percent": False,
            "reduced_reliability": False,
            "status_badge_en": "Not Available",
            "status_badge_ml": "ലഭ്യമല്ല (Not Available)",
            "headline_en": "AI Prediction Not Available",
            "headline_ml": "AI പ്രവചനം ലഭ്യമല്ല",
            "subheadline_en": "Input values fall outside validated study bounds.",
            "subheadline_ml": "നൽകിയ വിവരങ്ങൾ മോഡൽ സാധൂകരിച്ച പരിധിക്ക് പുറത്താണ്.",
            "suppression_reason_en": reason_en,
            "suppression_reason_ml": reason_ml,
            "patient_age_en": f"{age_val} years",
            "patient_age_ml": f"{age_val} വയസ്സ്",
            "training_age_range_en": age_range_str,
            "training_age_range_ml": age_range_ml,
            "risk_probability_en": "Not calculated",
            "risk_probability_ml": "കണക്കാക്കിയിട്ടില്ല",
            "risk_band": "Unavailable",
            "score": None,
            "risk_percent": None,
            "egfr": egfr_data,
            "clinical_observations": clinical_obs,
            "drivers_up": [],
            "drivers_down": [],
            "all_shap_features": [],
            "technical_details": tech,
            "suggested_department": recommended_dept,
            "disclaimer_en": "AI-assisted screening • Not a medical diagnosis",
            "disclaimer_ml": "AI സഹായത്തോടെയുള്ള പ്രാഥമിക പരിശോധന • ഇതൊരു വൈദ്യശാസ്ത്ര രോഗനിർണയമല്ല"
        }

    # GATE 3: ROUTINE SCREENING — VALIDATED CALIBRATED ML PREDICTION + SHAP
    scaler = bundle["scaler"]
    imputer = bundle.get("imputer")
    explainer = bundle["explainer"]
    pos_idx = int(bundle.get("pos_class_idx", 1))

    raw_values = [
        np.nan if req.inputs.get(f) is None else float(req.inputs[f])
        for f in features
    ]

    reduced_reliability = len(missing_fields) > 0
    sex_omitted = ("sex" in features and req.inputs.get("sex") is None)

    if sex_omitted:
        sex_idx = features.index("sex")
        v_m = list(raw_values); v_m[sex_idx] = 1.0
        v_f = list(raw_values); v_f[sex_idx] = 0.0
        p_m, p_f = score_vector(bundle, v_m), score_vector(bundle, v_f)
        prob = max(p_m, p_f)
        lo_p, hi_p = int(round(min(p_m, p_f) * 100)), int(round(max(p_m, p_f) * 100))
        prob_en = f"{lo_p}% – {hi_p}%"
        prob_ml = f"{lo_p}% – {hi_p}%"
    else:
        prob = score_vector(bundle, raw_values)
        pct = int(round(prob * 100))
        prob_en = f"{pct}%"
        prob_ml = f"{pct}%"

    score = round(prob, 2)
    risk_percent = int(round(prob * 100))

    if prob >= 0.65:
        risk_band = "High"
        headline_en = "High Cohort Risk Band"
        headline_ml = "ഉയർന്ന സാധ്യതാ വിഭാഗം (High)"
    elif prob >= 0.35:
        risk_band = "Moderate"
        headline_en = "Moderate Cohort Risk Band"
        headline_ml = "മിതമായ സാധ്യതാ വിഭാഗം (Moderate)"
    else:
        risk_band = "Low"
        headline_en = "Low Cohort Risk Band"
        headline_ml = "കുറഞ്ഞ സാധ്യതാ വിഭാഗം (Low)"

    show_percent = not reduced_reliability
    if reduced_reliability:
        miss_en = [FEATURE_LABELS.get(m, (m, m))[0] for m in missing_fields]
        miss_ml = [FEATURE_LABELS.get(m, (m, m))[1] for m in missing_fields]
        sub_en = f"Reduced reliability ({', '.join(miss_en)} omitted) — risk band shown without exact percentage."
        sub_ml = f"ഓപ്ഷണൽ വിവരങ്ങൾ നൽകാത്തതിനാൽ ({', '.join(miss_ml)}) കൃത്യത കുറവാണ് — സാധ്യതാ വിഭാഗം മാത്രം കാണിക്കുന്നു."
        prob_en = f"{risk_band} Band (Percentage hidden — optional inputs omitted)"
        prob_ml = f"{risk_band} വിഭാഗം (ഓപ്ഷണൽ വിവരങ്ങൾ ഇല്ലാത്തതിനാൽ % മറച്ചിരിക്കുന്നു)"
    else:
        sub_en = "Routine Screening • Study cohort estimate — does not guarantee absence of disease."
        sub_ml = "സാധാരണ പരിശോധന • പഠന ഗ്രൂപ്പിലെ ഏകദേശ കണക്ക് — രോഗമില്ലെന്ന ഉറപ്പല്ല."

    X_for_shap = scaler.transform(np.array([raw_values], dtype=float))
    if imputer is not None:
        X_for_shap = imputer.transform(X_for_shap)
    if np.isnan(X_for_shap).any() and "healthy_bg_median" in bundle:
        nan_mask = np.isnan(X_for_shap)
        X_for_shap[nan_mask] = np.take(bundle["healthy_bg_median"], np.where(nan_mask)[1])

    shap_vals = extract_shap_values(explainer, X_for_shap, pos_idx)
    drivers_up, drivers_down, all_shap = [], [], []

    for idx, feat in enumerate(features):
        en_lbl, ml_lbl = FEATURE_LABELS.get(feat, (feat, feat))
        val_raw = req.inputs.get(feat)
        val_en = format_human_value(feat, val_raw, "en")
        val_ml = format_human_value(feat, val_raw, "ml")
        imp = round(float(shap_vals[idx]), 3)

        entry = {
            "feature": en_lbl,
            "feature_ml": ml_lbl,
            "display_value_en": val_en,
            "display_value_ml": val_ml,
            "impact_log_odds": imp,
            "plain_en": f"{en_lbl}: {val_en}",
            "plain_ml": f"{ml_lbl}: {val_ml}"
        }
        all_shap.append(entry)
        if val_raw is None:
            continue
        if imp >= 0.20:
            drivers_up.append(entry)
        elif imp <= -0.20:
            drivers_down.append(entry)

    drivers_up.sort(key=lambda x: x["impact_log_odds"], reverse=True)
    drivers_down.sort(key=lambda x: x["impact_log_odds"])
    all_shap.sort(key=lambda x: abs(x["impact_log_odds"]), reverse=True)

    tech = build_technical_metadata(
        disease, bundle, age_range_str,
        eligibility="Eligible (Reduced Reliability)" if reduced_reliability else "Eligible (All Validation Checks Passed)",
        missing_fields=missing_fields,
        suppression_reason="None — prediction executed",
        rule_triggered="Routine Screening Gate"
    )

    return {
        "disease": disease,
        "disease_title_en": title_en,
        "disease_title_ml": title_ml,
        "severity_tier": "routine",
        "prediction_status": "Validated",
        "show_score": True,
        "show_percent": show_percent,
        "reduced_reliability": reduced_reliability,
        "status_badge_en": "Validated (Reduced Reliability)" if reduced_reliability else "Validated",
        "status_badge_ml": "സാധൂകരിച്ചത് (കൃത്യത കുറവ്)" if reduced_reliability else "സാധൂകരിച്ചത്",
        "headline_en": headline_en,
        "headline_ml": headline_ml,
        "subheadline_en": sub_en,
        "subheadline_ml": sub_ml,
        "suppression_reason_en": "",
        "suppression_reason_ml": "",
        "patient_age_en": f"{age_val} years",
        "patient_age_ml": f"{age_val} വയസ്സ്",
        "training_age_range_en": age_range_str,
        "training_age_range_ml": age_range_ml,
        "risk_probability_en": prob_en,
        "risk_probability_ml": prob_ml,
        "risk_band": risk_band,
        "score": score,
        "risk_percent": risk_percent if show_percent else None,
        "egfr": egfr_data,
        "clinical_observations": clinical_obs,
        "drivers_up": drivers_up,
        "drivers_down": drivers_down,
        "all_shap_features": all_shap,
        "technical_details": tech,
        "suggested_department": recommended_dept,
        "disclaimer_en": "AI-assisted screening • Not a medical diagnosis",
        "disclaimer_ml": "AI സഹായത്തോടെയുള്ള പ്രാഥമിക പരിശോധന • ഇതൊരു വൈദ്യശാസ്ത്ര രോഗനിർണയമല്ല"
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


@app.post("/triage", dependencies=[Depends(verify_api_key)])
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

    lower_text = text.lower()
    matched_red_flags = []
    is_mental_health_crisis = False

    # 1. Check Mental Health Crisis FIRST so Tele-MANAS 14416 is never missed
    for pat, override_dept, override_cond in MENTAL_HEALTH_PATTERNS:
        if is_pattern_mentioned(lower_text, pat):
            is_mental_health_crisis = True
            matched_red_flags.append((override_dept, override_cond))
            break

    # 2. Collect ALL Medical Emergency Flags (clause-aware, no early break)
    for pat, override_dept, override_cond in MEDICAL_RED_FLAG_PATTERNS:
        if is_pattern_mentioned(lower_text, pat):
            matched_red_flags.append((override_dept, override_cond))

    red_flag_triggered = len(matched_red_flags) > 0
    red_flag_reason = ""
    if red_flag_triggered:
        pred_urgency = "Emergency"
        unclear_fallback = False
        pred_dept = matched_red_flags[0][0]
        seen_conds = set()
        override_entries = []
        for _, cond in matched_red_flags:
            if cond not in seen_conds:
                seen_conds.add(cond)
                override_entries.append({"condition": cond, "match_tier": "Red-Flag Rule", "match_score": 1.0})
        red_flag_reason = "Critical red-flag symptoms detected: " + ", ".join(seen_conds)
        doctor_suggestions = (override_entries + doctor_suggestions)[:3]

    pediatric_routed = False
    if 0 <= req.patient_age < 14 and not red_flag_triggered and pred_dept in ["General Medicine", "Cardiology", "Endocrinology"]:
        pred_dept = "Pediatrics"
        pediatric_routed = True

    structured = extract_structured_symptoms(text)
    if is_mental_health_crisis and len(matched_red_flags) > 1:
        advice_ml = "അടിയന്തര ശ്രദ്ധ ആവശ്യമാണ്: മാനസികാരോഗ്യ സഹായത്തിനായി Tele-MANAS (14416) വിളിക്കുക; ഒപ്പം അടിയന്തര വൈദ്യസഹായത്തിനായി 108 / 112 വിളിക്കുക."
        advice_en = "Immediate crisis & medical alert: Call Tele-MANAS (14416) for free 24x7 mental health support and 108 / 112 for medical emergency."
    elif is_mental_health_crisis:
        advice_ml = "നിങ്ങൾ തനിച്ചല്ല. അടിയന്തര മാനസികാരോഗ്യ സഹായത്തിനായി ഉടൻ Tele-MANAS (14416 / 1800-891-4416) അല്ലെങ്കിൽ 112 വിളിക്കുക."
        advice_en = "You are not alone. Call Tele-MANAS (14416 / 1800-891-4416) or 112 immediately for free 24x7 support."
    elif red_flag_triggered or pred_urgency == "Emergency":
        advice_ml = "അടിയന്തര ശ്രദ്ധ ആവശ്യമാണ്. ഉടൻ 108 / 112 വിളിക്കുക അല്ലെങ്കിൽ എമർജൻസി വിഭാഗത്തിൽ എത്തുക."
        advice_en = "Emergency Alert! Call 108 / 112 or visit the Emergency Department immediately."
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
