import math
import os
import re
import joblib
import numpy as np
from fastapi import FastAPI, Header, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Optional

API_SECRET_KEY = os.getenv("ALEENA_API_KEY", "aleena-care-v1-secret-2026")

app = FastAPI(
    title="Aleena AI Engine",
    description="Hybrid Clinical AI (Calibrated Monotonic ML + CKD-EPI 2021 eGFR + ACC/AHA Rules + SHAP)",
    version="7.0.0"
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
    "heart": ("Cardiovascular / Heart Disease Screening", "ഹൃദ്രോഗ സാധ്യതാ പരിശോധന (Heart Screening)"),
    "diabetes": ("Type 2 Diabetes Mellitus Screening", "പ്രമേഹ സാധ്യതാ പരിശോധന (Diabetes Screening)"),
    "kidney": ("Chronic Kidney Disease (CKD) Screening", "വൃക്കരോഗ സാധ്യതാ പരിശോധന (CKD Screening)"),
}

REQUIRED_FEATURES = {
    "heart": ["age", "cp", "trestbps", "exang"],
    "diabetes": ["glucose", "bmi", "age"],
    "kidney": ["age", "sc", "bu", "hemo"],
}

FEATURE_LABELS = {
    "age": ("Age", "പ്രായം"),
    "sex": ("Biological Sex (statistical factor)", "ലിംഗഭേദം (statistical factor)"),
    "cp": ("Chest Pain Type", "നെഞ്ചുവേദനയുടെ സ്വഭാവം"),
    "trestbps": ("Resting Systolic BP", "വിശ്രമിക്കുമ്പോഴുള്ള BP"),
    "chol": ("Serum Cholesterol", "കൊളസ്ട്രോൾ"),
    "fbs": ("Fasting Sugar > 120", "ഫാസ്റ്റിംഗ് ഷുഗർ > 120"),
    "thalach": ("Max Exercise Heart Rate", "വ്യായാമ ടെസ്റ്റിലെ പരമാവധി ഹൃദയമിടിപ്പ്"),
    "exang": ("Exercise-Induced Angina", "വ്യായാമ സമയത്തെ നെഞ്ചുവേദന"),
    "pregnancies": ("Pregnancies", "ഗർഭധാരണ എണ്ണം"),
    "glucose": ("2-Hr OGTT / Post-Meal Glucose", "2-മണിക്കൂർ OGTT / ഭക്ഷണശേഷമുള്ള ഗ്ലൂക്കോസ്"),
    "bp": ("Diastolic BP", "താഴത്തെ രക്തസമ്മർദ്ദം (Diastolic BP)"),
    "bmi": ("BMI", "ശരീരഭാര സൂചിക (BMI)"),
    "dpf": ("Family Genetic Score", "പാരമ്പര്യ ഘടകം"),
    "sg": ("Urine Specific Gravity", "മൂത്രത്തിന്റെ സാന്ദ്രത"),
    "al": ("Urine Albumin", "മൂത്രത്തിലെ ആൽബുമിൻ"),
    "bgr": ("Random Blood Glucose", "റാൻഡം ബ്ലഡ് ഗ്ലൂക്കോസ്"),
    "bu": ("Blood Urea", "ബ്ലഡ് യൂറിയ"),
    "sc": ("Serum Creatinine", "സെറം ക്രിയാറ്റിനിൻ"),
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
        return "Not provided" if lang == "en" else "നൽകിയിട്ടില്ല"
    iv = int(round(val))
    if feat == "sex":
        return ("Male" if iv == 1 else "Female") if lang == "en" else ("പുരുഷൻ" if iv == 1 else "സ്ത്രീ")
    if feat == "cp":
        en_map = {
            0: "No chest pain",
            1: "Non-anginal chest pain",
            2: "Atypical angina",
            3: "Typical angina (exertional)"
        }
        ml_map = {
            0: "നെഞ്ചുവേദന ഇല്ല",
            1: "ഹൃദയസംബന്ധമല്ലാത്ത വേദന (Non-anginal)",
            2: "അസാധാരണ നെഞ്ചുവേദന (Atypical angina)",
            3: "സാധാരണ ആൻജീന (Typical angina)"
        }
        return en_map.get(iv, str(iv)) if lang == "en" else ml_map.get(iv, str(iv))
    if feat in ("exang", "fbs"):
        return ("Yes" if iv == 1 else "No") if lang == "en" else ("ഉണ്ട്" if iv == 1 else "ഇല്ല")
    if feat == "al":
        return "Negative (0)" if iv == 0 else f"Positive (+{iv})"
    if feat == "age":
        return f"{iv} yrs" if lang == "en" else f"{iv} വയസ്സ്"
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


def compute_ckd_epi_2021_egfr(sc: float, age: float, sex: int) -> Dict[str, object]:
    sc = max(sc, 0.2)
    age = max(age, 18.0)
    kappa, alpha, mult = (0.7, -0.241, 143.704) if sex == 0 else (0.9, -0.302, 142.0)
    ratio = sc / kappa
    egfr_val = round(float(mult * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200) * (0.9938 ** age)))

    if egfr_val >= 90:
        stage, desc_en, desc_ml = "G1", "Normal kidney filtration", "സാധാരണ വൃക്ക പ്രവർത്തനം (G1)"
    elif egfr_val >= 60:
        stage, desc_en, desc_ml = "G2", "Mildly reduced filtration", "നേരിയ കുറവ് (Mildly reduced · G2)"
    elif egfr_val >= 45:
        stage, desc_en, desc_ml = "G3a", "Mild to moderately reduced", "മിതമായ കുറവ് (G3a)"
    elif egfr_val >= 30:
        stage, desc_en, desc_ml = "G3b", "Moderate to severely reduced", "കൂടുതൽ കുറവ് (G3b)"
    elif egfr_val >= 15:
        stage, desc_en, desc_ml = "G4", "Severely reduced function", "ഗുരുതരമായ കുറവ് (G4)"
    else:
        stage, desc_en, desc_ml = "G5", "Kidney failure range", "വൃക്ക സ്തംഭന പരിധി (G5)"

    return {"value": egfr_val, "stage": stage, "description_en": desc_en, "description_ml": desc_ml}


def extract_shap_values(explainer, row_for_shap: np.ndarray, pos_idx: int) -> np.ndarray:
    sv = explainer.shap_values(row_for_shap)
    if isinstance(sv, list):
        return np.array(sv[pos_idx][0], dtype=float)
    sv_arr = np.array(sv, dtype=float)
    if sv_arr.ndim == 3:
        return sv_arr[0, :, pos_idx]
    return sv_arr[0]


def run_clinical_rule_engine(disease: str, inputs: Dict[str, Optional[float]]) -> List[Dict[str, str]]:
    obs = []
    if disease == "heart":
        bp = inputs.get("trestbps")
        if bp is not None:
            if bp >= 130:
                s_en, s_ml = "High BP (≥130 mmHg · ACC/AHA)", "ഉയർന്ന രക്തസമ്മർദ്ദം (High: ≥130 mmHg)"
            elif bp >= 120:
                s_en, s_ml = "Elevated BP (120–129 mmHg · ACC/AHA)", "ഉയർന്നുവരുന്ന രക്തസമ്മർദ്ദം (Elevated: 120–129 mmHg)"
            else:
                s_en, s_ml = "Normal BP (<120 mmHg · ACC/AHA)", "സാധാരണ രക്തസമ്മർദ്ദം (<120 mmHg)"
            obs.append({"parameter": "Resting Systolic BP", "value": f"{int(bp)} mmHg", "status_en": s_en, "status_ml": s_ml})

        chol = inputs.get("chol")
        if chol is not None:
            s_en = "High (≥240)" if chol >= 240 else ("Borderline (200–239)" if chol >= 200 else "Desirable (<200)")
            s_ml = "ഉയർന്ന കൊളസ്ട്രോൾ (≥240)" if chol >= 240 else ("ബോർഡർലൈൻ (200–239)" if chol >= 200 else "സാധാരണ നിലയിൽ (<200)")
            obs.append({"parameter": "Serum Cholesterol", "value": f"{int(chol)} mg/dL", "status_en": s_en, "status_ml": s_ml})

        cp = inputs.get("cp") or 0
        if cp > 0:
            obs.append({
                "parameter": "Chest Pain Symptom",
                "value": format_human_value("cp", cp, "en"),
                "status_en": "Active chest pain — requires prompt clinical evaluation regardless of statistical score",
                "status_ml": "നെഞ്ചുവേദന ലക്ഷണം ഉണ്ട് — ദീർഘകാല സ്കോർ കുറവാണെങ്കിലും ഡോക്ടറെ കാണണം"
            })

    elif disease == "kidney":
        sc = inputs.get("sc")
        if sc is not None:
            obs.append({
                "parameter": "Serum Creatinine",
                "value": f"{sc} mg/dL",
                "status_en": "Elevated (>1.5)" if sc > 1.5 else ("Borderline (1.2–1.5; age/sex dependent)" if sc > 1.2 else "Normal (0.6–1.2 mg/dL)"),
                "status_ml": "ഉയർന്ന നിലയിൽ (>1.5)" if sc > 1.5 else ("ബോർഡർലൈൻ (1.2–1.5)" if sc > 1.2 else "സാധാരണ പരിധിയിൽ (0.6–1.2)")
            })
        bu = inputs.get("bu")
        if bu is not None:
            obs.append({
                "parameter": "Blood Urea",
                "value": f"{bu} mg/dL",
                "status_en": "Elevated (>45 mg/dL)" if bu > 45 else ("Borderline (40–45 mg/dL)" if bu > 40 else "Normal Blood Urea range (15–40 mg/dL)"),
                "status_ml": "ഉയർന്ന നിരക്ക് (>45 mg/dL)" if bu > 45 else ("ബോർഡർലൈൻ (40–45)" if bu > 40 else "സാധാരണ Blood Urea പരിധിയിൽ (15–40 mg/dL)")
            })
        hemo = inputs.get("hemo")
        if hemo is not None:
            obs.append({
                "parameter": "Hemoglobin",
                "value": f"{hemo} g/dL",
                "status_en": "Low (<11.5)" if hemo < 11.5 else ("Age & sex dependent (11.5–13.5)" if hemo <= 13.5 else "Normal (>13.5 g/dL)"),
                "status_ml": "കുറഞ്ഞ അളവ് (<11.5)" if hemo < 11.5 else ("പ്രായവും ലിംഗഭേദവും അനുസരിച്ച് മാറാം (11.5–13.5)" if hemo <= 13.5 else "സാധാരണ നിലയിൽ")
            })
        bp = inputs.get("bp")
        if bp is not None:
            obs.append({
                "parameter": "Diastolic BP",
                "value": f"{int(bp)} mmHg",
                "status_en": "High Diastolic BP (≥80 mmHg)" if bp >= 80 else "Normal Diastolic BP (<80 mmHg)",
                "status_ml": "ഉയർന്ന Diastolic BP (≥80 mmHg)" if bp >= 80 else "സാധാരണ Diastolic BP (<80 mmHg)"
            })

    elif disease == "diabetes":
        glu = inputs.get("glucose")
        if glu is not None:
            obs.append({
                "parameter": "2-Hr OGTT / Post-Meal Glucose",
                "value": f"{int(glu)} mg/dL",
                "status_en": "Diabetes range (≥200 mg/dL)" if glu >= 200 else ("Prediabetes / Borderline (140–199 mg/dL)" if glu >= 140 else "Normal 2-hr OGTT range (<140 mg/dL)"),
                "status_ml": "ഉയർന്ന നിരക്ക് (≥200 mg/dL — ഡോക്ടറെ കാണുക)" if glu >= 200 else ("ബോർഡർലൈൻ / Prediabetes (140–199 mg/dL)" if glu >= 140 else "സാധാരണ 2-hr OGTT പരിധിയിൽ (<140 mg/dL)")
            })
        bmi = inputs.get("bmi")
        if bmi is not None:
            obs.append({
                "parameter": "BMI",
                "value": f"{bmi} kg/m²",
                "status_en": "Overweight/Obese (≥25)" if bmi >= 25 else "Healthy BMI (18.5–24.9)",
                "status_ml": "അമിതഭാര പരിധി (≥25)" if bmi >= 25 else "സാധാരണ ശരീരഭാരം (18.5–24.9)"
            })

    return obs


@app.get("/")
def health_check():
    return {"status": "online", "engine": "Aleena Hybrid AI Engine v7.0"}


@app.get("/metrics")
def get_model_metrics():
    data = {d: {"selected_model": b["model_name"], "training_ranges": b.get("ranges", {}), "evaluation": b["metrics"]} for d, b in BUNDLES.items()}
    data["symptom_triage_nlp"] = TRIAGE_BUNDLE["metrics"]
    return data


def score_vector(bundle, raw_vals: List[float]) -> float:
    scaler = bundle["scaler"]
    imputer = bundle.get("imputer")
    model = bundle["model"]
    pos_idx = int(bundle.get("pos_class_idx", 1))
    X_scaled = scaler.transform(np.array([raw_vals], dtype=float))
    if imputer is not None:
        X_scaled = imputer.transform(X_scaled)
    return float(model.predict_proba(X_scaled)[0][pos_idx])


@app.post("/risk", dependencies=[Depends(verify_api_key)])
def predict_disease_risk(req: RiskRequest):
    disease = req.disease.lower().strip()
    if disease not in BUNDLES:
        raise HTTPException(status_code=400, detail="Invalid disease.")

    for req_feat in REQUIRED_FEATURES[disease]:
        if req.inputs.get(req_feat) is None:
            raise HTTPException(status_code=422, detail=f"Missing required core input: {req_feat}")

    bundle = BUNDLES[disease]
    features: List[str] = bundle["features"]
    scaler = bundle["scaler"]
    imputer = bundle.get("imputer")
    explainer = bundle["explainer"]
    ranges = bundle.get("ranges", {})
    pos_idx = int(bundle.get("pos_class_idx", 1))

    raw_values = []
    missing_fields = []
    out_of_range_msgs_en = []
    out_of_range_msgs_ml = []

    for f in features:
        val = req.inputs.get(f)
        en_lbl, ml_lbl = FEATURE_LABELS.get(f, (f, f))
        if val is None or (isinstance(val, float) and math.isnan(val)):
            raw_values.append(np.nan)
            missing_fields.append(en_lbl)
        else:
            fval = float(val)
            raw_values.append(fval)
            if f in ranges:
                lo, hi = ranges[f]
                if fval < lo or fval > hi:
                    out_of_range_msgs_en.append(f"{en_lbl} ({format_human_value(f, fval, 'en')}) is outside training range ({lo}–{hi})")
                    out_of_range_msgs_ml.append(f"{ml_lbl} ({format_human_value(f, fval, 'ml')}) മോഡൽ പരിശീലന പരിധിക്ക് ({lo}–{hi}) പുറത്താണ്")

    sex_omitted = ("sex" in features and req.inputs.get("sex") is None)
    if sex_omitted:
        sex_idx = features.index("sex")
        vals_male = list(raw_values); vals_male[sex_idx] = 1.0
        vals_female = list(raw_values); vals_female[sex_idx] = 0.0
        p_male = score_vector(bundle, vals_male)
        p_female = score_vector(bundle, vals_female)
        prob = max(p_male, p_female)
        lo_pct, hi_pct = int(round(min(p_male, p_female) * 100)), int(round(max(p_male, p_female) * 100))
        est_en = f"~{lo_pct}% – {hi_pct}% (Range across Male/Female)"
        est_ml = f"~{lo_pct}% – {hi_pct}% (പുരുഷൻ/സ്ത്രീ പരിധി)"
    else:
        prob = score_vector(bundle, raw_values)
        risk_percent = int(round(prob * 100))
        est_en = f"~{risk_percent}% (Statistical screening estimate)"
        est_ml = f"~{risk_percent}% (സ്ക്രീനിംഗ് ഏകദേശ കണക്ക്)"

    score = round(prob, 2)
    risk_percent = int(round(prob * 100))

    if prob >= 0.65:
        risk_band, risk_band_ml = "High", "ഉയർന്ന സാധ്യത (High Screening Band)"
    elif prob >= 0.35:
        risk_band, risk_band_ml = "Moderate", "മിതമായ സാധ്യത (Moderate Screening Band)"
    else:
        risk_band, risk_band_ml = "Low", "കുറഞ്ഞ സാധ്യത (Low Screening Band)"

    title_en, title_ml = DISEASE_TITLES[disease]
    clinical_obs = run_clinical_rule_engine(disease, req.inputs)

    symptom_warning_en = ""
    symptom_warning_ml = ""
    urgent_triage_alert = False
    if disease == "heart":
        cp_val = req.inputs.get("cp") or 0
        ex_val = req.inputs.get("exang") or 0
        if cp_val > 0 or ex_val == 1:
            symptom_warning_en = "⚠️ Clinical Safety Notice: This long-term statistical estimate does NOT rule out current chest pain. If pain persists or worsens, consult a doctor immediately."
            symptom_warning_ml = "⚠️ പ്രധാന മുന്നറിയിപ്പ്: ഈ ദീർഘകാല സ്കോർ ഇപ്പോഴത്തെ നെഞ്ചുവേദനയെ ഒഴിവാക്കുന്നില്ല. വേദന തുടർന്നാൽ ഉടൻ ഡോക്ടറെ കാണുക."
            if cp_val >= 3 or ex_val == 1:
                urgent_triage_alert = True

    # Pima Diabetes Demographic Extrapolation Check (Female 21+ only)
    if disease == "diabetes":
        sex_in = req.inputs.get("sex")
        age_in = float(req.inputs.get("age") or 30)
        if sex_in == 1.0 or age_in < 21:
            out_of_range_msgs_en.append("Diabetes dataset was trained on females aged 21+; result for males or age <21 is an extrapolation")
            out_of_range_msgs_ml.append("പ്രമേഹ മോഡൽ 21 വയസ്സിന് മുകളിലുള്ള സ്ത്രീകളുടെ ഡാറ്റയിലാണ് പരിശീലിപ്പിച്ചത് — പുരുഷന്മാർക്കോ <21 വയസ്സിനോ ഇത് ഏകദേശ കണക്ക് മാത്രമാണ്")

    completeness_en = f"ℹ️ Optional fields omitted ({', '.join(missing_fields)}) — screening reliability is reduced." if missing_fields else ""
    completeness_ml = f"ℹ️ ചില ഓപ്ഷണൽ വിവരങ്ങൾ നൽകിയിട്ടില്ല ({', '.join(missing_fields)}) — കൃത്യത താരതമ്യേന കുറവായിരിക്കും." if missing_fields else ""

    range_warning_en = ("⚠️ Extrapolation Notice: " + "; ".join(out_of_range_msgs_en) + ".") if out_of_range_msgs_en else ""
    range_warning_ml = ("⚠️ പരിധി മുന്നറിയിപ്പ്: " + "; ".join(out_of_range_msgs_ml) + ".") if out_of_range_msgs_ml else ""

    egfr_data = None
    discordance_en = ""
    discordance_ml = ""
    if disease == "kidney":
        sex_in = req.inputs.get("sex")
        sc_f = float(req.inputs["sc"])
        age_f = float(req.inputs["age"])
        if sex_in is None:
            e_m = compute_ckd_epi_2021_egfr(sc_f, age_f, 1)
            e_f = compute_ckd_epi_2021_egfr(sc_f, age_f, 0)
            egfr_data = {
                "is_range": True,
                "value": e_m["value"],
                "stage": f"{e_f['stage']}–{e_m['stage']}",
                "description_en": f"Male: {e_m['value']} ({e_m['stage']}) | Female: {e_f['value']} ({e_f['stage']})",
                "description_ml": f"പുരുഷൻ: {e_m['value']} ({e_m['stage']}) | സ്ത്രീ: {e_f['value']} ({e_f['stage']})"
            }
        else:
            egfr_data = compute_ckd_epi_2021_egfr(sc_f, age_f, int(sex_in))
            if risk_band == "High" and egfr_data["stage"] in ["G1", "G2"]:
                discordance_en = "⚠️ Rule vs ML Notice: eGFR indicates G1/G2 filtration, while ML score is elevated due to secondary markers. Do not rely on ML alone."
                discordance_ml = "⚠️ ശ്രദ്ധിക്കുക: eGFR പ്രകാരം വൃക്ക പ്രവർത്തനം G1/G2 ആണ്; മറ്റ് മാർക്കറുകൾ കാരണമാണ് ML സ്കോർ ഉയർന്നത്. ML മാത്രം വിശ്വസിക്കരുത്."

    recommended_dept = "Cardiology" if disease == "heart" else ("Endocrinology" if disease == "diabetes" else "General Medicine")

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

        entry = {
            "feature": en_lbl,
            "feature_ml": ml_lbl,
            "display_value_en": val_en,
            "display_value_ml": val_ml,
            "impact_log_odds": imp,
            "plain_en": f"{en_lbl}: {val_en} (increases score vs healthy baseline)" if imp > 0 else f"{en_lbl}: {val_en} (lowers score vs healthy baseline)",
            "plain_ml": f"{ml_lbl}: {val_ml} (ആരോഗ്യമുള്ള വ്യക്തിയെ അപേക്ഷിച്ച് സ്കോർ ഉയർത്തുന്നു)" if imp > 0 else f"{ml_lbl}: {val_ml} (ആരോഗ്യമുള്ള വ്യക്തിയെ അപേക്ഷിച്ച് സ്കോർ കുറയ്ക്കുന്നു)"
        }
        all_shap.append(entry)

        if val_raw is None or (isinstance(val_raw, float) and math.isnan(val_raw)):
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
        "risk_band": risk_band,
        "risk_band_ml": risk_band_ml,
        "score": score,
        "risk_percent": risk_percent,
        "estimate_label_en": est_en,
        "estimate_label_ml": est_ml,
        "model_used": bundle["model_name"],
        "egfr": egfr_data,
        "symptom_warning_en": symptom_warning_en,
        "symptom_warning_ml": symptom_warning_ml,
        "urgent_triage_alert": urgent_triage_alert,
        "range_warning_en": range_warning_en,
        "range_warning_ml": range_warning_ml,
        "completeness_en": completeness_en,
        "completeness_ml": completeness_ml,
        "discordance_en": discordance_en,
        "discordance_ml": discordance_ml,
        "clinical_observations": clinical_obs,
        "drivers_up": drivers_up,
        "drivers_down": drivers_down,
        "minor_factors": minor_factors,
        "all_shap_features": all_shap,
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
