import os
import secrets
from typing import Any, Dict, Optional
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel

router = APIRouter()


class RiskRequest(BaseModel):
    disease: str
    inputs: Dict[str, Any] = {}


def verify_api_key(x_api_key: Optional[str]):
    expected = os.getenv("ALEENA_API_KEY", "").strip()
    if not expected:
        raise HTTPException(status_code=500, detail="Server auth misconfigured")
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid API Key")


@router.post("/risk")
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
