from typing import Any, Dict, Optional
import os
import secrets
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
    # TODO: Restore full v8.3 calibrated ML + SHAP + OOD gate logic from GitHub commit history
    disease = (req.disease or "heart").lower().strip()
    return {
        "disease": disease,
        "severity_tier": "routine",
        "prediction_status": "Pending v8.3 restore",
        "show_score": False,
        "show_percent": False,
        "reduced_reliability": True,
        "risk_band": "Not Available",
        "message": "Restore v8.3 risk.py from GitHub history to enable calibrated ML risk scoring.",
    }
