import os
os.environ.setdefault("ALEENA_API_KEY", "test-ci-secret-key")

from fastapi.testclient import TestClient
from main import app

client = TestClient(app)
HEADERS = {"X-API-Key": os.environ["ALEENA_API_KEY"]}


def test_1_acute_resting_symptoms_emergency_suppressed():
    res = client.post("/risk", headers=HEADERS, json={
        "disease": "heart",
        "inputs": {"age": 45, "sex": 1, "cp": 0, "trestbps": 120, "exang": 0, "acute_symptoms": 1}
    })
    assert res.status_code == 200
    data = res.json()
    assert data["severity_tier"] == "emergency"
    assert data["prediction_status"] == "Not Available"
    assert data["show_score"] is False


def test_2_exang_triggers_urgent_suppressed():
    res = client.post("/risk", headers=HEADERS, json={
        "disease": "heart",
        "inputs": {"age": 45, "sex": 1, "cp": 0, "trestbps": 120, "exang": 1, "acute_symptoms": 0}
    })
    assert res.status_code == 200
    data = res.json()
    assert data["severity_tier"] == "urgent"
    assert data["show_score"] is False


def test_3_ood_age_20_returns_not_available():
    res = client.post("/risk", headers=HEADERS, json={
        "disease": "heart",
        "inputs": {"age": 20, "sex": 1, "cp": 0, "trestbps": 115, "exang": 0, "chol": 185, "fbs": 0, "thalach": 165}
    })
    assert res.status_code == 200
    assert res.json()["prediction_status"] == "Not Available"


def test_4_asymptomatic_inrange_highrisk_validated():
    res = client.post("/risk", headers=HEADERS, json={
        "disease": "heart",
        "inputs": {"age": 58, "sex": 1, "cp": 0, "trestbps": 150, "chol": 280, "fbs": 1, "thalach": 125, "exang": 0}
    })
    assert res.status_code == 200
    data = res.json()
    assert data["prediction_status"] == "Validated"
    assert data["show_score"] is True
    assert data["show_percent"] is True
    assert data["risk_band"] == "High"


def test_5_asymptomatic_inrange_lowrisk_validated():
    res = client.post("/risk", headers=HEADERS, json={
        "disease": "heart",
        "inputs": {"age": 34, "sex": 0, "cp": 0, "trestbps": 112, "chol": 175, "fbs": 0, "thalach": 168, "exang": 0}
    })
    assert res.status_code == 200
    assert res.json()["risk_band"] == "Low"


def test_6_omitted_optional_fields_band_only_no_suppress():
    res = client.post("/risk", headers=HEADERS, json={
        "disease": "heart",
        "inputs": {"age": 48, "sex": 1, "cp": 0, "trestbps": 124, "exang": 0, "chol": None, "fbs": None, "thalach": None}
    })
    assert res.status_code == 200
    data = res.json()
    assert data["prediction_status"] == "Validated"
    assert data["reduced_reliability"] is True
    assert data["show_percent"] is False


def test_7_diabetes_male_suppressed():
    res = client.post("/risk", headers=HEADERS, json={
        "disease": "diabetes",
        "inputs": {"age": 40, "sex": 1, "glucose": 130, "bmi": 25.0}
    })
    assert res.status_code == 200
    assert res.json()["prediction_status"] == "Not Available"


def test_8_triage_clause_aware_negation():
    r_neg = client.post("/triage", headers=HEADERS, json={"text": "I have no chest pain, only mild cold"})
    assert r_neg.json()["patient_view"]["red_flag_alert"] is False

    r_but = client.post("/triage", headers=HEADERS, json={"text": "I have no fever but chest pain"})
    assert r_but.json()["patient_view"]["red_flag_alert"] is True


def test_9_triage_word_boundaries_and_dual_crisis():
    r_ben = client.post("/triage", headers=HEADERS, json={"text": "What are the benefits of morning walk, feeling mild തളർച്ച"})
    assert r_ben.json()["patient_view"]["red_flag_alert"] is False

    r_dual = client.post("/triage", headers=HEADERS, json={"text": "chest pain and marikkaan thonnunnu"})
    body = r_dual.json()["patient_view"]
    assert body["red_flag_alert"] is True
    assert "14416" in body["advice_ml"]


def test_10_unauthorized_without_api_key():
    res = client.post("/risk", json={"disease": "heart", "inputs": {}})
    assert res.status_code == 401
