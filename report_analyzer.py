import os
import re
import json
import fitz  # PyMuPDF
from typing import Optional, Tuple, Dict, Any, List
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
import google.generativeai as genai
from clinical_rules import apply_clinical_rules

router = APIRouter(prefix="/ai", tags=["AI Report Analyzer"])

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

# Standard test name normalization map
TEST_NAME_MAP = {
    "asat": "AST (SGOT)",
    "sgot": "AST (SGOT)",
    "alat": "ALT (SGPT)",
    "sgpt": "ALT (SGPT)",
    "hb": "Haemoglobin",
    "hgb": "Haemoglobin",
    "fbs": "Fasting Blood Sugar",
    "ppbs": "Postprandial Blood Sugar",
    "rbs": "Random Blood Sugar",
    "tsh": "TSH (Thyroid Stimulating Hormone)",
    "cr": "Creatinine",
    "creat": "Creatinine",
}


def extract_pdf_text(file_bytes: bytes) -> str:
    """Extract raw text from PDF using PyMuPDF."""
    text = ""
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page in doc:
            text += page.get_text("text") + "\n"
    return text.strip()


def normalize_test_name(name: str) -> str:
    clean = (name or "").strip()
    key = clean.lower()
    if key in TEST_NAME_MAP:
        return TEST_NAME_MAP[key]
    return clean


def parse_float(value_str: str) -> Optional[float]:
    if not value_str:
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", str(value_str).replace(",", ""))
    return float(m.group(0)) if m else None


def parse_reference_range(range_str: str) -> Tuple[Optional[float], Optional[float]]:
    """Parse common range formats like '13 - 17', '0.70–1.30', '< 5.0', '> 60'."""
    if not range_str or "unavailable" in range_str.lower():
        return None, None
    s = range_str.replace(",", "").replace("–", "-").replace("—", "-").strip()

    # Format: low - high
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:-|to)\s*(-?\d+(?:\.\d+)?)", s, re.IGNORECASE)
    if m:
        return float(m.group(1)), float(m.group(2))

    # Format: < high or <= high
    m_lt = re.search(r"<=?\s*(-?\d+(?:\.\d+)?)", s)
    if m_lt:
        return None, float(m_lt.group(1))

    # Format: > low or >= low
    m_gt = re.search(r">=?\s*(-?\d+(?:\.\d+)?)", s)
    if m_gt:
        return float(m_gt.group(1)), None

    return None, None


def compute_deviation(val: Optional[float], low: Optional[float], high: Optional[float], unit: str) -> Dict[str, Any]:
    """Compute exact difference, deviation %, and status from numeric range."""
    if val is None or (low is None and high is None):
        return {
            "status": "Needs Verification",
            "difference": None,
            "deviation_percent": None,
            "range_low": low,
            "range_high": high,
        }

    unit_suffix = f" {unit}" if unit and "unavailable" not in unit.lower() else ""

    if low is not None and val < low:
        diff = round(val - low, 2)
        pct = round((abs(diff) / abs(low)) * 100.0, 2) if low != 0 else None
        return {
            "status": "Low",
            "difference": f"{diff}{unit_suffix}",
            "deviation_percent": f"{pct}% below lower limit" if pct is not None else None,
            "range_low": low,
            "range_high": high,
        }

    if high is not None and val > high:
        diff = round(val - high, 2)
        pct = round((abs(diff) / abs(high)) * 100.0, 2) if high != 0 else None
        return {
            "status": "High",
            "difference": f"+{diff}{unit_suffix}",
            "deviation_percent": f"{pct}% above upper limit" if pct is not None else None,
            "range_low": low,
            "range_high": high,
        }

    return {
        "status": "Normal",
        "difference": f"0{unit_suffix}",
        "deviation_percent": "0%",
        "range_low": low,
        "range_high": high,
    }


def enrich_with_analytics(result: Dict[str, Any], lang_is_ml: bool) -> Dict[str, Any]:
    params: List[Dict[str, Any]] = result.get("parameters", [])
    normal_cnt = 0
    high_cnt = 0
    low_cnt = 0
    unverified_cnt = 0

    voice_lines = []
    total = len(params)
    if lang_is_ml:
        voice_lines.append(f"നിങ്ങളുടെ റിപ്പോർട്ടിൽ ആകെ {total} പരിശോധനാ ഫലങ്ങളാണ് വിശകലനം ചെയ്തിരിക്കുന്നത്.")
    else:
        voice_lines.append(f"A total of {total} test parameters were analyzed in your report.")

    for p in params:
        p["name"] = normalize_test_name(p.get("name", ""))
        val = parse_float(p.get("value", ""))
        ref_str = p.get("reference_range", "")
        unit = p.get("unit", "")
        low, high = parse_reference_range(ref_str)

        dev = compute_deviation(val, low, high, unit)
        # Use Python-calculated status whenever a valid numeric range exists
        if low is not None or high is not None:
            p["status"] = dev["status"]
        p["difference"] = dev["difference"]
        p["deviation_percent"] = dev["deviation_percent"]
        p["range_low"] = dev["range_low"]
        p["range_high"] = dev["range_high"]
        p["reference_source"] = "Original report" if (ref_str and "unavailable" not in ref_str.lower()) else "Needs verification"

        st = (p.get("status") or "Needs Verification").lower()
        if st == "normal":
            normal_cnt += 1
        elif st == "high":
            high_cnt += 1
        elif st == "low":
            low_cnt += 1
        else:
            unverified_cnt += 1

        # Build full voice explanation line
        name = p["name"]
        val_txt = p.get("value", "")
        unit_txt = "" if "unavailable" in unit.lower() else unit
        if lang_is_ml:
            if st == "normal":
                voice_lines.append(f"{name}: {val_txt} {unit_txt}. ഇത് സാധാരണ പരിധിക്കുള്ളിലാണ്.")
            elif st == "high":
                diff_txt = p["difference"] or ""
                voice_lines.append(f"{name}: {val_txt} {unit_txt}. ഇത് സാധാരണ പരിധിയേക്കാൾ കൂടുതലാണ് ({diff_txt}).")
            elif st == "low":
                diff_txt = p["difference"] or ""
                voice_lines.append(f"{name}: {val_txt} {unit_txt}. ഇത് സാധാരണ പരിധിയേക്കാൾ കുറവാണ് ({diff_txt}).")
            else:
                voice_lines.append(f"{name}: {val_txt} {unit_txt}. ഇതിന്റെ സാധാരണ പരിധി സ്ഥിരീകരിക്കാൻ കഴിഞ്ഞിട്ടില്ല.")
        else:
            if st == "normal":
                voice_lines.append(f"{name}: {val_txt} {unit_txt}. Within reference range.")
            elif st == "high":
                diff_txt = p["difference"] or ""
                voice_lines.append(f"{name}: {val_txt} {unit_txt}. High, {diff_txt} above upper limit.")
            elif st == "low":
                diff_txt = p["difference"] or ""
                voice_lines.append(f"{name}: {val_txt} {unit_txt}. Low, {diff_txt} below lower limit.")
            else:
                voice_lines.append(f"{name}: {val_txt} {unit_txt}. Reference range unavailable; needs verification.")

    def pct(n: int) -> float:
        return round((n / total) * 100.0, 1) if total > 0 else 0.0

    result["analytics"] = {
        "total": total,
        "normal_count": normal_cnt,
        "high_count": high_cnt,
        "low_count": low_cnt,
        "unverified_count": unverified_cnt,
        "normal_pct": pct(normal_cnt),
        "high_pct": pct(high_cnt),
        "low_pct": pct(low_cnt),
        "unverified_pct": pct(unverified_cnt),
    }
    result["voice_script"] = " ".join(voice_lines)
    return result


@router.post("/analyze-report")
async def analyze_report(
    file: UploadFile = File(...),
    language: str = Form("en"),             # "en" or "ml"
    patient_age: Optional[int] = Form(None),
    patient_sex: Optional[str] = Form(None),
):
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY not configured on server.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    content_type = (file.content_type or "").lower()
    lang_is_ml = language.lower().startswith("ml")
    lang_name = "Malayalam" if lang_is_ml else "English"

    profile_note = ""
    if patient_age is not None:
        profile_note += f"Patient age: {patient_age} years. "
    if patient_sex:
        profile_note += f"Patient sex: {patient_sex}. "

    system_prompt = f"""
You are an expert medical report explanation assistant for the Aleena Care app.
Analyze the uploaded medical report and explain it clearly in simple, everyday {lang_name}.
{profile_note}

STRICT RULES:
1. Extract ONLY values, units, and reference ranges explicitly written in the report. NEVER invent or guess missing values, units, or reference ranges.
2. If a unit is missing in the report, set "unit" to "Unit unavailable".
3. If a reference range is missing in the report, set "reference_range" to "Reference range unavailable" and set "status" to "Needs Verification".
4. If a reference range IS present in the report, strictly compare the value against it and mark "status" as "Normal", "High", or "Low".
5. For ambiguous abbreviations like EGFR, use context (e.g., mL/min/1.73m2 -> kidney eGFR; ng/mL -> Epidermal Growth Factor Receptor). Do NOT guess full forms for unclear acronyms like B-GHBG.
6. For EVERY extracted parameter, provide a short, easy-to-understand "explanation" in {lang_name} explaining what that test measures.
7. Do NOT diagnose any disease or prescribe any medicine.
8. Keep "summary" concise (2-3 simple sentences) so it can be read aloud via Text-to-Speech.
9. Recommend the most relevant department from: General Medicine, Cardiology, Endocrinology, Nephrology, Gastroenterology, Hematology, Dermatology, Dental.

Respond ONLY with a valid JSON object (no markdown, no backticks):
{{
  "report_type": "e.g., Medical Examination Report / Blood Test / CBC",
  "summary": "Simple spoken-friendly summary in {lang_name}",
  "parameters": [
    {{
      "name": "Test name",
      "value": "Extracted value",
      "unit": "Unit or Unit unavailable",
      "reference_range": "Reference range from report or Reference range unavailable",
      "status": "Normal | High | Low | Needs Verification",
      "explanation": "Short 1-sentence explanation in {lang_name} of what this test measures"
    }}
  ],
  "recommended_department": "Department name",
  "disclaimer": "AI-generated explanation. Not a medical diagnosis. Please consult a doctor."
}}
"""

    try:
        model = genai.GenerativeModel(
            model_name=GEMINI_MODEL,
            generation_config={"response_mime_type": "application/json", "temperature": 0.2},
        )

        if "pdf" in content_type or (file.filename or "").lower().endswith(".pdf"):
            extracted_text = extract_pdf_text(content)
            if not extracted_text:
                raise HTTPException(
                    status_code=400,
                    detail="Could not extract text from PDF. Please upload a clear image/photo of the report.",
                )
            response = model.generate_content([system_prompt, f"REPORT TEXT:\n{extracted_text}"])
        elif content_type.startswith("image/"):
            image_part = {"mime_type": content_type, "data": content}
            response = model.generate_content([system_prompt, image_part])
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type. Upload PDF, JPG, or PNG.")

        parsed = json.loads(response.text.strip())
        # First apply your existing clinical_rules.py (which may fill verified reference ranges)
        ruled = apply_clinical_rules(parsed, patient_age=patient_age, patient_sex=patient_sex)
        # Then compute exact deviations, analytics dashboard counts, and full voice script
        return enrich_with_analytics(ruled, lang_is_ml=lang_is_ml)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
