import os
import json
import fitz  # PyMuPDF
from typing import Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
import google.generativeai as genai
from clinical_rules import apply_clinical_rules

router = APIRouter(prefix="/ai", tags=["AI Report Analyzer"])

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)


def extract_pdf_text(file_bytes: bytes) -> str:
    """Extract raw text from PDF using PyMuPDF."""
    text = ""
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page in doc:
            text += page.get_text("text") + "\n"
    return text.strip()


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
    lang_name = "Malayalam" if language.lower().startswith("ml") else "English"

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
5. For EVERY extracted parameter, provide a short, easy-to-understand "explanation" in {lang_name} explaining what that test measures (e.g., for Blood Pressure -> measure of blood pressure; for Creatinine -> test used to evaluate kidney function).
6. Do NOT diagnose any disease or prescribe any medicine.
7. Keep "summary" concise (2-3 simple sentences) so it can be read aloud via Text-to-Speech.
8. Recommend the most relevant department from: General Medicine, Cardiology, Endocrinology, Nephrology, Gastroenterology, Hematology, Dermatology, Dental.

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
        return apply_clinical_rules(parsed, patient_age=patient_age, patient_sex=patient_sex)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
