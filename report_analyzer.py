import os
import json
import fitz  # PyMuPDF
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
import google.generativeai as genai

router = APIRouter(prefix="/ai", tags=["AI Report Analyzer"])

# Configure Gemini API key from environment variable (.env / Render / Railway)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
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
    language: str = Form("en"),  # "en" or "ml"
):
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY not configured on server.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    content_type = (file.content_type or "").lower()
    lang_name = "Malayalam" if language.lower().startswith("ml") else "English"

    system_prompt = f"""
You are a medical report explanation assistant for the Aleena Care app.
Analyze the uploaded medical report and explain it clearly in {lang_name}.

STRICT RULES:
1. Extract ONLY values, units, and reference ranges explicitly present in the report. NEVER invent or guess values or reference ranges.
2. Mark each parameter as "Normal", "High", "Low", or "Needs Verification" strictly using the report's own reference range.
3. If any value is blurry or unclear, mark status as "Needs Verification".
4. Do NOT diagnose any disease or prescribe any medicine.
5. Keep "summary" concise (2-3 simple sentences) so it can be read aloud via Text-to-Speech.
6. Recommend the most relevant department from: General Medicine, Cardiology, Endocrinology, Nephrology, Gastroenterology, Hematology, Dermatology, Dental.

Respond ONLY with a valid JSON object (no markdown, no backticks):
{{
  "report_type": "e.g., Blood Test / CBC / Lipid Profile",
  "summary": "Simple spoken-friendly summary in {lang_name}",
  "parameters": [
    {{
      "name": "Test name",
      "value": "Extracted value",
      "unit": "Unit",
      "reference_range": "Reference range from report or Not specified",
      "status": "Normal | High | Low | Needs Verification"
    }}
  ],
  "recommended_department": "Department name",
  "disclaimer": "AI explanation is not a medical diagnosis. Please consult a doctor."
}}
"""

    try:
        model = genai.GenerativeModel(
            model_name="gemini-2.0-flash",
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

        raw_text = response.text.strip()
        return json.loads(raw_text)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
