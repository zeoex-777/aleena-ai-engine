import os
import json
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
import google.generativeai as genai

router = APIRouter(prefix="/ai", tags=["AI Image Screening"])

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)


@router.post("/screen-image")
async def screen_image(
    file: UploadFile = File(...),
    category: str = Form("Skin"),   # "Skin" or "Dental"
    language: str = Form("en"),     # "en" or "ml"
):
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY not configured on server.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty image uploaded.")

    content_type = (file.content_type or "").lower()
    if not content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a clear JPG or PNG image.")

    lang_name = "Malayalam" if language.lower().startswith("ml") else "English"
    dept_map = {
        "skin": "Dermatology",
        "dental": "Dental",
    }
    recommended_dept = dept_map.get(category.lower(), "General Medicine")

    system_prompt = f"""
You are a preliminary visual screening assistant for the Aleena Care app.
Category selected by user: {category}
Respond in: {lang_name}

STRICT SAFETY RULES:
1. First check image quality (lighting, focus, clarity). If it is too blurry, dark, or unclear, set "quality_ok" to false and ask the user to retake the photo in clear lighting.
2. Describe ONLY visible, objective observations (e.g., visible redness, discoloration, swelling, uneven texture).
3. NEVER diagnose cancer, infection, cavities, or any internal disease. Always state that this is a preliminary visual screening and doctor verification is required.
4. Keep "summary" concise (2-3 simple sentences) so it can be read aloud via Text-to-Speech.
5. Set "recommended_department" to "{recommended_dept}".

Respond ONLY with a valid JSON object (no markdown, no backticks):
{{
  "quality_ok": true,
  "category": "{category}",
  "summary": "Brief spoken-friendly visual observation in {lang_name}",
  "observations": [
    "Visible observation 1",
    "Visible observation 2"
  ],
  "recommended_department": "{recommended_dept}",
  "disclaimer": "Experimental preliminary screening only. Not a medical diagnosis. Doctor verification is required."
}}
"""

    try:
        model = genai.GenerativeModel(
            model_name=GEMINI_MODEL,
            generation_config={"response_mime_type": "application/json", "temperature": 0.2},
        )
        image_part = {"mime_type": content_type, "data": content}
        response = model.generate_content([system_prompt, image_part])
        return json.loads(response.text.strip())

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image screening failed: {str(e)}")
