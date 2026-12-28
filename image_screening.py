import io
import json
import os
import numpy as np
from PIL import Image
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
import google.generativeai as genai

try:
    import tensorflow as tf
except ImportError:
    tf = None

router = APIRouter(prefix="/ai", tags=["AI Image Screening"])

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
MODEL_PATH = os.getenv("SKIN_MODEL_PATH", os.path.join("models", "aleena_skin_efficientnetb0.keras"))

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

# HAM10000 7 classes (alphabetical order - matches training)
SKIN_CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
SKIN_CLASS_LABELS = {
    "akiec": "Actinic Keratoses / Intraepithelial Carcinoma",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis-like Lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevi",
    "vasc": "Vascular Lesions",
}
HIGH_PRIORITY_CLASSES = {"mel", "bcc", "akiec"}

# Lazy-loaded EfficientNetB0 model (saves startup time)
_skin_model = None


def get_skin_model():
    global _skin_model
    if _skin_model is not None:
        return _skin_model
    if tf is None:
        return None
    if os.path.exists(MODEL_PATH):
        _skin_model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    return _skin_model


def predict_skin_lesion(image_bytes: bytes):
    model = get_skin_model()
    if model is None:
        return None

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224))
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array, verbose=0)[0]
    pred_idx = int(np.argmax(preds))
    pred_code = SKIN_CLASS_NAMES[pred_idx]
    confidence = float(preds[pred_idx]) * 100.0

    all_probs = {
        SKIN_CLASS_NAMES[i]: round(float(preds[i]) * 100.0, 2)
        for i in range(len(SKIN_CLASS_NAMES))
    }
    top_3 = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)[:3]

    return {
        "model_used": "EfficientNetB0 (HAM10000)",
        "predicted_class": pred_code,
        "predicted_label": SKIN_CLASS_LABELS[pred_code],
        "confidence": round(confidence, 2),
        "risk_flag": "High Priority Review" if pred_code in HIGH_PRIORITY_CLASSES else "Routine Review",
        "top_predictions": [
            {"code": code, "label": SKIN_CLASS_LABELS[code], "probability": prob}
            for code, prob in top_3
        ],
        "all_probabilities": all_probs,
    }


@router.post("/screen-image")
async def screen_image(
    file: UploadFile = File(...),
    category: str = Form("Skin"),   # "Skin" or "Dental"
    language: str = Form("en"),     # "en" or "ml"
):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty image uploaded.")

    content_type = (file.content_type or "").lower()
    if not content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a clear JPG or PNG image.")

    lang_is_ml = language.lower().startswith("ml")
    lang_name = "Malayalam" if lang_is_ml else "English"
    dept_map = {
        "skin": "Dermatology",
        "dental": "Dental",
    }
    recommended_dept = dept_map.get(category.lower(), "General Medicine")

    # 1) Run custom EfficientNetB0 model for Skin category
    ml_result = None
    if category.lower() == "skin":
        try:
            ml_result = predict_skin_lesion(content)
        except Exception as e:
            print(f"EfficientNetB0 prediction skipped: {e}")

    # 2) Fallback response if GEMINI_API_KEY is missing
    if not GEMINI_API_KEY:
        if ml_result is not None:
            if lang_is_ml:
                summary = (
                    f"നിങ്ങളുടെ ചിത്രത്തിന്റെ പ്രാഥമിക AI പരിശോധനയിൽ '{ml_result['predicted_label']}' "
                    f"സാധ്യത {ml_result['confidence']}% ആണ്. ഇത് രോഗനിർണയമല്ല; ദയവായി ഒരു ഡെർമറ്റോളജിസ്റ്റിനെ കാണിക്കുക."
                )
            else:
                summary = (
                    f"Preliminary AI screening suggests a pattern similar to {ml_result['predicted_label']} "
                    f"({ml_result['confidence']}% confidence). This is not a diagnosis; please consult a Dermatologist."
                )
            return {
                "quality_ok": True,
                "category": category,
                "summary": summary,
                "observations": [
                    f"Top ML match: {ml_result['predicted_class']} - {ml_result['predicted_label']} ({ml_result['confidence']}%)",
                    f"Priority level: {ml_result['risk_flag']}",
                ],
                "recommended_department": recommended_dept,
                "ml_screening": ml_result,
                "disclaimer": "Experimental preliminary screening only. Not a medical diagnosis. Doctor verification is required.",
            }
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY not configured and local ML model unavailable.")

    # 3) Gemini Vision prompt (enriched with EfficientNetB0 context when available)
    ml_context = ""
    if ml_result is not None:
        ml_context = f"""
Auxiliary ML Model Output (HAM10000 EfficientNetB0 - preliminary signal only, NOT a diagnosis):
- Top predicted pattern: {ml_result['predicted_class']} ({ml_result['predicted_label']}) at {ml_result['confidence']}% confidence
- Priority flag: {ml_result['risk_flag']}
Use this only as supportive context alongside your visual quality check; never present it as a confirmed diagnosis.
"""

    system_prompt = f"""
You are a preliminary visual screening assistant for the Aleena Care app.
Category selected by user: {category}
Respond in: {lang_name}
{ml_context}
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
        result = json.loads(response.text.strip())
        if ml_result is not None:
            result["ml_screening"] = ml_result
        return result

    except Exception as e:
        if ml_result is not None:
            return {
                "quality_ok": True,
                "category": category,
                "summary": f"Preliminary ML screening completed ({ml_result['predicted_label']}, {ml_result['confidence']}%). Please consult a Dermatologist for verification.",
                "observations": [
                    f"Top ML match: {ml_result['predicted_class']} - {ml_result['predicted_label']} ({ml_result['confidence']}%)",
                    f"Priority level: {ml_result['risk_flag']}",
                ],
                "recommended_department": recommended_dept,
                "ml_screening": ml_result,
                "disclaimer": "Experimental preliminary screening only. Not a medical diagnosis. Doctor verification is required.",
            }
        raise HTTPException(status_code=500, detail=f"Image screening failed: {str(e)}")
