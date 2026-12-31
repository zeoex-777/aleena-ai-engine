import base64
import io
import json
import os
import numpy as np
from PIL import Image, ImageFilter
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
import google.generativeai as genai

try:
    import tensorflow as tf
except ImportError:
    tf = None

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    hf_hub_download = None

router = APIRouter(prefix="/ai", tags=["AI Image Screening"])

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
MODEL_PATH = os.getenv("SKIN_MODEL_PATH", os.path.join("models", "aleena_skin_efficientnetb0.keras"))
MURA_MODEL_PATH = os.getenv("MURA_MODEL_PATH", os.path.join("models", "aleena_mura_densenet121.keras"))
HF_REPO_ID = os.getenv("HF_REPO_ID", "")
HF_TOKEN = os.getenv("HF_TOKEN", None)

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

# HAM10000 7 classes (alphabetical order - matches sorted(df["dx"].unique()))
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

_skin_model = None
_mura_model = None


def _download_from_hf(filename: str, local_path: str) -> str:
    """Download model from Hugging Face to Render server cache if missing locally."""
    if os.path.exists(local_path):
        return local_path
    if not HF_REPO_ID or hf_hub_download is None:
        return ""
    try:
        print(f"Downloading {filename} from Hugging Face ({HF_REPO_ID})...")
        return hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=filename,
            token=HF_TOKEN,
        )
    except Exception as e:
        print(f"Hugging Face download failed for {filename}: {e}")
        return ""


def get_skin_model():
    global _skin_model
    if _skin_model is not None:
        return _skin_model
    if tf is None:
        return None
    path = _download_from_hf("aleena_skin_efficientnetb0.keras", MODEL_PATH)
    if path and os.path.exists(path):
        _skin_model = tf.keras.models.load_model(path, compile=False)
    return _skin_model


def get_mura_model():
    global _mura_model
    if _mura_model is not None:
        return _mura_model
    if tf is None:
        return None
    path = _download_from_hf("aleena_mura_densenet121.keras", MURA_MODEL_PATH)
    if path and os.path.exists(path):
        _mura_model = tf.keras.models.load_model(path, compile=False)
    return _mura_model


def check_image_quality(image_bytes: bytes, category: str = "Skin"):
    """Gate A: Category-aware quality check (no OpenCV needed)."""
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        return False, "invalid", "Invalid image file. Please upload a valid JPG or PNG photo."

    w, h = img.size
    if w < 100 or h < 100:
        return False, "retake", "Image resolution is too low. Please upload a clearer, higher-resolution image."

    gray = img.convert("L")
    gray_arr = np.array(gray, dtype=np.float32)
    cat_l = (category or "").lower()
    is_radiology = cat_l in {"x-ray", "xray", "mri", "ct", "ct scan", "auto"}

    mean_brightness = float(np.mean(gray_arr))
    std_contrast = float(np.std(gray_arr))

    if is_radiology:
        if mean_brightness < 5 or mean_brightness > 250 or std_contrast < 10.0:
            return False, "retake", "Scan image appears blank or lacks usable contrast. Please upload a clearer scan."
    else:
        if mean_brightness < 35:
            return False, "retake", "Image is too dark. Please retake the photo in good lighting."
        if mean_brightness > 235:
            return False, "retake", "Image is overexposed / too bright. Please avoid harsh flash."

    edges = gray.filter(ImageFilter.FIND_EDGES)
    edge_var = float(np.var(np.array(edges, dtype=np.float32)))
    if edge_var < (15.0 if is_radiology else 25.0):
        return False, "retake", "Image appears too blurry or flat. Please focus clearly on the affected area."

    return True, "ok", "Image quality is acceptable."


def _find_last_conv_layer(model):
    """Find the last 4D convolutional layer inside EfficientNetB0 (supports nested models)."""
    for layer in reversed(model.layers):
        if hasattr(layer, "layers"):
            nested = _find_last_conv_layer(layer)
            if nested is not None:
                return nested
        try:
            if len(layer.output_shape) == 4:
                return layer.name
        except Exception:
            continue
    return None


def _apply_jet_colormap(heatmap_2d: np.ndarray) -> np.ndarray:
    """Convert normalized 0..1 heatmap into an RGB jet-like colormap using NumPy only."""
    h = np.clip(heatmap_2d, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * h - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * h - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * h - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def generate_gradcam_base64(image_bytes: bytes, model, class_index: int) -> str:
    """Generate Grad-CAM overlay image as base64 JPEG string (no OpenCV needed)."""
    if tf is None or model is None:
        return ""
    try:
        orig_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        input_img = orig_img.resize((224, 224))
        img_array = np.expand_dims(np.array(input_img, dtype=np.float32), axis=0)

        last_conv_name = _find_last_conv_layer(model)
        if not last_conv_name:
            return ""

        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv_name).output, model.output],
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            loss = predictions[:, class_index]

        grads = tape.gradient(loss, conv_outputs)
        if grads is None:
            return ""

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        heatmap = heatmap.numpy()

        hm_rgb = _apply_jet_colormap(heatmap)
        hm_pil = Image.fromarray(hm_rgb).resize(orig_img.size, Image.BILINEAR)
        overlay = Image.blend(orig_img, hm_pil, alpha=0.45)

        buf = io.BytesIO()
        overlay.save(buf, format="JPEG", quality=82)
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception as e:
        print(f"Grad-CAM skipped: {e}")
        return ""


def predict_skin_lesion(image_bytes: bytes):
    model = get_skin_model()
    if model is None:
        return None

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((224, 224))
    img_array = np.expand_dims(np.array(img, dtype=np.float32), axis=0)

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
        "gradcam_base64": generate_gradcam_base64(image_bytes, model, pred_idx),
    }


def predict_mura_xray(image_bytes: bytes):
    """Run MURA musculoskeletal abnormality screening (Normal vs Abnormal)."""
    model = get_mura_model()
    if model is None:
        return None
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((224, 224))
    arr = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, axis=0)
    prob_abnormal = float(model.predict(arr, verbose=0)[0][0])
    label = "Abnormality Suspected" if prob_abnormal >= 0.5 else "No Obvious Abnormality Detected"
    return {
        "model_used": "DenseNet121 (MURA Musculoskeletal)",
        "predicted_label": label,
        "abnormality_score": round(prob_abnormal * 100.0, 2),
    }


@router.post("/screen-image")
async def screen_image(
    file: UploadFile = File(...),
    category: str = Form("Skin"),
    language: str = Form("en"),
):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty image uploaded.")

    content_type = (file.content_type or "").lower()
    if not content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a clear JPG or PNG image.")

    lang_is_ml = language.lower().startswith("ml")
    lang_name = "Malayalam" if lang_is_ml else "English"
    dept_map = {"skin": "Dermatology", "dental": "Dental", "eye": "Ophthalmology"}
    recommended_dept = dept_map.get(category.lower(), "General Medicine")

    quality_ok, q_status, q_msg = check_image_quality(content, category)
    if not quality_ok:
        summary_text = (
            "ചിത്രത്തിന്റെ വ്യക്തത കുറവാണ് അല്ലെങ്കിൽ വെളിച്ചം ശരിയല്ല. ദയവായി വീണ്ടും ഫോട്ടോ എടുക്കുക."
            if (lang_is_ml and q_status == "retake")
            else q_msg
        )
        return {
            "status": q_status,
            "quality_ok": False,
            "category": category,
            "summary": summary_text,
            "observations": [q_msg],
            "recommended_department": recommended_dept,
            "ml_screening": None,
            "disclaimer": "Experimental preliminary screening only. Not a medical diagnosis. Doctor verification is required.",
        }

    gate_b = None
    if GEMINI_API_KEY:
        try:
            gate_prompt = f"""
You are a strict medical image validator for Aleena Care.
User selected category: {category}

Carefully inspect the image for:
- Is it a real close-up photo of a human body part OR a valid medical scan (X-Ray, MRI, CT)?
- Does it contain MULTIPLE sub-images, a grid, a collage, text labels, arrows, or infographic design?
- Does it match the selected category ({category})? (If category is "Auto", set matches_category to true.)

Return ONLY a valid JSON object (no markdown):
{{
  "is_valid_medical_image": true/false,
  "is_collage": true/false,
  "matches_category": true/false,
  "is_skin_lesion_like": true/false,
  "rejection_reason": "short reason if rejected, else empty string"
}}
"""
            gate_model = genai.GenerativeModel(
                model_name=GEMINI_MODEL,
                generation_config={"response_mime_type": "application/json", "temperature": 0.0},
            )
            gate_resp = gate_model.generate_content([gate_prompt, {"mime_type": content_type, "data": content}])
            gate_b = json.loads(gate_resp.text.strip())
        except Exception as e:
            print(f"Gate B check failed: {e}")

    if gate_b is None:
        return {
            "status": "inconclusive",
            "quality_ok": True,
            "category": category,
            "summary": (
                "ഈ ചിത്രം ശരിയായി പരിശോധിക്കാൻ ഇപ്പോൾ സാധിക്കുന്നില്ല. ദയവായി കുറച്ചുകഴിഞ്ഞ് വീണ്ടും ശ്രമിക്കുക അല്ലെങ്കിൽ ഡോക്ടറെ സമീപിക്കുക."
                if lang_is_ml
                else "Unable to verify this image reliably right now. Please try again or consult a doctor."
            ),
            "observations": ["Image validation gate was unavailable; ML classification withheld for safety."],
            "recommended_department": recommended_dept,
            "ml_screening": None,
            "disclaimer": "Experimental preliminary screening only. Not a medical diagnosis. Doctor verification is required.",
        }

    if not gate_b.get("is_valid_medical_image", True) or gate_b.get("is_collage", False):
        reason = gate_b.get("rejection_reason") or (
            "Multiple images/collage detected. Please upload a single close-up photo of one affected area."
            if gate_b.get("is_collage", False)
            else "This does not appear to be a valid medical photo. Please upload a clear photo of the affected area."
        )
        return {
            "status": "invalid",
            "quality_ok": True,
            "category": category,
            "summary": (
                "ഇത് ഒന്നിലധികം ചിത്രങ്ങൾ ചേർത്ത collage അല്ലെങ്കിൽ അസാധുവായ ചിത്രമാണ്. ദയവായി ഒരു ഭാഗത്തിന്റെ വ്യക്തമായ ഫോട്ടോ മാത്രം upload ചെയ്യുക."
                if lang_is_ml
                else reason
            ),
            "observations": [reason],
            "recommended_department": recommended_dept,
            "ml_screening": None,
            "disclaimer": "Experimental preliminary screening only. Not a medical diagnosis. Doctor verification is required.",
        }

    if category.lower() != "auto" and not gate_b.get("matches_category", True):
        reason = gate_b.get("rejection_reason") or f"Image does not match the selected '{category}' category."
        return {
            "status": "unsupported",
            "quality_ok": True,
            "category": category,
            "summary": (
                f"ഈ ചിത്രം തിരഞ്ഞെടുത്ത '{category}' വിഭാഗവുമായി പൊരുത്തപ്പെടുന്നില്ല. ദയവായി ശരിയായ വിഭാഗം തിരഞ്ഞെടുക്കുക."
                if lang_is_ml
                else reason
            ),
            "observations": [reason],
            "recommended_department": recommended_dept,
            "ml_screening": None,
            "disclaimer": "Experimental preliminary screening only. Not a medical diagnosis. Doctor verification is required.",
        }

    ml_result = None
    is_supported_lesion = bool(gate_b.get("is_skin_lesion_like", True))
    if category.lower() == "skin" and is_supported_lesion:
        try:
            ml_result = predict_skin_lesion(content)
        except Exception as e:
            print(f"EfficientNetB0 prediction skipped: {e}")

    if category.lower() == "skin" and not is_supported_lesion:
        final_status = "unsupported"
    elif ml_result is not None and ml_result["confidence"] < 55.0:
        final_status = "inconclusive"
    else:
        final_status = "ok"

    if not GEMINI_API_KEY:
        return {
            "status": final_status,
            "quality_ok": True,
            "category": category,
            "summary": (
                f"Preliminary AI screening completed ({ml_result['predicted_label']}, {ml_result['confidence']}% score). Not a diagnosis; consult a Dermatologist."
                if ml_result
                else "Unable to classify reliably with the current model. Please consult a specialist."
            ),
            "observations": (
                [f"Top ML match: {ml_result['predicted_class']} - {ml_result['predicted_label']} ({ml_result['confidence']}%)"]
                if ml_result
                else ["Unsupported or inconclusive image for current 7-class model."]
            ),
            "recommended_department": recommended_dept,
            "ml_screening": ml_result if final_status == "ok" else None,
            "disclaimer": "Experimental preliminary screening only. Not a medical diagnosis. Doctor verification is required.",
        }

    ml_context = ""
    if ml_result is not None and final_status == "ok":
        ml_context = f"""
Auxiliary ML Model Output (HAM10000 EfficientNetB0 - preliminary signal only, NOT a diagnosis):
- Top predicted pattern: {ml_result['predicted_class']} ({ml_result['predicted_label']}) at {ml_result['confidence']}% model score
- Priority flag: {ml_result['risk_flag']}
"""
    elif final_status == "unsupported":
        ml_context = "\nNote: The specialized 7-class skin lesion model was withheld because this may be an unsupported condition. Describe visible features only and advise seeing a Dermatologist.\n"
    elif final_status == "inconclusive":
        ml_context = "\nNote: The ML model confidence was too low for a reliable match. Explain clearly that the result is inconclusive and advise doctor review.\n"

    system_prompt = f"""
You are a preliminary visual screening assistant for the Aleena Care app.
Category selected by user: {category}
Respond in: {lang_name}
Screening status: {final_status}
{ml_context}

SMART DEPARTMENT ROUTING RULES:
- Bone/joint/wrist/knee/spine/fracture X-Ray or MRI -> "Orthopedics"
- Chest X-Ray / lung scan -> "Pulmonology"
- Brain/head MRI or CT / nerve scan -> "Neurology"
- Abdomen/liver/kidney CT or scan -> "Gastroenterology" or "Nephrology"
- Heart/ECG/cardiac -> "Cardiology"
- Skin lesion/rash -> "Dermatology"
- Teeth/gums -> "Dental"
- Eye -> "Ophthalmology"

STRICT SAFETY RULES:
1. Identify the exact "modality" and "body_region".
2. Describe ONLY visible, objective observations.
3. NEVER diagnose cancer, infection, cavities, or any disease. Always state doctor verification is required.
4. Keep "summary" concise (2-3 simple sentences) for Text-to-Speech.

Respond ONLY with a valid JSON object (no markdown, no backticks):
{{
  "status": "{final_status}",
  "quality_ok": true,
  "category": "{category}",
  "modality": "Detected modality (e.g., X-Ray, MRI, CT Scan, Skin Photo, Dental, Eye)",
  "body_region": "Detected body region (e.g., Wrist, Chest, Brain, Hand, Tooth)",
  "summary": "Brief spoken-friendly visual observation in {lang_name}",
  "observations": [
    "Visible observation 1",
    "Visible observation 2"
  ],
  "recommended_department": "Exact matching specialty from the routing rules above",
  "disclaimer": "Experimental preliminary screening only. Not a medical diagnosis. Doctor verification is required."
}}
"""

    try:
        model = genai.GenerativeModel(
            model_name=GEMINI_MODEL,
            generation_config={"response_mime_type": "application/json", "temperature": 0.2},
        )
        response = model.generate_content([system_prompt, {"mime_type": content_type, "data": content}])
        result = json.loads(response.text.strip())
        result["status"] = final_status
        result["ml_screening"] = ml_result if final_status == "ok" else None
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image screening failed: {str(e)}")


@router.post("/vision-questions")
async def vision_questions(
    file: UploadFile = File(...),
    category: str = Form("Skin"),
    language: str = Form("ml"),
):
    """Step 1: Validate image, detect modality/body region, and generate adaptive follow-up questions."""
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty image uploaded.")
    content_type = (file.content_type or "image/jpeg").lower()
    if not content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid JPG or PNG image.")

    lang_is_ml = language.lower().startswith("ml")
    lang_name = "Malayalam" if lang_is_ml else "English"

    quality_ok, q_status, q_msg = check_image_quality(content, category)
    if not quality_ok:
        return {
            "status": q_status,
            "quality_ok": False,
            "message": (
                "ചിത്രത്തിന്റെ വ്യക്തത കുറവാണ് അല്ലെങ്കിൽ വെളിച്ചം ശരിയല്ല. ദയവായി വീണ്ടും ഫോട്ടോ എടുക്കുക."
                if (lang_is_ml and q_status == "retake")
                else q_msg
            ),
            "questions": [],
        }

    if not GEMINI_API_KEY:
        fallback_qs = (
            [
                {"id": "duration", "question": "എത്ര ദിവസമായി ഈ പ്രശ്നം ശ്രദ്ധയിൽപ്പെട്ടിട്ട്?", "options": ["1-3 ദിവസം", "4-7 ദിവസം", "1 ആഴ്ചയിൽ കൂടുതൽ"]},
                {"id": "pain", "question": "വേദനയോ നീർവീക്കമോ ഉണ്ടോ?", "options": ["ഉണ്ട്", "ഇല്ല", "ഉറപ്പില്ല"]},
                {"id": "injury", "question": "അടുത്തിടെ വീഴ്ചയോ പരിക്കോ ഉണ്ടായിട്ടുണ്ടോ?", "options": ["ഉണ്ട്", "ഇല്ല", "ഉറപ്പില്ല"]},
            ]
            if lang_is_ml
            else [
                {"id": "duration", "question": "How long have you noticed this issue?", "options": ["1-3 days", "4-7 days", "More than 1 week"]},
                {"id": "pain", "question": "Do you have pain or swelling?", "options": ["Yes", "No", "Not sure"]},
                {"id": "injury", "question": "Was there any recent injury or fall?", "options": ["Yes", "No", "Not sure"]},
            ]
        )
        return {
            "status": "ok",
            "quality_ok": True,
            "visual_preview": "Preliminary visual check ready.",
            "questions": fallback_qs,
        }

    prompt = f"""
You are an adaptive clinical intake assistant for Aleena Care.
User selected category: {category}
Language: {lang_name}

Inspect the image and:
1. Check if it is a valid single medical photo or medical scan (Skin photo, Dental photo, Eye photo, X-Ray, MRI, or CT scan). Reject memes, cars, unrelated objects, or multi-image collages.
2. Identify the likely modality (e.g., Skin Photo, X-Ray, MRI, CT Scan, Dental Photo, Eye Photo) and body region (e.g., Wrist, Chest, Brain, Knee, Forearm).
3. Generate 3 to 4 concise, relevant follow-up symptom questions tailored to what you see.

Return ONLY valid JSON (no markdown):
{{
  "status": "ok" or "invalid",
  "modality": "Skin Photo / X-Ray / MRI / CT Scan / Dental / Eye",
  "body_region": "e.g., Wrist / Chest / Brain / Face / Hand",
  "message": "Short reason if invalid, else brief 1-sentence visual observation in {lang_name}",
  "questions": [
    {{
      "id": "q1",
      "question": "Short question in {lang_name}",
      "options": ["Option 1", "Option 2", "Option 3"]
    }}
  ]
}}
"""
    try:
        model = genai.GenerativeModel(
            model_name=GEMINI_MODEL,
            generation_config={"response_mime_type": "application/json", "temperature": 0.2},
        )
        resp = model.generate_content([prompt, {"mime_type": content_type, "data": content}])
        data = json.loads(resp.text.strip())
        data["quality_ok"] = data.get("status") == "ok"
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Question generation failed: {str(e)}")


@router.post("/vision-analyze")
async def vision_analyze(
    file: UploadFile = File(...),
    category: str = Form("Skin"),
    language: str = Form("ml"),
    symptoms_json: str = Form("{}"),
    age: str = Form(""),
    history: str = Form(""),
):
    """Step 2: Structured multimodal screening for Skin, Dental, Eye, X-Ray, MRI, and CT scans."""
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty image uploaded.")
    content_type = (file.content_type or "image/jpeg").lower()
    lang_is_ml = language.lower().startswith("ml")
    lang_name = "Malayalam" if lang_is_ml else "English"

    cat_l = category.lower()
    ml_result = None
    ml_context = ""

    if cat_l == "skin":
        try:
            ml_result = predict_skin_lesion(content)
            if ml_result and ml_result.get("confidence", 0) >= 55.0:
                ml_context = (
                    f"\nAuxiliary HAM10000 EfficientNetB0 pattern: {ml_result['predicted_label']} "
                    f"({ml_result['predicted_class']}), model score {ml_result['confidence']}% "
                    f"(preliminary signal only, not a confirmed probability).\n"
                )
        except Exception as e:
            print(f"Skin ML signal skipped: {e}")

    elif cat_l in {"x-ray", "xray", "auto"}:
        try:
            mura_res = predict_mura_xray(content)
            if mura_res:
                ml_result = mura_res
                ml_context = (
                    f"\nAuxiliary MURA DenseNet121 musculoskeletal X-Ray signal: "
                    f"{mura_res['predicted_label']} (model score {mura_res['abnormality_score']}% — "
                    f"preliminary screening only, requires radiologist verification).\n"
                )
        except Exception as e:
            print(f"MURA ML signal skipped: {e}")

    prompt = f"""
You are a cautious multimodal clinical screening and radiology intake assistant for Aleena Care.
User selected category: {category}
Respond in: {lang_name}
Patient Age: {age or "Not provided"}
Reported Medical History: {history or "Not provided"}
Reported Symptoms / Answers: {symptoms_json}
{ml_context}

SMART DEPARTMENT ROUTING RULES:
- Bone/joint/shoulder/wrist/knee/spine/fracture X-Ray or MRI -> "Orthopedics"
- Chest X-Ray / lung scan -> "Pulmonology"
- Brain/head MRI or CT / nerve scan -> "Neurology"
- Abdomen/liver/kidney CT or scan -> "Gastroenterology" or "Nephrology"
- Heart/ECG/cardiac -> "Cardiology"
- Skin lesion/rash -> "Dermatology"
- Teeth/gums -> "Dental"
- Eye -> "Ophthalmology"
- Use "General Medicine" ONLY when no specific region/specialty fits.

STRICT SAFETY RULES:
1. Identify the exact "modality" (X-Ray / MRI / CT Scan / Skin Photo / Dental / Eye) and "body_region".
2. For partial views (e.g., shoulder X-Ray showing partial chest), explicitly append "(Limited assessment)" to "body_region" and never treat it as a complete diagnostic chest X-Ray.
3. List visible "anatomical_structures" (e.g., Shoulder joint, Clavicle, Upper humerus, Ribs, Partial lung field).
4. Specifically inspect for and report any visible radiopaque/metallic objects (plates, screws, implants, external artifacts), noting that image alone cannot confirm whether they are surgical hardware or external artifacts.
5. Provide a structured "clinical_assessment" list (e.g., Fracture, Joint dislocation, Joint degeneration, Surgical hardware) with status "Not verified" or "Needs review" — never claim "Normal" or "Confirmed".
6. Combine visible findings with reported symptoms to suggest 2-3 POSSIBLE conditions with supporting evidence.
7. Highlight any red flags requiring urgent medical care.
8. Keep "summary" clear (2-4 sentences) for Text-to-Speech.

Return ONLY valid JSON (no markdown):
{{
  "status": "ok",
  "category": "{category}",
  "modality": "Detected modality",
  "body_region": "Detected body region",
  "summary": "Clear spoken-friendly summary in {lang_name}",
  "anatomical_structures": ["Structure 1", "Structure 2"],
  "visual_findings": [
    "Detailed anatomical/visual observation 1",
    "Detailed anatomical/visual observation 2",
    "Detailed anatomical/visual observation 3"
  ],
  "clinical_assessment": [
    {{"item": "Fracture", "status": "Not verified"}},
    {{"item": "Joint dislocation", "status": "Not verified"}},
    {{"item": "Surgical hardware / Metallic artifact", "status": "Not verified"}}
  ],
  "possible_conditions": [
    {{
      "name": "Possible condition name",
      "supporting_evidence": "Why it is considered based on visible image + symptoms"
    }}
  ],
  "urgency": "routine" or "priority" or "urgent",
  "red_flags": ["Any urgent warning sign if present, else empty list"],
  "recommended_department": "Exact matching specialty from the routing rules above",
  "disclaimer": "Preliminary multimodal AI screening only. Not a medical diagnosis. Specialist verification is required."
}}
"""
    try:
        model = genai.GenerativeModel(
            model_name=GEMINI_MODEL,
            generation_config={"response_mime_type": "application/json", "temperature": 0.2},
        )
        resp = model.generate_content([prompt, {"mime_type": content_type, "data": content}])
        result = json.loads(resp.text.strip())
        result["ml_screening"] = ml_result
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Multimodal screening failed: {str(e)}")
