import base64
import gc
import io
import json
import os
import re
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
SPINE_MODEL_PATH = os.getenv("SPINE_MODEL_PATH", os.path.join("models", "aleena_spine_densenet121.keras"))
CHEST_MODEL_PATH = os.getenv("CHEST_MODEL_PATH", os.path.join("models", "aleena_chest_densenet121.keras"))
HF_REPO_ID = os.getenv("HF_REPO_ID", "")
HF_TOKEN = os.getenv("HF_TOKEN", None)

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

MASTER_DEPARTMENTS = {
    "general_medicine": "General Medicine",
    "orthopedics": "Orthopedics",
    "neurology": "Neurology",
    "neurosurgery": "Neurosurgery",
    "cardiology": "Cardiology",
    "pulmonology": "Pulmonology",
    "dermatology": "Dermatology",
    "dentistry": "Dentistry",
    "ophthalmology": "Ophthalmology",
    "ent": "ENT",
    "gastroenterology": "Gastroenterology",
    "nephrology": "Nephrology",
    "urology": "Urology",
    "endocrinology": "Endocrinology",
    "hematology": "Hematology",
    "oncology": "Oncology",
    "radiology": "Radiology",
    "pediatrics": "Pediatrics",
    "gynecology": "Gynecology",
    "general_surgery": "General Surgery",
    "emergency_medicine": "Emergency Medicine",
    "oral_maxillofacial_surgery": "Oral & Maxillofacial Surgery",
}

MURA_SUPPORTED_REGIONS = [
    "wrist", "forearm", "elbow", "shoulder", "hand", "finger", "humerus",
    "കൈത്തണ്ട", "കൈമുട്ട്", "തോൾ", "കൈ", "വിരൽ",
]

SPINE_SUPPORTED_REGIONS = [
    "spine", "spinal", "lumbar", "cervical", "thoracic", "sacral", "sacrum",
    "vertebra", "vertebral", "back", "neck", "l-spine", "c-spine", "t-spine",
    "നട്ടെല്ല്", "കഴുത്തിലെ", "മുതുക്", "നട്ടെല്ലി", "വെർട്ടിബ്ര",
]

CHEST_SUPPORTED_REGIONS = [
    "chest", "lung", "lungs", "pulmonary", "thorax", "thoracic cavity", "cxr",
    "rib", "ribs", "heart", "cardiomegaly", "pneumonia", "pleural",
    "നെഞ്ച്", "നെഞ്ചിൻ", "ശ്വാസകോശം", "ശ്വാസകോശ", "വാരിയെല്ല്",
]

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

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]+")

EMERGENCY_KEYWORDS = [
    "skull fracture", "head injury", "loss of consciousness", "unconscious",
    "fainted", "blackout", "severe headache", "vomiting", "confusion",
    "seizure", "bleeding", "brain bleed", "hemorrhage", "stroke",
    "chest pain", "shortness of breath", "difficulty breathing",
    "തലയ്ക്ക് പരിക്ക്", "ബോധക്ഷയം", "ബോധം നഷ്ട", "കടുത്ത തലവേദന",
    "ഛർദ്ദി", "അപസ്മാരം", "നെഞ്ചുവേദന", "ശ്വാസംമുട്ടൽ", "രക്തസ്രാവം",
]


def _release_tf_memory():
    """Free RAM aggressively after each inference on 512MB Render free tier."""
    if tf is not None:
        try:
            tf.keras.backend.clear_session()
        except Exception:
            pass
    gc.collect()


def _is_mura_supported_region(body_region: str) -> bool:
    r = (body_region or "").lower()
    return any(k in r for k in MURA_SUPPORTED_REGIONS)


def _is_spine_supported_region(body_region: str) -> bool:
    r = (body_region or "").lower()
    return any(k in r for k in SPINE_SUPPORTED_REGIONS)


def _is_chest_supported_region(body_region: str) -> bool:
    r = (body_region or "").lower()
    return any(k in r for k in CHEST_SUPPORTED_REGIONS)


def _map_department_id(dept_name: str) -> str:
    d = (dept_name or "").lower().strip()
    if d == "dental":
        return "dentistry"
    for dept_id, label in MASTER_DEPARTMENTS.items():
        if d == dept_id or d == label.lower() or label.lower() in d:
            return dept_id
    return "general_medicine"


def _has_devanagari(obj) -> bool:
    if isinstance(obj, str):
        return bool(DEVANAGARI_RE.search(obj))
    if isinstance(obj, list):
        return any(_has_devanagari(x) for x in obj)
    if isinstance(obj, dict):
        return any(_has_devanagari(v) for v in obj.values())
    return False


def _strip_devanagari(obj):
    if isinstance(obj, str):
        return re.sub(r"\s{2,}", " ", DEVANAGARI_RE.sub("", obj)).strip()
    if isinstance(obj, list):
        return [_strip_devanagari(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _strip_devanagari(v) for k, v in obj.items()}
    return obj


def _strict_language_rule(lang_is_ml: bool) -> str:
    if lang_is_ml:
        return (
            "STRICT LANGUAGE RULE:\n"
            "- Write ALL human-readable fields strictly in natural Malayalam script (മലയാളം).\n"
            "- NEVER use Hindi / Devanagari script.\n"
            "- Do NOT mix full English sentences. Put essential medical terms in English inside brackets only if needed.\n"
            "- Cervical Spine = കഴുത്തിലെ നട്ടെല്ല് (Cervical Spine).\n"
            "- Skull Fracture = തലയോട്ടി ഒടിവ് (Skull Fracture).\n"
            "- Loss of consciousness = ബോധക്ഷയം (Loss of consciousness).\n"
        )
    return "STRICT LANGUAGE RULE:\n- Write ALL human-readable fields strictly in clear, simple English.\n"


def _apply_emergency_override(result: dict, symptoms_json: str, lang_is_ml: bool) -> dict:
    combined_text = " ".join([
        str(symptoms_json or ""),
        str(result.get("summary", "")),
        str(result.get("body_region", "")),
        " ".join(str(x) for x in result.get("red_flags", [])),
        " ".join(str(x) for x in result.get("visual_findings", [])),
    ]).lower()

    is_head_region = any(k in combined_text for k in ["skull", "head", "brain", "തല", "തലയോട്ടി"])
    has_red_flag = any(k in combined_text for k in EMERGENCY_KEYWORDS)
    ai_urgent = str(result.get("urgency", "")).lower() in {"urgent", "emergency"}

    if (is_head_region and has_red_flag) or (has_red_flag and ai_urgent):
        result["urgency"] = "emergency"
        result["recommended_department"] = "Emergency Medicine"
        warning = (
            "തലയ്ക്ക് പരിക്കേറ്റതിനൊപ്പം അല്ലെങ്കിൽ ഗുരുതരമായ അപകടസൂചനകൾ റിപ്പോർട്ട് ചെയ്തിട്ടുണ്ട്. "
            "ഇത് അടിയന്തര വൈദ്യസഹായം ആവശ്യമായ സാഹചര്യമാണ്. ഉടൻ അടുത്തുള്ള Emergency Department-നെ സമീപിക്കുക."
            if lang_is_ml
            else "Potential emergency red flags were detected. Please seek immediate evaluation at an Emergency Department."
        )
        rf_list = result.get("red_flags", [])
        if not isinstance(rf_list, list):
            rf_list = []
        if warning not in rf_list:
            rf_list.insert(0, warning)
        result["red_flags"] = rf_list
        if "emergency" not in str(result.get("summary", "")).lower() and "അടിയന്തര" not in str(result.get("summary", "")):
            result["summary"] = warning + " " + str(result.get("summary", ""))

    return result


def _download_from_hf(filename: str, local_path: str) -> str:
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


def _load_single_model(filename: str, local_path: str):
    if tf is None:
        return None
    try:
        path = _download_from_hf(filename, local_path)
        if path and os.path.exists(path):
            return tf.keras.models.load_model(path, compile=False)
    except Exception as e:
        print(f"Model load failed for {filename}: {e}")
    return None


def check_image_quality(image_bytes: bytes, category: str = "Skin"):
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
    h = np.clip(heatmap_2d, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * h - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * h - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * h - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def generate_gradcam_base64(image_bytes: bytes, model, class_index: int) -> str:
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
    model = _load_single_model("aleena_skin_efficientnetb0.keras", MODEL_PATH)
    if model is None:
        return None
    try:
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
        gradcam = generate_gradcam_base64(image_bytes, model, pred_idx)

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
            "gradcam_base64": gradcam,
        }
    finally:
        del model
        _release_tf_memory()


def predict_mura_xray(image_bytes: bytes):
    model = _load_single_model("aleena_mura_densenet121.keras", MURA_MODEL_PATH)
    if model is None:
        return None
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((224, 224))
        arr = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, axis=0)
        prob_abnormal = float(model.predict(arr, verbose=0)[0][0])
        if prob_abnormal >= 0.55:
            status = "Abnormality Suspected"
        elif prob_abnormal >= 0.25:
            status = "Inconclusive — Specialist Review Required"
        else:
            status = "Low Model Signal — Not Confirmed Normal"
        return {
            "model_used": "DenseNet121 (MURA Musculoskeletal)",
            "predicted_label": status,
            "abnormality_score": round(prob_abnormal * 100.0, 2),
            "diagnosis_status": "Not confirmed",
        }
    finally:
        del model
        _release_tf_memory()


def predict_spine_xray(image_bytes: bytes):
    model = _load_single_model("aleena_spine_densenet121.keras", SPINE_MODEL_PATH)
    if model is None:
        return None
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((224, 224))
        arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
        prob_abnormal = float(model.predict(arr, verbose=0)[0][0])
        if prob_abnormal >= 0.55:
            status = "Spine Abnormality Suspected"
        elif prob_abnormal >= 0.25:
            status = "Inconclusive — Specialist Review Required"
        else:
            status = "Low Model Signal — Not Confirmed Normal"
        return {
            "model_used": "DenseNet121 (VinDr-SpineXR)",
            "predicted_label": status,
            "abnormality_score": round(prob_abnormal * 100.0, 2),
            "diagnosis_status": "Not confirmed",
        }
    finally:
        del model
        _release_tf_memory()


def predict_chest_xray(image_bytes: bytes):
    model = _load_single_model("aleena_chest_densenet121.keras", CHEST_MODEL_PATH)
    if model is None:
        return None
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((224, 224))
        arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
        # Note: layers.Rescaling(1.0 / 255.0) is built into the saved .keras model
        prob_abnormal = float(model.predict(arr, verbose=0)[0][0])

        # Safe clinical triage thresholds (avoid declaring "Normal" from a binary model)
        if prob_abnormal >= 0.55:
            status = "Abnormality Suspected"
        elif prob_abnormal >= 0.20:
            status = "Inconclusive — Specialist Review Required"
        else:
            status = "Low Model Signal — Not Confirmed Normal (Clinical Review Required)"

        return {
            "model_used": "DenseNet121 (NIH Chest X-Ray 14 Binary)",
            "predicted_label": status,
            "abnormality_score": round(prob_abnormal * 100.0, 2),
            "diagnosis_status": "Not confirmed",
        }
    finally:
        del model
        _release_tf_memory()


def _call_gemini_json(prompt: str, content_type: str, content: bytes, lang_is_ml: bool, temperature: float = 0.2) -> dict:
    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        generation_config={"response_mime_type": "application/json", "temperature": temperature},
    )
    resp = model.generate_content(
        [prompt, {"mime_type": content_type, "data": content}],
        request_options={"timeout": 45},
    )
    data = json.loads(resp.text.strip())
    if lang_is_ml and _has_devanagari(data):
        data = _strip_devanagari(data)
    return data


@router.post("/vision-questions")
async def vision_questions(
    file: UploadFile = File(...),
    category: str = Form("Skin"),
    language: str = Form("ml"),
):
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
            "visual_preview": "പ്രാഥമിക ചിത്രപരിശോധന തയ്യാറാണ്." if lang_is_ml else "Preliminary visual check ready.",
            "questions": fallback_qs,
        }

    prompt = f"""
You are an adaptive clinical intake assistant for Aleena Care.
User selected category: {category}
Language: {lang_name}
{_strict_language_rule(lang_is_ml)}

Inspect the image and:
1. Check if it is a valid single medical photo or medical scan (Skin photo, Dental photo, Eye photo, X-Ray, MRI, or CT scan).
2. Identify the likely modality and body region.
3. Generate 3 to 5 concise, clinically relevant follow-up symptom questions.

Return ONLY valid JSON (no markdown):
{{
  "status": "ok" or "invalid",
  "modality": "Modality name in {lang_name}",
  "body_region": "Body region in {lang_name}",
  "message": "Short reason if invalid, else brief 1-sentence visual observation in {lang_name}",
  "questions": [
    {{
      "id": "q1",
      "question": "Short question in {lang_name}",
      "options": ["Option 1 in {lang_name}", "Option 2 in {lang_name}", "Option 3 in {lang_name}"]
    }}
  ]
}}
"""
    try:
        data = _call_gemini_json(prompt, content_type, content, lang_is_ml, temperature=0.2)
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
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty image uploaded.")
    content_type = (file.content_type or "image/jpeg").lower()
    lang_is_ml = language.lower().startswith("ml")
    lang_name = "Malayalam" if lang_is_ml else "English"
    cat_l = category.lower()

    default_disclaimer = (
        "ഇത് പ്രാഥമിക AI പരിശോധന മാത്രമാണ്, വൈദ്യനിർണ്ണയമല്ല (not a medical diagnosis). ഡോക്ടറുടെ പരിശോധന നിർബന്ധമാണ്."
        if lang_is_ml
        else "Preliminary multimodal AI screening only. Not a medical diagnosis. Specialist verification is required."
    )

    prompt = f"""
You are a cautious multimodal clinical screening and radiology intake assistant for Aleena Care.
User selected category: {category}
Respond in: {lang_name}
{_strict_language_rule(lang_is_ml)}
Patient Age: {age or "Not provided"}
Reported Medical History: {history or "Not provided"}
Reported Symptoms / Answers: {symptoms_json}

CLINICAL SAFETY RULES:
- NEVER declare a chest X-ray or any scan as definitively "normal" or "clear" (e.g., never write "ശ്വാസകോശ മേഖല വ്യക്തമാണ്").
- If findings are uncertain or subtle, mark clinical status as Inconclusive / Needs Specialist Review.
- Recommend specialist radiology / pulmonology review.

SMART DEPARTMENT ROUTING RULES:
- ANY head/skull injury with severe headache, dizziness, vomiting, or loss of consciousness -> "Emergency Medicine"
- Bone/joint/shoulder/wrist/knee/spine/fracture X-Ray or MRI -> "Orthopedics"
- Chest X-Ray / lung scan -> "Pulmonology"
- Brain/head MRI or CT / nerve scan (non-emergency) -> "Neurology"
- Abdomen/liver/kidney CT or scan -> "Gastroenterology" or "Nephrology"
- Heart/ECG/cardiac -> "Cardiology"
- Skin lesion/rash -> "Dermatology"
- Teeth/gums -> "Dentistry"
- Eye -> "Ophthalmology"

Return ONLY valid JSON (no markdown):
{{
  "status": "ok",
  "category": "{category}",
  "modality": "Detected modality in {lang_name}",
  "body_region": "Detected body region in {lang_name}",
  "summary": "Clear spoken-friendly summary in {lang_name}",
  "anatomical_structures": ["Structure 1", "Structure 2"],
  "visual_findings": ["Observation 1", "Observation 2"],
  "clinical_assessment": [
    {{"item": "Item in {lang_name}", "status": "Not verified / Needs review in {lang_name}"}}
  ],
  "possible_conditions": [
    {{
      "name": "Condition name in {lang_name}",
      "supporting_evidence": "Why considered in {lang_name}"
    }}
  ],
  "urgency": "routine" or "priority" or "emergency",
  "red_flags": ["Warning sign in {lang_name} if present, else empty list"],
  "recommended_department": "Exact matching specialty from the routing rules above",
  "disclaimer": "{default_disclaimer}"
}}
"""
    try:
        # 1. Run Gemini FIRST to detect body_region (uses zero local TensorFlow RAM)
        result = _call_gemini_json(prompt, content_type, content, lang_is_ml, temperature=0.2)
        result = _apply_emergency_override(result, symptoms_json, lang_is_ml)

        # 2. Lazy-load ONLY the single matching model & immediately free RAM
        body_region_str = str(result.get("body_region", ""))
        ml_result = None

        if cat_l == "skin":
            ml_result = predict_skin_lesion(content)
            result["modelSupportStatus"] = "Supported (HAM10000 EfficientNetB0 skin model)" if ml_result else "Unsupported by trained model"
        elif cat_l in {"x-ray", "xray", "auto"}:
            if _is_chest_supported_region(body_region_str):
                ml_result = predict_chest_xray(content)
                result["modelSupportStatus"] = "Supported (NIH Chest X-Ray 14 DenseNet121 binary chest model)"
            elif _is_spine_supported_region(body_region_str):
                ml_result = predict_spine_xray(content)
                result["modelSupportStatus"] = "Supported (VinDr-SpineXR DenseNet121 spine model)"
            elif _is_mura_supported_region(body_region_str):
                ml_result = predict_mura_xray(content)
                result["modelSupportStatus"] = "Supported (MURA DenseNet121 upper-limb model)"
            else:
                result["modelSupportStatus"] = "Unsupported by trained model (Supports chest, upper-limb & spine X-rays only)"
        else:
            result["modelSupportStatus"] = "Unsupported by trained model"

        dept_id = _map_department_id(result.get("recommended_department", "General Medicine"))
        is_emergency = str(result.get("urgency", "")).lower() == "emergency"
        if is_emergency:
            dept_id = "emergency_medicine"

        result["primaryDepartmentId"] = dept_id
        result["recommended_department"] = MASTER_DEPARTMENTS[dept_id]
        result["emergencyRequired"] = is_emergency
        result["recommendationReason"] = result.get("summary", "")
        result["recommendedConsultationModes"] = (
            ["emergency_call", "ambulance", "emergency_hospital"]
            if is_emergency
            else ["chat", "video", "hospital"]
        )
        result["ml_screening"] = ml_result
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Multimodal screening failed: {str(e)}")
