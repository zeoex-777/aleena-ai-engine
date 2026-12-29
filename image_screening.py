# ── GATE B: Fail-Safe Medical / Collage / Category Check ──
    gate_b = None
    if GEMINI_API_KEY:
        try:
            gate_prompt = f"""
You are a strict medical image validator for Aleena Care.
User selected category: {category}

Carefully inspect the image for:
- Is it a real close-up photo of a human body part?
- Does it contain MULTIPLE sub-images, a grid, a collage, text labels, arrows, or infographic design?
- Does it match the selected category ({category})?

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

    # Fail-safe: If Gate B could not run, DO NOT run EfficientNetB0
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
