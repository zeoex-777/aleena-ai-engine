import re
from typing import Dict, Any, Optional, Tuple


# Expected standard units for common tests (used to detect wrong AI-extracted units)
EXPECTED_UNITS = {
    "blood pressure": "mmHg",
    "bp": "mmHg",
    "pulse": "bpm",
    "pulse rate": "bpm",
    "heart rate": "bpm",
    "haemoglobin": "g/dL",
    "hemoglobin": "g/dL",
    "hb": "g/dL",
    "rbs": "mg/dL",
    "random blood sugar": "mg/dL",
    "fbs": "mg/dL",
    "fasting blood sugar": "mg/dL",
    "hba1c": "%",
    "creatinine": "mg/dL",
    "serum creatinine": "mg/dL",
}

# Common OCR/AI unit mistakes to auto-correct safely
UNIT_CORRECTIONS = {
    "blood pressure": {"rr/min": "mmHg", "rr": "mmHg", "mm": "mmHg"},
    "bp": {"rr/min": "mmHg", "rr": "mmHg"},
    "pulse": {"pulse/min": "bpm", "min": "bpm", "beats/min": "bpm", "/min": "bpm"},
    "pulse rate": {"pulse/min": "bpm", "min": "bpm", "beats/min": "bpm", "/min": "bpm"},
    "heart rate": {"pulse/min": "bpm", "min": "bpm", "beats/min": "bpm", "/min": "bpm"},
}

# Illustrative adult resting benchmarks (applied only when report omits ref range AND unit is valid)
ADULT_BENCHMARKS = {
    "pulse": (60.0, 100.0, "bpm"),
    "pulse rate": (60.0, 100.0, "bpm"),
    "heart rate": (60.0, 100.0, "bpm"),
    "haemoglobin": (12.0, 17.5, "g/dL"),  # Broad adult range when sex isn't specified
    "hemoglobin": (12.0, 17.5, "g/dL"),
    "hb": (12.0, 17.5, "g/dL"),
}


def _normalize_key(name: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", (name or "").lower()).strip()


def _parse_bp(value_str: str) -> Optional[Tuple[int, int]]:
    match = re.match(r"^\s*(\d{2,3})\s*/\s*(\d{2,3})\s*$", str(value_str))
    if match:
        return int(match.group(1)), int(match.group(2))
    return None


def _parse_float(value_str: str) -> Optional[float]:
    match = re.search(r"(\d+(?:\.\d+)?)", str(value_str))
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def _parse_ref_range(ref_str: str) -> Optional[Tuple[float, float]]:
    match = re.search(r"(\d+(?:\.\d+)?)\s*[-–to]+\s*(\d+(?:\.\d+)?)", str(ref_str), re.IGNORECASE)
    if match:
        try:
            return float(match.group(1)), float(match.group(2))
        except ValueError:
            return None
    return None


def normalize_unit(test_name: str, raw_unit: str) -> Tuple[str, bool]:
    """
    Returns (normalized_unit, unit_was_corrected).
    Never invents a unit if the report didn't provide one.
    """
    key = _normalize_key(test_name)
    unit = (raw_unit or "").strip()

    if not unit or unit.lower() in {"not specified", "unit unavailable", "none", "n/a", "-"}:
        return "Unit unavailable", False

    unit_lower = unit.lower()
    if key in UNIT_CORRECTIONS and unit_lower in UNIT_CORRECTIONS[key]:
        return UNIT_CORRECTIONS[key][unit_lower], True

    return unit, False


def evaluate_parameter(
    param: Dict[str, Any],
    patient_age: Optional[int] = None,
    patient_sex: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Deterministic validation for a single extracted parameter.
    Adds:
      - verified unit (or 'Unit unavailable')
      - status: Normal | Above reference | Below reference | Needs Verification
      - deviation_text: exact numeric difference from benchmark/reference
      - unit_warning: true if AI unit looked wrong and was corrected
    """
    name = param.get("name", "")
    value = str(param.get("value", "")).strip()
    raw_unit = str(param.get("unit", "")).strip()
    ref_range = str(param.get("reference_range", "")).strip()
    key = _normalize_key(name)

    unit, unit_corrected = normalize_unit(name, raw_unit)
    deviation_text = ""
    status = "Needs Verification"
    benchmark_used = ref_range if ref_range and ref_range.lower() not in {"not specified", "reference range unavailable"} else "Reference range unavailable"

    is_adult = patient_age is None or patient_age >= 18

    # 1. Blood Pressure (e.g., 138/88 mmHg)
    if key in {"blood pressure", "bp"}:
        bp_vals = _parse_bp(value)
        if bp_vals and unit != "Unit unavailable":
            sys_val, dia_val = bp_vals
            if is_adult:
                sys_diff = sys_val - 120
                dia_diff = dia_val - 80
                benchmark_used = "Adult benchmark: 120/80 mmHg"
                parts = []
                if sys_diff != 0:
                    parts.append(f"Systolic {sys_diff:+d} mmHg")
                if dia_diff != 0:
                    parts.append(f"Diastolic {dia_diff:+d} mmHg")
                deviation_text = " · ".join(parts) if parts else "At benchmark"

                if sys_val > 120 or dia_val > 80:
                    status = "Above reference"
                elif sys_val < 90 or dia_val < 60:
                    status = "Below reference"
                else:
                    status = "Normal"
        param["unit"] = unit
        param["reference_range"] = benchmark_used
        param["status"] = status
        param["deviation"] = deviation_text
        param["unit_corrected"] = unit_corrected
        return param

    # 2. If unit is missing, do NOT classify
    if unit == "Unit unavailable":
        param["unit"] = "Unit unavailable"
        param["reference_range"] = benchmark_used
        param["status"] = "Needs Verification"
        param["deviation"] = ""
        param["unit_corrected"] = False
        return param

    # 3. Numerical comparison using report's own reference range first
    num_val = _parse_float(value)
    parsed_ref = _parse_ref_range(benchmark_used)

    if num_val is not None and parsed_ref is not None:
        low, high = parsed_ref
        if num_val > high:
            status = "Above reference"
            deviation_text = f"+{num_val - high:.1f} {unit} above upper limit"
        elif num_val < low:
            status = "Below reference"
            deviation_text = f"-{low - num_val:.1f} {unit} below lower limit"
        else:
            status = "Normal"
            deviation_text = "Within report range"

    # 4. Fallback adult benchmark ONLY for safe vitals/Hb when report omitted ref range
    elif num_val is not None and is_adult and key in ADULT_BENCHMARKS:
        low, high, bench_unit = ADULT_BENCHMARKS[key]
        if unit.lower() == bench_unit.lower():
            # Optional sex refinement for adult Haemoglobin
            if key in {"haemoglobin", "hemoglobin", "hb"} and patient_sex:
                sex_l = patient_sex.lower()
                if sex_l.startswith("m"):
                    low, high = 13.5, 17.5
                elif sex_l.startswith("f"):
                    low, high = 12.0, 15.5
            benchmark_used = f"Adult benchmark: {low:g}–{high:g} {bench_unit}"
            if num_val > high:
                status = "Above reference"
                deviation_text = f"+{num_val - high:.1f} {unit} above upper limit"
            elif num_val < low:
                status = "Below reference"
                deviation_text = f"-{low - num_val:.1f} {unit} below lower limit"
            else:
                status = "Normal"
                deviation_text = "Within typical adult range"

    param["unit"] = unit
    param["reference_range"] = benchmark_used
    param["status"] = status
    param["deviation"] = deviation_text
    param["unit_corrected"] = unit_corrected
    return param


def apply_clinical_rules(
    result: Dict[str, Any],
    patient_age: Optional[int] = None,
    patient_sex: Optional[str] = None,
) -> Dict[str, Any]:
    """Apply deterministic validation to all extracted parameters."""
    params = result.get("parameters", [])
    if isinstance(params, list):
        result["parameters"] = [
            evaluate_parameter(p, patient_age=patient_age, patient_sex=patient_sex)
            for p in params
            if isinstance(p, dict)
        ]

    if patient_age is not None:
        result["patient_age"] = patient_age
        result["analysis_profile"] = f"Age: {patient_age} years" + (
            f" · {patient_sex}" if patient_sex else ""
        )
    else:
        result["analysis_profile"] = "General profile (age not provided)"

    return result
