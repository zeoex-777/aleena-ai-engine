import re
from typing import Dict, Any, Optional, Tuple


UNIT_CORRECTIONS = {
    "blood pressure": {"rr/min": "mmHg", "rr": "mmHg", "mm": "mmHg"},
    "bp": {"rr/min": "mmHg", "rr": "mmHg"},
    "pulse": {"pulse/min": "bpm", "min": "bpm", "beats/min": "bpm", "/min": "bpm"},
    "pulse rate": {"pulse/min": "bpm", "min": "bpm", "beats/min": "bpm", "/min": "bpm"},
    "heart rate": {"pulse/min": "bpm", "min": "bpm", "beats/min": "bpm", "/min": "bpm"},
}

# Verified adult clinical benchmarks (applied ONLY when report omits ref range AND unit matches)
ADULT_BENCHMARKS = {
    "pulse": (60.0, 100.0, "bpm"),
    "pulse rate": (60.0, 100.0, "bpm"),
    "heart rate": (60.0, 100.0, "bpm"),
    "haemoglobin": (12.0, 17.5, "g/dL"),
    "hemoglobin": (12.0, 17.5, "g/dL"),
    "hb": (12.0, 17.5, "g/dL"),
    "creatinine": (0.6, 1.3, "mg/dL"),
    "serum creatinine": (0.6, 1.3, "mg/dL"),
    "fbs": (70.0, 99.0, "mg/dL"),
    "fasting blood sugar": (70.0, 99.0, "mg/dL"),
    "rbs": (70.0, 140.0, "mg/dL"),
    "random blood sugar": (70.0, 140.0, "mg/dL"),
    "hba1c": (4.0, 5.6, "%"),
    "tsh": (0.4, 4.0, "mIU/L"),
    "total cholesterol": (125.0, 200.0, "mg/dL"),
    "ast": (10.0, 40.0, "U/L"),
    "asat": (10.0, 40.0, "U/L"),
    "sgot": (10.0, 40.0, "U/L"),
    "alt": (7.0, 56.0, "U/L"),
    "alat": (7.0, 56.0, "U/L"),
    "sgpt": (7.0, 56.0, "U/L"),
    "ggt": (9.0, 48.0, "U/L"),
    "alp": (44.0, 147.0, "U/L"),
    "bilirubin": (0.1, 1.2, "mg/dL"),
    "total bilirubin": (0.1, 1.2, "mg/dL"),
    "albumin": (3.5, 5.0, "g/dL"),
    "total protein": (6.0, 8.3, "g/dL"),
    "urea": (15.0, 40.0, "mg/dL"),
    "blood urea": (15.0, 40.0, "mg/dL"),
    "uric acid": (3.4, 7.0, "mg/dL"),
}

NAME_NORMALIZATION = {
    "asat": "AST (SGOT)",
    "alat": "ALT (SGPT)",
}


def _normalize_key(name: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", (name or "").lower()).strip()


def _parse_bp(value_str: str) -> Optional[Tuple[int, int]]:
    match = re.match(r"^\s*(\d{2,3})\s*/\s*(\d{2,3})\s*$", str(value_str))
    if match:
        return int(match.group(1)), int(match.group(2))
    return None


def _parse_float(value_str: str) -> Optional[float]:
    match = re.search(r"(\d+(?:\.\d+)?)", str(value_str).replace(",", ""))
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def _parse_ref_range(ref_str: str) -> Optional[Tuple[float, float]]:
    match = re.search(r"(\d+(?:\.\d+)?)\s*[-–to]+\s*(\d+(?:\.\d+)?)", str(ref_str).replace(",", ""), re.IGNORECASE)
    if match:
        try:
            return float(match.group(1)), float(match.group(2))
        except ValueError:
            return None
    return None


def normalize_unit(test_name: str, raw_unit: str) -> Tuple[str, bool]:
    key = _normalize_key(test_name)
    unit = (raw_unit or "").strip()

    if not unit or unit.lower() in {"not specified", "unit unavailable", "none", "n/a", "-"}:
        return "Unit unavailable", False

    unit_lower = unit.lower()
    if key in UNIT_CORRECTIONS and unit_lower in UNIT_CORRECTIONS[key]:
        return UNIT_CORRECTIONS[key][unit_lower], True

    return unit, False


def _calc_status_and_dev(num_val: float, low: float, high: float, unit: str) -> Tuple[str, str, str]:
    if num_val > high:
        diff = num_val - high
        pct = (diff / high) * 100.0 if high != 0 else 0.0
        return "High", f"{diff:.2f} {unit} above upper limit", f"{pct:.1f}% above"
    if num_val < low:
        diff = low - num_val
        pct = (diff / low) * 100.0 if low != 0 else 0.0
        return "Low", f"{diff:.2f} {unit} below lower limit", f"{pct:.1f}% below"
    return "Normal", "Within reference range", "0%"


def evaluate_parameter(
    param: Dict[str, Any],
    patient_age: Optional[int] = None,
    patient_sex: Optional[str] = None,
) -> Dict[str, Any]:
    name = param.get("name", "")
    key = _normalize_key(name)
    if key in NAME_NORMALIZATION:
        name = NAME_NORMALIZATION[key]
        param["name"] = name

    value = str(param.get("value", "")).strip()
    raw_unit = str(param.get("unit", "")).strip()
    ref_range = str(param.get("reference_range", "")).strip()

    unit, unit_corrected = normalize_unit(name, raw_unit)
    deviation_text = ""
    deviation_pct = ""
    status = "Needs Verification"
    ref_source = ""
    benchmark_used = (
        ref_range
        if ref_range and ref_range.lower() not in {"not specified", "reference range unavailable"}
        else "Reference range unavailable"
    )

    is_adult = patient_age is None or patient_age >= 18

    # 1. Blood Pressure
    if key in {"blood pressure", "bp"}:
        bp_vals = _parse_bp(value)
        if bp_vals and unit != "Unit unavailable" and is_adult:
            sys_val, dia_val = bp_vals
            sys_diff = sys_val - 120
            dia_diff = dia_val - 80
            benchmark_used = "Adult benchmark: 120/80 mmHg"
            ref_source = "Adult clinical benchmark"
            parts = []
            if sys_diff != 0:
                parts.append(f"Systolic {sys_diff:+d} mmHg")
            if dia_diff != 0:
                parts.append(f"Diastolic {dia_diff:+d} mmHg")
            deviation_text = " · ".join(parts) if parts else "At benchmark"
            if sys_val > 120 or dia_val > 80:
                status = "High"
            elif sys_val < 90 or dia_val < 60:
                status = "Low"
            else:
                status = "Normal"
        param.update({
            "unit": unit,
            "reference_range": benchmark_used,
            "status": status,
            "deviation": deviation_text,
            "deviation_percent": deviation_pct,
            "reference_source": ref_source,
            "unit_corrected": unit_corrected,
        })
        return param

    # 2. Missing unit -> do not classify
    if unit == "Unit unavailable":
        param.update({
            "unit": "Unit unavailable",
            "reference_range": benchmark_used,
            "status": "Needs Verification",
            "deviation": "",
            "deviation_percent": "",
            "reference_source": "",
            "unit_corrected": False,
        })
        return param

    # 3. Priority 1: Original report reference range
    num_val = _parse_float(value)
    parsed_ref = _parse_ref_range(benchmark_used)

    if num_val is not None and parsed_ref is not None:
        low, high = parsed_ref
        status, deviation_text, deviation_pct = _calc_status_and_dev(num_val, low, high, unit)
        ref_source = "Original report"

    # 4. Priority 2: Verified adult benchmark when report omits range & unit matches
    elif num_val is not None and is_adult and key in ADULT_BENCHMARKS:
        low, high, bench_unit = ADULT_BENCHMARKS[key]
        if unit.lower() == bench_unit.lower():
            if key in {"haemoglobin", "hemoglobin", "hb"} and patient_sex:
                sex_l = patient_sex.lower()
                if sex_l.startswith("m"):
                    low, high = 13.5, 17.5
                elif sex_l.startswith("f"):
                    low, high = 12.0, 15.5
            elif key in {"creatinine", "serum creatinine"} and patient_sex:
                sex_l = patient_sex.lower()
                if sex_l.startswith("m"):
                    low, high = 0.7, 1.3
                elif sex_l.startswith("f"):
                    low, high = 0.6, 1.1
            elif key == "uric acid" and patient_sex:
                sex_l = patient_sex.lower()
                if sex_l.startswith("m"):
                    low, high = 3.4, 7.0
                elif sex_l.startswith("f"):
                    low, high = 2.4, 6.0
            elif key == "ggt" and patient_sex:
                sex_l = patient_sex.lower()
                if sex_l.startswith("m"):
                    low, high = 10.0, 71.0
                elif sex_l.startswith("f"):
                    low, high = 6.0, 42.0

            benchmark_used = f"{low:g}–{high:g} {bench_unit}"
            status, deviation_text, deviation_pct = _calc_status_and_dev(num_val, low, high, unit)
            ref_source = "Adult clinical benchmark"

    param.update({
        "unit": unit,
        "reference_range": benchmark_used,
        "status": status,
        "deviation": deviation_text,
        "deviation_percent": deviation_pct,
        "reference_source": ref_source,
        "unit_corrected": unit_corrected,
    })
    return param


def apply_clinical_rules(
    result: Dict[str, Any],
    patient_age: Optional[int] = None,
    patient_sex: Optional[str] = None,
) -> Dict[str, Any]:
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
