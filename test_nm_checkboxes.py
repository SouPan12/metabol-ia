"""
test_nm_checkboxes.py — Verify "Not measured" checkbox enhancement.

Simulates run_analysis() by calling predict_patient() with NM fields
set to None, then manually applying the same augmentation logic that
run_analysis() uses. This lets us test without a live Gradio session.

Test: Fasting_Insulin, Microbiome_Score, HRV_ms, Sleep_Hours,
      CGM_Time_in_Range_pct all checked as "Not measured".
"""
import sys, io, warnings
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

from predict import predict_patient
from app import (
    _NM_FEATURE_COUNTS, _ALL_MISSING_LABELS,
    _completeness_badge, _phenotype_card, _AREA_DEPS,
)

SEP  = "=" * 65
SEP2 = "-" * 65

all_pass = True

def check(label, cond, detail=""):
    global all_pass
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {label}" + (f"  ({detail})" if detail else ""))
    if not cond:
        all_pass = False
    return cond

# ── Patient: prediabetic base, with 5 NM fields ──────────────────
NM_FLAGS = {
    "nm_waist_circ":        False,
    "nm_fasting_insulin":   True,   # NM
    "nm_hscrp":             False,
    "nm_sleep_hours":       True,   # NM
    "nm_physical_activity": False,
    "nm_fast_food":         False,
    "nm_microbiome_score":  True,   # NM
    "nm_hrv_ms":            True,   # NM
    "nm_cgm_tir":           True,   # NM
    "nm_adi_score":         False,
}

# Map NM flags to field names (strip "nm_" prefix and map to raw key)
_NM_NAME_MAP = {
    "nm_waist_circ":        "WaistCirc",
    "nm_fasting_insulin":   "Fasting_Insulin",
    "nm_hscrp":             "hsCRP",
    "nm_sleep_hours":       "Sleep_Hours",
    "nm_physical_activity": "Physical_Activity_Mins",
    "nm_fast_food":         "Fast_Food_Meals_Per_Week",
    "nm_microbiome_score":  "Microbiome_Score",
    "nm_hrv_ms":            "HRV_ms",
    "nm_cgm_tir":           "CGM_Time_in_Range_pct",
    "nm_adi_score":         "ADI_Score",
}

nm_map = {_NM_NAME_MAP[k]: v for k, v in NM_FLAGS.items()}
ticked = [f for f, ticked in nm_map.items() if ticked]
print(f"Ticked NM fields: {ticked}")

raw = {
    "Age": 49, "Gender": "Male", "FamilyHistory": "Yes",
    "Smoking": "Recent Quitter", "Race": "White",
    "BMI": 29.8, "WaistCirc": 98,
    "HbA1c": 6.2, "Fasting_Glucose": 112,
    "Fasting_Insulin": None,         # NM
    "HDL": 40, "Triglycerides": 185,
    "hsCRP": 1.9,
    "Sleep_Hours": None,             # NM
    "Physical_Activity_Mins": 100,
    "Fast_Food_Meals_Per_Week": 3,
    "Microbiome_Score": None,        # NM
    "HRV_ms": None,                  # NM
    "CGM_Time_in_Range_pct": None,   # NM
    "ADI_Score": 35,
}

# ── Step 1: call predict_patient (no crash) ───────────────────────
print(SEP)
print("  STEP 1 — predict_patient() with NM fields = None")
print(SEP2)

result = predict_patient(raw)
check("No crash on predict_patient()", True)
check("Path predicted successfully", result["primary_path"] in {
    "Metformin + Low-Carb Nutrition",
    "Precision Nutrition + Behavioral Coaching",
    "GLP-1 Therapy + Intensive Lifestyle",
    "Lifestyle & Sleep Coaching Only",
}, result["primary_path"])
check("NaN-free feature DataFrame", not result["_df"].isnull().any().any())
print(f"  Path: {result['primary_path']}  ({result['confidence']:.1f}%)")

# ── Step 2: missing_vitals from predict.py ────────────────────────
print()
print(SEP)
print("  STEP 2 — missing_vitals (set by predict.py _sanitise)")
print(SEP2)

mv = set(result["data_completeness"]["missing_vitals"])
check("Fasting_Insulin in missing_vitals",   "Fasting_Insulin" in mv)
check("Sleep_Hours in missing_vitals",       "Sleep_Hours"     in mv)
check("Microbiome_Score in missing_vitals",  "Microbiome_Score" in mv)
check("HRV_ms in missing_vitals",            "HRV_ms"          in mv)
# CGM is not in _PHENOTYPE_FIELDS, so it won't be in missing_vitals
check("CGM_Time_in_Range_pct NOT in missing_vitals (not a phenotype field)",
      "CGM_Time_in_Range_pct" not in mv)
print(f"  missing_vitals: {sorted(mv)}")

# ── Step 3: augment data_completeness (same logic as run_analysis) ─
print()
print(SEP)
print("  STEP 3 — completeness augmentation (run_analysis logic)")
print(SEP2)

nm_missing = [f for f, t in nm_map.items() if t]
nm_feat_cost = sum(_NM_FEATURE_COUNTS[f] for f in nm_missing)

dc = result["data_completeness"]
dc["provided_features"] = max(0, dc["provided_features"] - nm_feat_cost)
dc["missing_fields"]    = dc["missing_fields"] + nm_missing
dc["is_partial"]        = dc["is_partial"] or bool(nm_missing)

# NM ticked: Fasting_Insulin(1) + Sleep_Hours(1) + Microbiome(1) + HRV(1) + CGM(1) = 5
# provided = 29 - 5 = 24
check("nm_feat_cost = 5",
      nm_feat_cost == 5, str(nm_feat_cost))
check("provided_features = 24",
      dc["provided_features"] == 24, str(dc["provided_features"]))
check("is_partial = True", dc["is_partial"])
check("All 5 NM fields in missing_fields",
      all(f in dc["missing_fields"] for f in nm_missing),
      str(dc["missing_fields"]))
print(f"  provided: {dc['provided_features']}/{dc['total_features']}")
print(f"  missing_fields: {dc['missing_fields']}")

# ── Step 4: badge renders and contains warning ─────────────────────
print()
print(SEP)
print("  STEP 4 — completeness badge content")
print(SEP2)

badge = _completeness_badge(dc)
check("Badge renders (non-empty)", len(badge) > 50)
check("Badge contains warning marker (9888 = warning sign)",
      "9888" in badge or "Partial" in badge)
check("Badge shows 24/29", "24/29" in badge, badge[:200])
check("Badge mentions Fasting Insulin",
      "Fasting Insulin" in badge)
check("Badge mentions Sleep Duration",
      "Sleep Duration" in badge)
check("Badge mentions Microbiome",
      "Microbiome" in badge)
check("Badge mentions Heart Rate Variability",
      "Heart Rate Variability" in badge)
check("Badge mentions CGM Time in Range",
      "CGM Time in Range" in badge)

# ── Step 5: Digital Phenotype shows only areas with real data ─────
print()
print(SEP)
print("  STEP 5 — Digital Phenotype visible / hidden areas")
print(SEP2)

visible = [a for a, deps in _AREA_DEPS.items()
           if not any(d in mv for d in deps)]
hidden  = [a for a, deps in _AREA_DEPS.items()
           if any(d in mv for d in deps)]

check("Blood Sugar visible (HbA1c + Glucose both real)",
      "Blood Sugar" in visible)
check("Inflammation visible (hsCRP real)",
      "Inflammation" in visible)
check("Physical Activity visible (PA real)",
      "Physical Activity" in visible)
check("Insulin Sensitivity HIDDEN (Fasting_Insulin NM)",
      "Insulin Sensitivity" in hidden)
check("Sleep Quality HIDDEN (Sleep_Hours NM)",
      "Sleep Quality" in hidden)
check("Gut Health HIDDEN (Microbiome_Score NM)",
      "Gut Health" in hidden)
check("Stress / HRV HIDDEN (HRV_ms NM)",
      "Stress / HRV" in hidden)
check("Exactly 3 visible areas (< 4 → incomplete note expected)",
      len(visible) == 3, str(visible))
print(f"  Visible: {visible}")
print(f"  Hidden : {hidden}")

# Phenotype card renders and has incomplete note (< 4 areas)
card = _phenotype_card(result)
check("Phenotype card renders without crash", len(card) > 100)
check("'Add more measurements' note present (< 4 areas)",
      "Add more measurements" in card)
check("Card does NOT mention 'Insulin Sensitivity'",
      "Insulin Sensitivity" not in card)
check("Card does NOT mention 'Sleep Quality'",
      "Sleep Quality" not in card)
check("Card contains 'Blood Sugar'",
      "Blood Sugar" in card)
check("Card contains 'Inflammation'",
      "Inflammation" in card)

# ── Final ─────────────────────────────────────────────────────────
print()
print(SEP)
if all_pass:
    print("  ALL TESTS PASSED")
else:
    print("  SOME TESTS FAILED -- see details above")
print(SEP)
