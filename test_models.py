"""
Sanity-check script: loads all pkl files + engine, runs one sample patient
end-to-end, and prints the full output. Run this before building any UI.
"""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd

# ── Load artefacts ────────────────────────────────────────────────
print("Loading model artefacts...")
classifier   = joblib.load("model_classifier.pkl")
regressor    = joblib.load("model_regressor.pkl")
label_enc    = joblib.load("label_encoder.pkl")
feature_names = joblib.load("feature_names.pkl")

print(f"  [OK] classifier:    {type(classifier).__name__}")
print(f"  [OK] regressor:     {type(regressor).__name__}")
print(f"  [OK] label_encoder: classes -> {list(label_enc.classes_)}")
print(f"  [OK] feature_names: {len(feature_names)} features")
print(f"\n  Feature list (exact order):")
for i, f in enumerate(feature_names):
    print(f"    [{i:02d}] {f}")

# ── Import engine ─────────────────────────────────────────────────
from level2_recommendation_engine import generate_full_recommendation, print_recommendation
print("\n  [OK] Level 2 engine imported")

# Sample patient (prediabetic -> should land near Metformin)
# Human-readable inputs
raw = {
    "Age":                      52,
    "Gender":                   "Male",
    "FamilyHistory":            "Yes",
    "Smoking":                  "Never Smoked",
    "Race":                     "White",
    "BMI":                      29.5,
    "WaistCirc":                96,
    "HbA1c":                    6.1,
    "Fasting_Glucose":          108,
    "Fasting_Insulin":          18,
    "HDL":                      42,
    "Triglycerides":            175,
    "hsCRP":                    2.1,
    "Sleep_Hours":              6.5,
    "Physical_Activity_Mins":   110,
    "Fast_Food_Meals_Per_Week": 3,
    "Microbiome_Score":         6.0,
    "HRV_ms":                   52,
    "CGM_Time_in_Range_pct":    74,
    "ADI_Score":                38,
}

# ── Encode / compute derived features ────────────────────────────
gender_enc     = 1 if raw["Gender"] == "Male" else 0
family_enc     = 1 if raw["FamilyHistory"] == "Yes" else 0
smoking_map    = {"Never Smoked": 0, "Recent Quitter": 1, "Current Smoker": 2}
smoking_enc    = smoking_map[raw["Smoking"]]
race           = raw["Race"]
bmi_adjusted   = raw["BMI"] + 2.5 if race == "Asian" else raw["BMI"]
homa_ir        = (raw["Fasting_Glucose"] * raw["Fasting_Insulin"]) / 405
tg_hdl         = raw["Triglycerides"] / raw["HDL"]

metabolic_risk = (
    (homa_ir / 5) * 25
    + (tg_hdl / 6) * 20
    + ((raw["HbA1c"] - 4) / 6) * 25
    + (1 - raw["Microbiome_Score"] / 10) * 15
    + (1 - raw["HRV_ms"] / 120) * 15
)
metabolic_risk = float(np.clip(metabolic_risk, 0, 100))

# One-hot race columns
valid_races = ["Asian", "Black", "Hispanic", "MexAmerican", "Other", "Unknown", "White"]
race_cols   = {f"Race_{r}": (1 if r == race else 0) for r in valid_races}

# Assemble feature dict
feat = {
    "Age":                      raw["Age"],
    "Gender_enc":               gender_enc,
    "FamilyHist_enc":           family_enc,
    "Smoking_enc":              smoking_enc,
    "BMI":                      raw["BMI"],
    "BMI_adjusted":             bmi_adjusted,
    "WaistCirc":                raw["WaistCirc"],
    "HbA1c":                    raw["HbA1c"],
    "Fasting_Glucose":          raw["Fasting_Glucose"],
    "Fasting_Insulin":          raw["Fasting_Insulin"],
    "HOMA_IR":                  homa_ir,
    "HDL":                      raw["HDL"],
    "Triglycerides":            raw["Triglycerides"],
    "TG_HDL_Ratio":             tg_hdl,
    "hsCRP":                    raw["hsCRP"],
    "Sleep_Hours":              raw["Sleep_Hours"],
    "Physical_Activity_Mins":   raw["Physical_Activity_Mins"],
    "Fast_Food_Meals_Per_Week": raw["Fast_Food_Meals_Per_Week"],
    "Microbiome_Score":         raw["Microbiome_Score"],
    "HRV_ms":                   raw["HRV_ms"],
    "CGM_Time_in_Range_pct":    raw["CGM_Time_in_Range_pct"],
    "Metabolic_Risk_Score":     metabolic_risk,
    **race_cols,
}

# Build DataFrame in exact feature order from feature_names.pkl
df = pd.DataFrame([feat])[feature_names]

# ── Assertions ────────────────────────────────────────────────────
assert list(df.columns) == list(feature_names), "COLUMN ORDER MISMATCH!"
assert df.shape[1] == 29, f"Expected 29 features, got {df.shape[1]}"
print(f"\n  [OK] Feature vector: {df.shape[1]} columns, order verified")

# ── Run classifier ────────────────────────────────────────────────
proba_raw   = classifier.predict_proba(df)[0]       # probabilities per class
pred_idx    = int(np.argmax(proba_raw))
path_name   = label_enc.inverse_transform([pred_idx])[0]
class_names = label_enc.classes_

print(f"\n-- LEVEL 1: CLASSIFIER ---------------------------------------------")
print(f"  Predicted path: {path_name}")
print(f"  Confidence per class:")
for cls, prob in zip(class_names, proba_raw):
    marker = " << predicted" if cls == path_name else ""
    print(f"    {prob*100:5.1f}%  {cls}{marker}")

# ── Run regressor ─────────────────────────────────────────────────
pharma_paths = {"Metformin + Low-Carb Nutrition", "GLP-1 Therapy + Intensive Lifestyle"}
if path_name in pharma_paths:
    initial_prob = None
    print(f"\n-- LEVEL 1b: REGRESSOR ---------------------------------------------")
    print(f"  N/A (pharmacotherapy path - regressor not applicable)")
else:
    initial_prob = float(regressor.predict(df)[0])
    initial_prob = round(float(np.clip(initial_prob, 0, 100)), 1)
    print(f"\n-- LEVEL 1b: REGRESSOR ---------------------------------------------")
    print(f"  Lifestyle Success Probability: {initial_prob}%")

# ── Run Level 2 engine ────────────────────────────────────────────
patient_dict = {
    "Age":                      raw["Age"],
    "BMI":                      raw["BMI"],
    "HbA1c":                    raw["HbA1c"],
    "Fasting_Glucose":          raw["Fasting_Glucose"],
    "Fasting_Insulin":          raw["Fasting_Insulin"],
    "HOMA_IR":                  homa_ir,
    "TG_HDL_Ratio":             tg_hdl,
    "hsCRP":                    raw["hsCRP"],
    "Microbiome_Score":         raw["Microbiome_Score"],
    "HRV_ms":                   raw["HRV_ms"],
    "Sleep_Hours":              raw["Sleep_Hours"],
    "Physical_Activity_Mins":   raw["Physical_Activity_Mins"],
    "Fast_Food_Meals_Per_Week": raw["Fast_Food_Meals_Per_Week"],
    "ADI_Score":                raw["ADI_Score"],
    "Smoking_Status":           raw["Smoking"],
}

result = generate_full_recommendation(patient_dict, path_name, initial_prob or 0)

print(f"\n-- LEVEL 2: ENGINE -------------------------------------------------")
print_recommendation(result)

# ── Verify Path-1 no-diet rule ────────────────────────────────────
print("\n-- PATH-1 NO-DIET RULE VERIFICATION --------------------------------")
from level2_recommendation_engine import generate_full_recommendation as gfr
path1_result = gfr(patient_dict, "Lifestyle & Sleep Coaching Only", 72)
pillars_returned = list(path1_result["lifestyle_plan"].keys())
assert "diet" not in pillars_returned, f"VIOLATION: diet found in Path-1 output: {pillars_returned}"
print(f"  [OK] Path 1 pillars: {pillars_returned}  (no diet - CORRECT)")

print("\n[ALL CHECKS PASSED] Models are ready.\n")
