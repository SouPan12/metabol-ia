"""
predict.py — Core prediction pipeline (no UI).
Loaded once at startup by app.py; also importable by test scripts.

Usage:
    from predict import predict_patient
    result = predict_patient(raw_inputs)
"""
import numpy as np
import pandas as pd
import joblib

from level2_recommendation_engine import generate_full_recommendation

# ── Load all artefacts once at module import ──────────────────────
_classifier    = joblib.load("model_classifier.pkl")
_regressor     = joblib.load("model_regressor.pkl")
_label_enc     = joblib.load("label_encoder.pkl")
_feature_names = list(joblib.load("feature_names.pkl"))

PHARMA_PATHS = {
    "Metformin + Low-Carb Nutrition",
    "GLP-1 Therapy + Intensive Lifestyle",
}

VALID_RACES = ["Asian", "Black", "Hispanic", "MexAmerican", "Other", "Unknown", "White"]

SMOKING_MAP = {"Never Smoked": 0, "Recent Quitter": 1, "Current Smoker": 2}

# Path display colours (used by app.py)
PATH_COLORS = {
    "Lifestyle & Sleep Coaching Only":        "#2e7d32",   # green
    "Precision Nutrition + Behavioral Coaching": "#00796b", # teal
    "Metformin + Low-Carb Nutrition":         "#e65100",   # orange
    "GLP-1 Therapy + Intensive Lifestyle":    "#b71c1c",   # red
}


def _encode_features(raw: dict) -> pd.DataFrame:
    """
    Convert human-readable clinician inputs to the 29-feature DataFrame
    in the exact order from feature_names.pkl.

    raw keys expected:
        Age, Gender, FamilyHistory, Smoking, Race,
        BMI, WaistCirc, HbA1c, Fasting_Glucose, Fasting_Insulin,
        HDL, Triglycerides, hsCRP, Sleep_Hours, Physical_Activity_Mins,
        Fast_Food_Meals_Per_Week, Microbiome_Score, HRV_ms,
        CGM_Time_in_Range_pct, ADI_Score
    """
    race = raw["Race"]

    # Derived / encoded scalars
    gender_enc   = 1 if raw["Gender"] == "Male" else 0
    family_enc   = 1 if raw["FamilyHistory"] == "Yes" else 0
    smoking_enc  = SMOKING_MAP[raw["Smoking"]]
    bmi_adjusted = raw["BMI"] + 2.5 if race == "Asian" else float(raw["BMI"])
    homa_ir      = (float(raw["Fasting_Glucose"]) * float(raw["Fasting_Insulin"])) / 405.0
    tg_hdl       = float(raw["Triglycerides"]) / float(raw["HDL"])

    metabolic_risk = (
        (homa_ir / 5.0) * 25.0
        + (tg_hdl / 6.0) * 20.0
        + ((float(raw["HbA1c"]) - 4.0) / 6.0) * 25.0
        + (1.0 - float(raw["Microbiome_Score"]) / 10.0) * 15.0
        + (1.0 - float(raw["HRV_ms"]) / 120.0) * 15.0
    )
    metabolic_risk = float(np.clip(metabolic_risk, 0.0, 100.0))

    # One-hot race
    race_cols = {f"Race_{r}": (1 if r == race else 0) for r in VALID_RACES}

    feat = {
        "Age":                      float(raw["Age"]),
        "Gender_enc":               gender_enc,
        "FamilyHist_enc":           family_enc,
        "Smoking_enc":              smoking_enc,
        "BMI":                      float(raw["BMI"]),
        "BMI_adjusted":             bmi_adjusted,
        "WaistCirc":                float(raw["WaistCirc"]),
        "HbA1c":                    float(raw["HbA1c"]),
        "Fasting_Glucose":          float(raw["Fasting_Glucose"]),
        "Fasting_Insulin":          float(raw["Fasting_Insulin"]),
        "HOMA_IR":                  homa_ir,
        "HDL":                      float(raw["HDL"]),
        "Triglycerides":            float(raw["Triglycerides"]),
        "TG_HDL_Ratio":             tg_hdl,
        "hsCRP":                    float(raw["hsCRP"]),
        "Sleep_Hours":              float(raw["Sleep_Hours"]),
        "Physical_Activity_Mins":   float(raw["Physical_Activity_Mins"]),
        "Fast_Food_Meals_Per_Week": float(raw["Fast_Food_Meals_Per_Week"]),
        "Microbiome_Score":         float(raw["Microbiome_Score"]),
        "HRV_ms":                   float(raw["HRV_ms"]),
        "CGM_Time_in_Range_pct":    float(raw["CGM_Time_in_Range_pct"]),
        "Metabolic_Risk_Score":     metabolic_risk,
        **race_cols,
    }

    df = pd.DataFrame([feat])[_feature_names]

    # Hard invariants — catch any future column-order bugs immediately
    assert list(df.columns) == _feature_names, "CRITICAL: column order mismatch"
    assert df.shape[1] == 29, f"CRITICAL: expected 29 features, got {df.shape[1]}"

    return df, homa_ir, tg_hdl


def _build_patient_dict(raw: dict, homa_ir: float, tg_hdl: float) -> dict:
    """Build the human-readable dict the Level 2 engine expects."""
    return {
        "Age":                      float(raw["Age"]),
        "BMI":                      float(raw["BMI"]),
        "HbA1c":                    float(raw["HbA1c"]),
        "Fasting_Glucose":          float(raw["Fasting_Glucose"]),
        "Fasting_Insulin":          float(raw["Fasting_Insulin"]),
        "HOMA_IR":                  homa_ir,
        "TG_HDL_Ratio":             tg_hdl,
        "hsCRP":                    float(raw["hsCRP"]),
        "Microbiome_Score":         float(raw["Microbiome_Score"]),
        "HRV_ms":                   float(raw["HRV_ms"]),
        "Sleep_Hours":              float(raw["Sleep_Hours"]),
        "Physical_Activity_Mins":   float(raw["Physical_Activity_Mins"]),
        "Fast_Food_Meals_Per_Week": float(raw["Fast_Food_Meals_Per_Week"]),
        "ADI_Score":                float(raw.get("ADI_Score", 40)),
        "Smoking_Status":           raw["Smoking"],
    }


def predict_patient(raw: dict) -> dict:
    """
    Full end-to-end prediction pipeline.

    Parameters
    ----------
    raw : dict
        Human-readable clinician inputs (see _encode_features for keys).

    Returns
    -------
    dict with keys:
        primary_path        str   — predicted intervention path
        path_color          str   — hex colour for the path
        confidence          float — top-class confidence (0-100)
        all_confidences     dict  — {path_name: pct} for all 4 paths
        initial_probability float|None — lifestyle success % (None for pharma paths)
        pharmacotherapy     dict|None  — drug + rationale (pharma paths only)
        lifestyle_plan      dict  — pillar -> recommendation dict
        combined_adherence  int   — combined success % if all pillars followed
        derived             dict  — computed intermediates for display/debug
    """
    df, homa_ir, tg_hdl = _encode_features(raw)
    patient_dict = _build_patient_dict(raw, homa_ir, tg_hdl)

    # Level 1 — classifier
    proba_raw   = _classifier.predict_proba(df)[0]
    pred_idx    = int(np.argmax(proba_raw))
    path_name   = _label_enc.inverse_transform([pred_idx])[0]
    class_names = list(_label_enc.classes_)

    all_confidences = {cls: round(float(p) * 100, 1)
                       for cls, p in zip(class_names, proba_raw)}
    confidence = all_confidences[path_name]

    # Level 1b — regressor (lifestyle paths only)
    if path_name in PHARMA_PATHS:
        initial_probability = None
    else:
        raw_prob = float(_regressor.predict(df)[0])
        initial_probability = round(float(np.clip(raw_prob, 0, 100)), 1)

    # Level 2 — rule-based engine
    level2 = generate_full_recommendation(
        patient_dict,
        path_name,
        initial_probability if initial_probability is not None else 0,
    )

    return {
        "primary_path":        path_name,
        "path_color":          PATH_COLORS[path_name],
        "confidence":          confidence,
        "all_confidences":     all_confidences,
        "initial_probability": initial_probability,
        "pharmacotherapy":     level2["pharmacotherapy"],
        "lifestyle_plan":      level2["lifestyle_plan"],
        "combined_adherence":  level2["combined_adherence"],
        "derived": {
            "HOMA_IR":             round(homa_ir, 2),
            "TG_HDL_Ratio":        round(tg_hdl, 2),
            "BMI_adjusted":        round(float(raw["BMI"]) + (2.5 if raw["Race"] == "Asian" else 0), 1),
            "Metabolic_Risk_Score": round(float(df["Metabolic_Risk_Score"].iloc[0]), 1),
        },
        # expose df for SHAP in app.py
        "_df": df,
    }
