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
    "Lifestyle & Sleep Coaching Only":           "#2e7d32",
    "Precision Nutrition + Behavioral Coaching": "#00796b",
    "Metformin + Low-Carb Nutrition":            "#e65100",
    "GLP-1 Therapy + Intensive Lifestyle":       "#b71c1c",
}


# ════════════════════════════════════════════════════════════════
# Sanitisation — ONE place where all NaN / None risks are resolved
# ════════════════════════════════════════════════════════════════

# Clinical defaults for numeric fields (used when value is None, NaN, or inf).
# These are the slider midpoint/typical values and are clearly labelled as
# imputed if they were not actually provided.
_NUMERIC_DEFAULTS: dict = {
    "Age":                      45.0,
    "BMI":                      27.0,
    "WaistCirc":                88.0,
    "HbA1c":                     5.4,
    "Fasting_Glucose":          90.0,
    "Fasting_Insulin":          10.0,
    "HDL":                      55.0,   # also guarded: must be >= 1.0
    "Triglycerides":           120.0,
    "hsCRP":                     1.0,
    "Sleep_Hours":               7.0,
    "Physical_Activity_Mins":  150.0,
    "Fast_Food_Meals_Per_Week":  2.0,
    "Microbiome_Score":          5.0,
    "HRV_ms":                   60.0,
    "CGM_Time_in_Range_pct":    80.0,
    "ADI_Score":                40.0,
}

# Categorical fields, their safe defaults, and how many of the 29 model
# features they each contribute when missing (used to compute provided_count).
#   Gender        → 1 feature  (Gender_enc)
#   FamilyHistory → 1 feature  (FamilyHist_enc)
#   Smoking       → 1 feature  (Smoking_enc)
#   Race          → 7 features (Race_Asian … Race_White one-hot columns)
_CATEGORICAL_DEFAULTS: dict = {
    "Gender":        ("Male",         1),
    "FamilyHistory": ("No",           1),
    "Smoking":       ("Never Smoked", 1),
    "Race":          ("Unknown",      7),
}


def _sanitise(raw: dict) -> tuple:
    """
    Sanitise raw clinician inputs before encoding or model calls.
    All Risks 1–10 from the audit are resolved here and nowhere else.

    Returns
    -------
    s              : dict   clean copy of raw; every value is a valid Python scalar
    provided_count : int    how many of the 29 model features had genuine input data
    missing_fields : list   names of categorical fields that were None / absent
    """
    s = dict(raw)           # shallow copy — never mutate the caller's dict
    missing_fields: list = []
    imputed_features = 0

    # ── Risk 5–7: Categoricals (Dropdown / Radio can be cleared to None) ──
    for field, (default, feat_count) in _CATEGORICAL_DEFAULTS.items():
        if s.get(field) is None:
            s[field] = default
            missing_fields.append(field)
            imputed_features += feat_count
        # already a valid string — leave as-is

    # ── Risks 2–4: Numerics (None, NaN, inf → clinical default) ──────────
    for field, default in _NUMERIC_DEFAULTS.items():
        val = s.get(field)
        try:
            fval = float(val)           # raises TypeError if val is None
            if not np.isfinite(fval):   # catches NaN and ±inf
                raise ValueError
            s[field] = fval
        except (TypeError, ValueError):
            s[field] = default

    # ── Risk 3: HDL zero-division guard (API callers could pass 0) ───────
    if s["HDL"] < 1.0:
        s["HDL"] = 1.0

    provided_count = 29 - imputed_features
    return s, provided_count, missing_fields


# ════════════════════════════════════════════════════════════════
# Feature encoding — assumes raw is already sanitised
# ════════════════════════════════════════════════════════════════

def _encode_features(s: dict):
    """
    Convert sanitised human-readable inputs to the 29-feature DataFrame
    in the exact order from feature_names.pkl.
    s must have been passed through _sanitise() first.
    """
    race = s["Race"]

    # Categorical encodings (Risk 1 resolved in _sanitise: Smoking is never None)
    gender_enc   = 1 if s["Gender"] == "Male" else 0
    family_enc   = 1 if s["FamilyHistory"] == "Yes" else 0
    smoking_enc  = SMOKING_MAP[s["Smoking"]]

    # Derived numerics (Risk 2–4 resolved in _sanitise: no None / zero HDL)
    bmi_adjusted = s["BMI"] + 2.5 if race == "Asian" else s["BMI"]
    homa_ir      = (s["Fasting_Glucose"] * s["Fasting_Insulin"]) / 405.0
    tg_hdl       = s["Triglycerides"] / s["HDL"]   # HDL >= 1.0 guaranteed

    metabolic_risk = (
        (homa_ir / 5.0)  * 25.0
        + (tg_hdl / 6.0) * 20.0
        + ((s["HbA1c"] - 4.0) / 6.0)            * 25.0
        + (1.0 - s["Microbiome_Score"] / 10.0)  * 15.0
        + (1.0 - s["HRV_ms"] / 120.0)           * 15.0
    )
    metabolic_risk = float(np.clip(metabolic_risk, 0.0, 100.0))

    # One-hot race (Risk 5 resolved in _sanitise: race is never None)
    race_cols = {f"Race_{r}": (1 if r == race else 0) for r in VALID_RACES}

    feat = {
        "Age":                      s["Age"],
        "Gender_enc":               gender_enc,
        "FamilyHist_enc":           family_enc,
        "Smoking_enc":              smoking_enc,
        "BMI":                      s["BMI"],
        "BMI_adjusted":             bmi_adjusted,
        "WaistCirc":                s["WaistCirc"],
        "HbA1c":                    s["HbA1c"],
        "Fasting_Glucose":          s["Fasting_Glucose"],
        "Fasting_Insulin":          s["Fasting_Insulin"],
        "HOMA_IR":                  homa_ir,
        "HDL":                      s["HDL"],
        "Triglycerides":            s["Triglycerides"],
        "TG_HDL_Ratio":             tg_hdl,
        "hsCRP":                    s["hsCRP"],
        "Sleep_Hours":              s["Sleep_Hours"],
        "Physical_Activity_Mins":   s["Physical_Activity_Mins"],
        "Fast_Food_Meals_Per_Week": s["Fast_Food_Meals_Per_Week"],
        "Microbiome_Score":         s["Microbiome_Score"],
        "HRV_ms":                   s["HRV_ms"],
        "CGM_Time_in_Range_pct":    s["CGM_Time_in_Range_pct"],
        "Metabolic_Risk_Score":     metabolic_risk,
        **race_cols,
    }

    df = pd.DataFrame([feat])[_feature_names]

    # Hard invariants — catch any future column-order bugs immediately
    assert list(df.columns) == _feature_names, "CRITICAL: column order mismatch"
    assert df.shape[1] == 29, f"CRITICAL: expected 29 features, got {df.shape[1]}"

    # Risk 10/12: guarantee no NaN reaches SHAP or the model
    assert not df.isnull().any().any(), "CRITICAL: NaN in feature DataFrame after sanitisation"

    return df, homa_ir, tg_hdl


def _build_patient_dict(s: dict, homa_ir: float, tg_hdl: float) -> dict:
    """Build the human-readable dict the Level 2 engine expects.
    s must have been passed through _sanitise() first.
    Risks 8–9 (NaN in engine comparisons / f-strings) are prevented because
    all values in s are finite floats after sanitisation.
    """
    return {
        "Age":                      s["Age"],
        "BMI":                      s["BMI"],
        "HbA1c":                    s["HbA1c"],
        "Fasting_Glucose":          s["Fasting_Glucose"],
        "Fasting_Insulin":          s["Fasting_Insulin"],
        "HOMA_IR":                  homa_ir,
        "TG_HDL_Ratio":             tg_hdl,
        "hsCRP":                    s["hsCRP"],
        "Microbiome_Score":         s["Microbiome_Score"],
        "HRV_ms":                   s["HRV_ms"],
        "Sleep_Hours":              s["Sleep_Hours"],
        "Physical_Activity_Mins":   s["Physical_Activity_Mins"],
        "Fast_Food_Meals_Per_Week": s["Fast_Food_Meals_Per_Week"],
        "ADI_Score":                s["ADI_Score"],
        "Smoking_Status":           s["Smoking"],   # never None after _sanitise
    }


# ════════════════════════════════════════════════════════════════
# Public entry point
# ════════════════════════════════════════════════════════════════

def predict_patient(raw: dict) -> dict:
    """
    Full end-to-end prediction pipeline.

    Parameters
    ----------
    raw : dict
        Human-readable clinician inputs. Categorical fields (Gender, Race,
        FamilyHistory, Smoking) may be None — they will be sanitised to safe
        defaults and flagged in data_completeness.

    Returns
    -------
    dict with keys:
        primary_path        str
        path_color          str   — hex colour for the path
        confidence          float — top-class confidence 0–100
        all_confidences     dict  — {path_name: pct} for all 4 paths
        initial_probability float|None — lifestyle success % (None for pharma paths)
        pharmacotherapy     dict|None
        lifestyle_plan      dict  — pillar -> recommendation dict
        combined_adherence  int
        derived             dict  — HOMA_IR, TG_HDL_Ratio, etc. for display
        data_completeness   dict  — provided_features, total, missing_fields, is_partial
        _df                 DataFrame — clean feature df for SHAP (internal)
    """
    # ── Step 0: sanitise FIRST — all risks resolved here ─────────
    s, provided_count, missing_fields = _sanitise(raw)

    # ── Step 1: encode → 29-feature DataFrame (NaN-free guaranteed) ──
    df, homa_ir, tg_hdl = _encode_features(s)

    # ── Step 2: build engine patient dict ────────────────────────
    patient_dict = _build_patient_dict(s, homa_ir, tg_hdl)

    # ── Level 1: classifier ──────────────────────────────────────
    proba_raw   = _classifier.predict_proba(df)[0]
    pred_idx    = int(np.argmax(proba_raw))
    path_name   = _label_enc.inverse_transform([pred_idx])[0]
    class_names = list(_label_enc.classes_)

    all_confidences = {cls: round(float(p) * 100, 1)
                       for cls, p in zip(class_names, proba_raw)}
    confidence = all_confidences[path_name]

    # ── Level 1b: regressor (lifestyle paths only) ───────────────
    if path_name in PHARMA_PATHS:
        initial_probability = None
    else:
        raw_prob = float(_regressor.predict(df)[0])
        initial_probability = round(float(np.clip(raw_prob, 0, 100)), 1)

    # ── Level 2: rule-based engine ───────────────────────────────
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
            "HOMA_IR":              round(homa_ir, 2),
            "TG_HDL_Ratio":         round(tg_hdl, 2),
            "BMI_adjusted":         round(s["BMI"] + (2.5 if s["Race"] == "Asian" else 0), 1),
            "Metabolic_Risk_Score": round(float(df["Metabolic_Risk_Score"].iloc[0]), 1),
        },
        "data_completeness": {
            "provided_features": provided_count,
            "total_features":    29,
            "missing_fields":    missing_fields,
            "is_partial":        len(missing_fields) > 0,
        },
        "_df": df,   # NaN-free; safe for SHAP
    }
