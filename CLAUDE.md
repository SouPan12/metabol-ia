# CLAUDE.md — Metabolic Intervention AI Dashboard

## Project Context
This is a **Pfizer CDI Hackathon** prototype: an AI-powered clinical decision-support
tool that predicts the most suitable metabolic intervention for an individual patient,
and explains *why*. The audience is clinicians (and hackathon judges).

The ML models are **already trained**. Your job is to build a **web dashboard**
(frontend + backend) that loads these models and serves predictions. **Do NOT retrain
or modify the models.**

## What We Are Building
An interactive clinical dashboard where a clinician:
1. Enters a patient's data (demographics, biomarkers, lifestyle, wearable data)
2. Clicks "Analyze Patient"
3. Receives a 3-part output (see below)

## The Two-Level Architecture

### LEVEL 1 — Path Classifier (XGBoost, pre-trained)
- File: `model_classifier.pkl`
- Predicts ONE of 4 intervention paths:
  1. `Lifestyle & Sleep Coaching Only` (no drugs)
  2. `Precision Nutrition + Behavioral Coaching` (no drugs)
  3. `Metformin + Low-Carb Nutrition` (drug)
  4. `GLP-1 Therapy + Intensive Lifestyle` (drug)
- Returns the path + confidence % for each class.

### LEVEL 1b — Success Probability Regressor (XGBoost, pre-trained)
- File: `model_regressor.pkl`
- Predicts an initial "Lifestyle Success Probability" (0-100%)
- **ONLY meaningful for Paths 1 & 2** (the non-pharma paths).
- For Paths 3 & 4 → display "N/A (pharmacotherapy indicated)".

### LEVEL 2 — Granular Recommendation Engine (rule-based, NOT ML)
- File: `level2_recommendation_engine.py`
- Takes the predicted path + patient data
- Returns specific sub-protocols across pillars: Diet, Sleep, Stress, Activity
- **Path-to-pillars rule (CRITICAL):**
  - Path 1 (Lifestyle & Sleep Only) → **Sleep + Stress + Activity ONLY** (NO diet pillar)
  - Path 2, 3, 4 → Diet + Sleep + Stress + Activity
  - Paths 3 & 4 also include a `pharmacotherapy` block (the drug + dosing)
- Each pillar recommendation has: protocol name, base_rate (from clinical trials),
  personalized_rate (adjusted for the patient), rationale, citation.
- Also returns a `combined_adherence` score (success if ALL recommendations followed).

### Main entry point in the engine:
```python
generate_full_recommendation(patient_dict, primary_path, initial_probability)
# returns dict with keys:
#   primary_path, initial_probability, pharmacotherapy,
#   lifestyle_plan (dict of pillars), combined_adherence
```

## Model Input Features (EXACT ORDER — 29 features)
The classifier expects a DataFrame with these columns in THIS order:
```
['Age', 'Gender_enc', 'FamilyHist_enc', 'Smoking_enc', 'BMI', 'BMI_adjusted',
 'WaistCirc', 'HbA1c', 'Fasting_Glucose', 'Fasting_Insulin', 'HOMA_IR', 'HDL',
 'Triglycerides', 'TG_HDL_Ratio', 'hsCRP', 'Sleep_Hours', 'Physical_Activity_Mins',
 'Fast_Food_Meals_Per_Week', 'Microbiome_Score', 'HRV_ms', 'CGM_Time_in_Range_pct',
 'Metabolic_Risk_Score', 'Race_Asian', 'Race_Black', 'Race_Hispanic',
 'Race_MexAmerican', 'Race_Other', 'Race_Unknown', 'Race_White']
```

### Encoding rules (clinician enters human-readable values → convert before model):
- `Gender_enc`: Male=1, Female=0
- `Smoking_enc`: "Never Smoked"=0, "Recent Quitter"=1, "Current Smoker"=2
- `FamilyHist_enc`: Yes=1, No=0
- `Race_*`: one-hot. Set the matching race column to 1, the rest to 0.
  Valid races: Asian, Black, Hispanic, MexAmerican, Other, Unknown, White.
- `BMI_adjusted`: = BMI + 2.5 if race is Asian, else = BMI
- `HOMA_IR`: = (Fasting_Glucose * Fasting_Insulin) / 405 (compute if not given)
- `TG_HDL_Ratio`: = Triglycerides / HDL
- `Metabolic_Risk_Score`: composite, compute as:
  ```
  (HOMA_IR/5)*25 + (TG_HDL_Ratio/6)*20 + ((HbA1c-4)/6)*25
  + (1 - Microbiome_Score/10)*15 + (1 - HRV_ms/120)*15
  clipped to [0, 100]
  ```

## The Level 2 engine uses these patient_dict keys (human-readable, NOT encoded):
```
Age, BMI, HbA1c, Fasting_Glucose, Fasting_Insulin, HOMA_IR, TG_HDL_Ratio,
hsCRP, Microbiome_Score, HRV_ms, Sleep_Hours, Physical_Activity_Mins,
Fast_Food_Meals_Per_Week, ADI_Score, Smoking_Status
```
Note: `ADI_Score` (Area Deprivation Index, 0-100) is NOT a model feature but IS used
by the Level 2 engine. Add it as an input field; default to 40 if unknown.

## Required Output Layout (3 sections)
1. **Primary Recommendation card**: the path (big, color-coded), confidence %,
   and initial success probability (or "N/A" for pharma paths).
2. **Personalized Plan**: one card per applicable pillar (Diet/Sleep/Stress/Activity),
   each showing protocol, personalized success %, rationale, and citation.
   Plus the pharmacotherapy block for Paths 3 & 4.
3. **Combined Adherence gauge**: a single % "if the patient follows everything".
4. **Explainability**: show the top feature contributions (SHAP-style horizontal bars).
   The pre-generated images `shap_summary.png`, `feature_importance.png`,
   `confusion_matrix.png` can be shown on an "About the Model" tab.

## Tech Stack
- Backend + Frontend: **Gradio** (single `app.py`), Python.
- Deployment target: **Hugging Face Spaces** (free tier, gives public link + auto API).
- Use `gr.Blocks` for a custom multi-section layout.
- Load models once at startup with `joblib.load`.

## Design / UX
- Clean medical aesthetic: whites, light blues, grays. Color-code the 4 paths
  (green=lifestyle, teal=nutrition, orange=metformin, red=GLP-1).
- Inputs grouped in collapsible sections matching the 5 pillars.
- Use sliders for continuous values with sensible clinical ranges and defaults.
- Show a clear disclaimer: "Prototype for research/demo only. Not for clinical use."

## Files In This Repo
- `app.py` — the Gradio app (TO BE BUILT)
- `requirements.txt` — dependencies (TO BE BUILT)
- `model_classifier.pkl` — pre-trained XGBoost classifier (DO NOT MODIFY)
- `model_regressor.pkl` — pre-trained XGBoost regressor (DO NOT MODIFY)
- `label_encoder.pkl` — sklearn LabelEncoder for the 4 path names
- `feature_names.pkl` — the ordered list of 29 feature names
- `level2_recommendation_engine.py` — rule-based engine (import, DO NOT MODIFY logic)
- `shap_summary.png`, `feature_importance.png`, `confusion_matrix.png` — for About tab

## Hard Rules (DO NOT VIOLATE)
1. NEVER retrain or alter the .pkl models. Load and use only.
2. Respect the Path 1 → no-diet rule. The engine handles this; don't override it.
3. Feature order MUST match `feature_names.pkl` exactly or predictions will be wrong.
4. For Paths 3 & 4, do NOT show a lifestyle success probability — show "N/A".
5. Always include the not-for-clinical-use disclaimer.
6. Keep the medical numbers/citations from the engine intact; don't invent new ones.

## Clinical Thresholds (for reference — already baked into the trained model)
- GLP-1: BMI≥30 AND (hsCRP>3.0 OR HbA1c≥6.5); or HbA1c≥7.5; or BMI≥35+family history
- Metformin: HbA1c 5.7-6.4 AND (Fasting_Insulin>15 OR TG/HDL>3.0 OR HOMA_IR>3.5)
- Precision Nutrition: BMI≥25 AND (Microbiome<4 OR Glucose 90-110)
- Lifestyle: everything else
These are FYI for tooltips/explanations; the model already encodes them.
