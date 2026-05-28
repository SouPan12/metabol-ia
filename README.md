# Metabol-IA
### Precision Metabolic Care — A Novel AI Copilot for Clinicians

> **Replacing trial-and-error medicine with a predictive treatment switchboard**

Metabol-IA is an AI-powered clinical decision-support dashboard that predicts the most suitable metabolic intervention for an individual patient and explains *why*. A clinician enters demographics, biomarkers, and lifestyle data; the system instantly recommends one of four evidence-based treatment paths — from lifestyle coaching to GLP-1 therapy — with personalised protocol-level guidance, a plain-language Digital Phenotype summary for the patient, and SHAP-based explainability for the clinician.

Built for the **Pfizer CDI Hackathon 2026**.

---

## Features

- **4-path intervention classifier** — XGBoost model predicts the optimal treatment path with per-class confidence
- **Success probability regressor** — estimates lifestyle intervention success % for non-pharmacotherapy paths
- **Level 2 rule-based engine** — generates pillar-level protocols (Diet, Sleep, Stress, Activity) with clinical citations
- **Digital Phenotype card** — traffic-light health indicators in plain language, designed to show to the patient
- **SHAP explainability** — live per-patient feature contribution chart
- **"Not measured" checkboxes** — clinician can mark unavailable fields; app adapts output accordingly
- **Data completeness badge** — shows "X of 29 model parameters provided" with partial-data warning

## The 4 Intervention Paths

| Path | Colour | Indication |
|---|---|---|
| Lifestyle & Sleep Coaching Only | Green | Good metabolic flexibility |
| Precision Nutrition + Behavioral Coaching | Teal | BMI ≥ 25 + microbiome/glucose borderline |
| Metformin + Low-Carb Nutrition | Orange | Prediabetic HbA1c + insulin resistance |
| GLP-1 Therapy + Intensive Lifestyle | Red | Obesity + high cardiometabolic risk |

---

## Tech Stack

| Component | Technology |
|---|---|
| ML models | XGBoost (pre-trained) |
| Explainability | SHAP TreeExplainer |
| Recommendation engine | Rule-based Python (level2_recommendation_engine.py) |
| Frontend + Backend | Gradio (gr.Blocks) |
| Deployment target | Hugging Face Spaces |
| Other | scikit-learn, pandas, numpy, matplotlib |

---

## Running Locally

**Requirements:** Python 3.9+

```bash
# 1. Clone the repository
git clone <repo-url>
cd pfizer_hackathon_backup

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the dashboard
python app.py
```

Open your browser at **http://127.0.0.1:7860**

---

## Project Structure

```
app.py                          # Gradio dashboard (main entry point)
predict.py                      # Prediction pipeline + input sanitisation
level2_recommendation_engine.py # Rule-based protocol engine (read-only)
requirements.txt                # Python dependencies
model_classifier.pkl            # Pre-trained XGBoost path classifier
model_regressor.pkl             # Pre-trained XGBoost success regressor
label_encoder.pkl               # sklearn LabelEncoder for path names
feature_names.pkl               # Ordered list of 29 model features
shap_summary.png                # Pre-generated SHAP summary plot
feature_importance.png          # Pre-generated feature importance plot
confusion_matrix.png            # Pre-generated confusion matrix
logo.png                        # Metabol-IA logo
```

---

## Model Performance

| Metric | Value |
|---|---|
| Classifier Accuracy | 99.8% |
| Macro F1 Score | 0.998 |
| 5-Fold CV Accuracy | 99.6% ± 0.3% |
| Regressor MAE | ± 1.1% |

---

## Deploying to Hugging Face Spaces

1. Create a new Space at [huggingface.co/spaces](https://huggingface.co/spaces) — SDK: **Gradio**
2. Push this repository to the Space's git remote
3. The app launches automatically on `app.py`

---

## Disclaimer

> **This is a research prototype built for hackathon demonstration purposes only.**
> It does not constitute medical advice and must not be used for clinical decision-making.
> Always consult a qualified healthcare professional before making any treatment decisions.

---

*Pfizer CDI Hackathon 2026*
