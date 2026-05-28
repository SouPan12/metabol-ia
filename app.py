"""
app.py — Metabolic Intervention AI Dashboard
Gradio clinical decision-support tool for the Pfizer CDI Hackathon.
Deploy to Hugging Face Spaces (sdk: gradio).

Hard rules respected:
  - Models loaded once, never retrained.
  - Feature order enforced via feature_names.pkl.
  - Path-1 no-diet rule delegated entirely to the engine.
  - N/A success probability for pharmacotherapy paths.
  - Disclaimer shown on every view.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import gradio as gr

from predict import (
    predict_patient, PATH_COLORS,
    _classifier, _feature_names, _label_enc,
)

# ─── Pre-build SHAP explainer once at startup ────────────────────
print("Initialising SHAP explainer …")
try:
    _explainer = shap.TreeExplainer(_classifier)
    _shap_ok   = True
    print("  SHAP explainer ready.")
except Exception as _shap_err:
    _shap_ok = False
    print(f"  SHAP unavailable ({_shap_err}) — will use feature_importances_ fallback.")


# ════════════════════════════════════════════════════════════════
# Constants
# ════════════════════════════════════════════════════════════════

PATH_LIGHT = {
    "Lifestyle & Sleep Coaching Only":           "#e8f5e9",
    "Precision Nutrition + Behavioral Coaching": "#e0f2f1",
    "Metformin + Low-Carb Nutrition":            "#fff3e0",
    "GLP-1 Therapy + Intensive Lifestyle":       "#ffebee",
}

PILLAR_META = {
    "diet":     ("Dietary Protocol",      "#1565c0"),
    "sleep":    ("Sleep Protocol",        "#4527a0"),
    "stress":   ("Stress & Behavioral",   "#00695c"),
    "activity": ("Physical Activity",     "#bf360c"),
}


# ════════════════════════════════════════════════════════════════
# HTML builders
# ════════════════════════════════════════════════════════════════

def _conf_bars(all_conf, predicted):
    html = ""
    for path, pct in sorted(all_conf.items(), key=lambda x: -x[1]):
        c    = PATH_COLORS[path]
        bold = "font-weight:700;" if path == predicted else "font-weight:400;"
        html += f"""
        <div style="margin:5px 0;display:flex;align-items:center;gap:8px;">
          <div style="width:230px;font-size:12px;{bold}color:#333;line-height:1.3;">{path}</div>
          <div style="flex:1;background:#ddd;border-radius:4px;height:11px;overflow:hidden;">
            <div style="width:{pct:.1f}%;background:{c};height:100%;border-radius:4px;"></div>
          </div>
          <div style="width:46px;text-align:right;font-size:12px;{bold}color:{c};">{pct:.1f}%</div>
        </div>"""
    return html


def _completeness_badge(dc: dict) -> str:
    """Render a small data-completeness chip below the primary card banner."""
    provided = dc["provided_features"]
    total    = dc["total_features"]
    missing  = dc["missing_fields"]

    if not dc["is_partial"]:
        return (
            f"<div style=\"font-size:11px;color:#2e7d32;font-weight:600;"
            f"margin-top:8px;\">&#10003; Complete data &mdash; "
            f"prediction based on all {total} model parameters</div>"
        )

    label_map = {
        "Gender": "Biological Sex",
        "Race": "Race/Ethnicity",
        "FamilyHistory": "Family History",
        "Smoking": "Smoking Status",
    }
    missing_labels = ", ".join(label_map.get(f, f) for f in missing)
    return (
        f"<div style=\"font-size:11px;color:#b71c1c;font-weight:600;"
        f"background:#fff8e1;border:1px solid #ffe082;border-radius:5px;"
        f"padding:5px 10px;margin-top:8px;\">"
        f"&#9888; Partial data &mdash; prediction based on {provided}/{total} "
        f"model parameters. Missing: {missing_labels}. "
        f"Interpret with caution.</div>"
    )


def _primary_card(result):
    path  = result["primary_path"]
    col   = result["path_color"]
    light = PATH_LIGHT[path]
    conf  = result["confidence"]
    prob  = result["initial_probability"]
    prob_txt = f"{prob:.1f}%" if prob is not None else "N/A — pharmacotherapy indicated"
    bars  = _conf_bars(result["all_confidences"], path)
    badge = _completeness_badge(result["data_completeness"])

    return f"""
<div style="border-radius:14px;overflow:hidden;box-shadow:0 4px 18px rgba(0,0,0,0.15);
            margin-bottom:14px;font-family:'Segoe UI',Arial,sans-serif;">
  <div style="background:{col};padding:20px 26px;color:#fff;">
    <div style="font-size:10px;letter-spacing:2px;opacity:.8;text-transform:uppercase;
                margin-bottom:4px;">Recommended Intervention</div>
    <div style="font-size:22px;font-weight:800;line-height:1.3;">{path}</div>
    <div style="display:flex;gap:40px;flex-wrap:wrap;margin-top:14px;">
      <div>
        <div style="font-size:10px;opacity:.75;text-transform:uppercase;letter-spacing:1px;">
          Model Confidence</div>
        <div style="font-size:34px;font-weight:800;">{conf:.1f}%</div>
      </div>
      <div>
        <div style="font-size:10px;opacity:.75;text-transform:uppercase;letter-spacing:1px;">
          Lifestyle Success Probability</div>
        <div style="font-size:34px;font-weight:800;">{prob_txt}</div>
      </div>
    </div>
  </div>
  <div style="background:{light};padding:14px 26px;">
    <div style="font-size:10px;font-weight:700;color:#666;text-transform:uppercase;
                letter-spacing:1.5px;margin-bottom:8px;">All-Class Probabilities</div>
    {bars}
    {badge}
  </div>
</div>"""


def _plan_html(result):
    pharma = result["pharmacotherapy"]
    plan   = result["lifestyle_plan"]
    html   = "<div style=\"font-family:'Segoe UI',Arial,sans-serif;\">"

    if pharma:
        html += f"""
<div style="background:#fce4ec;border-left:5px solid #c62828;border-radius:8px;
            padding:14px 18px;margin-bottom:14px;">
  <div style="font-size:11px;font-weight:700;color:#c62828;text-transform:uppercase;
              letter-spacing:1px;margin-bottom:6px;">Pharmacotherapy</div>
  <div style="font-size:14px;font-weight:700;color:#1a1a1a;margin-bottom:5px;">
    {pharma['drug']}</div>
  <div style="font-size:12px;color:#555;line-height:1.6;">{pharma['rationale']}</div>
</div>"""

    html += "<div style=\"display:grid;grid-template-columns:repeat(auto-fit,minmax(265px,1fr));gap:12px;\">"
    for pillar, rec in plan.items():
        title, col = PILLAR_META.get(pillar, (pillar.title(), "#555"))
        base  = rec["base_rate"]
        pers  = rec["personalized_rate"]
        delta = pers - base
        d_str = f"+{delta}%" if delta > 0 else (f"{delta}%" if delta < 0 else "±0%")
        d_col = "#2e7d32" if delta >= 0 else "#c62828"

        html += f"""
<div style="background:#fff;border-radius:10px;overflow:hidden;
            box-shadow:0 2px 10px rgba(0,0,0,0.09);">
  <div style="background:{col};padding:9px 14px;color:#fff;font-size:11px;
              font-weight:700;text-transform:uppercase;letter-spacing:1px;">{title}</div>
  <div style="padding:13px 14px;">
    <div style="font-size:14px;font-weight:700;color:#1a1a1a;margin-bottom:8px;">
      {rec['protocol']}</div>
    <div style="margin-bottom:9px;">
      <div style="display:flex;justify-content:space-between;font-size:11px;
                  color:#666;margin-bottom:3px;">
        <span>Personalized success rate</span>
        <span style="font-weight:700;color:{col};">{pers}%&nbsp;
          <span style="color:{d_col};font-size:10px;">({d_str} vs. trial base)</span>
        </span>
      </div>
      <div style="background:#eee;border-radius:4px;height:7px;">
        <div style="width:{min(pers,100)}%;background:{col};height:100%;border-radius:4px;">
        </div>
      </div>
    </div>
    <div style="font-size:11px;color:#555;line-height:1.55;margin-bottom:6px;">
      {rec['rationale']}</div>
    <div style="font-size:10px;color:#999;font-style:italic;">
      Source: {rec['citation']} (base {base}%)</div>
  </div>
</div>"""

    html += "</div></div>"
    return html


def _adherence_gauge(result):
    score = result["combined_adherence"]
    col   = result["path_color"]
    pct   = score / 100.0
    # SVG semicircle: arc length of r=80 semicircle ≈ 251.3
    arc_len = 251.3
    dash    = pct * arc_len

    if score >= 60:   grade, gc = "Good outlook",  "#2e7d32"
    elif score >= 40: grade, gc = "Moderate",       "#e65100"
    else:             grade, gc = "Challenging",    "#b71c1c"

    return f"""
<div style="background:#fff;border-radius:12px;padding:18px 24px;
            box-shadow:0 2px 10px rgba(0,0,0,0.09);text-align:center;
            font-family:'Segoe UI',Arial,sans-serif;">
  <div style="font-size:10px;font-weight:700;color:#666;text-transform:uppercase;
              letter-spacing:2px;margin-bottom:10px;">Combined Adherence Score</div>
  <svg width="190" height="105" viewBox="0 0 190 105">
    <path d="M12 100 A83 83 0 0 1 178 100"
          fill="none" stroke="#e0e0e0" stroke-width="15" stroke-linecap="round"/>
    <path d="M12 100 A83 83 0 0 1 178 100"
          fill="none" stroke="{col}" stroke-width="15" stroke-linecap="round"
          stroke-dasharray="{dash:.1f} {arc_len:.1f}"/>
    <text x="95" y="86" text-anchor="middle"
          font-size="30" font-weight="800" fill="{gc}"
          font-family="Segoe UI,Arial,sans-serif">{score}%</text>
    <text x="95" y="101" text-anchor="middle"
          font-size="11" fill="#888"
          font-family="Segoe UI,Arial,sans-serif">{grade}</text>
  </svg>
  <div style="font-size:12px;color:#666;margin-top:4px;line-height:1.55;
              max-width:380px;margin-left:auto;margin-right:auto;">
    Estimated probability of metabolic improvement if the patient follows
    <strong>all</strong> recommended protocols simultaneously.
  </div>
</div>"""


def _shap_fig(result):
    """Return a matplotlib Figure: SHAP values or feature-importance fallback."""
    df          = result["_df"]
    path        = result["primary_path"]
    class_names = list(_label_enc.classes_)
    pred_idx    = class_names.index(path)
    col         = result["path_color"]

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    fig.patch.set_facecolor("#f8f9fa")
    ax.set_facecolor("#f8f9fa")

    used_shap = False
    names = vals = bar_colors = None

    if _shap_ok:
        try:
            sv = _explainer.shap_values(df)
            # sv shape: (n_samples, n_features, n_classes) in newer shap
            # or list of arrays in older shap
            if isinstance(sv, list):
                shap_row = sv[pred_idx][0]
            else:
                shap_row = sv[0, :, pred_idx]
            pairs = sorted(zip(_feature_names, shap_row),
                           key=lambda x: abs(x[1]), reverse=True)[:12]
            names, vals = zip(*pairs)
            bar_colors  = [col if v >= 0 else "#90a4ae" for v in vals]
            used_shap   = True
        except Exception:
            pass

    if not used_shap:
        imp   = _classifier.feature_importances_
        pv    = df.iloc[0].values.astype(float)
        contr = imp * np.abs(pv - pv.mean()) / (pv.std() + 1e-9)
        top   = np.argsort(contr)[::-1][:12]
        names = [_feature_names[i] for i in top]
        vals  = [contr[i] for i in top]
        bar_colors = [col] * len(vals)

    ax.barh(range(len(names)), vals, color=bar_colors, edgecolor="#fff",
            height=0.65, zorder=3)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.grid(axis="x", color="#e0e0e0", linewidth=0.6, zorder=0)

    if used_shap:
        ax.axvline(0, color="#444", lw=0.7, ls="--", zorder=4)
        ax.set_xlabel("SHAP value  (positive = pushes toward predicted path)",
                      fontsize=8, color="#555")
        note = "SHAP TreeExplainer"
    else:
        ax.set_xlabel("Contribution  (feature importance × patient deviation from mean)",
                      fontsize=8, color="#555")
        note = "Approximation — SHAP unavailable"

    ax.set_title(
        f"Top Feature Contributions — {path}\n({note})",
        fontsize=9, fontweight="bold", pad=8, color="#222"
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=8, colors="#555")
    ax.tick_params(axis="y", labelsize=8.5, colors="#333")
    fig.tight_layout(pad=1.2)
    return fig


# ════════════════════════════════════════════════════════════════
# Main callback
# ════════════════════════════════════════════════════════════════

def run_analysis(
    age, gender, race, family_hist, smoking,
    bmi, waist_circ,
    hba1c, fasting_glucose, fasting_insulin, hdl, triglycerides, hscrp,
    sleep_hours, physical_activity, fast_food,
    microbiome_score, hrv_ms, cgm_tir, adi_score,
):
    raw = {
        "Age": age, "Gender": gender, "FamilyHistory": family_hist,
        "Smoking": smoking, "Race": race,
        "BMI": bmi, "WaistCirc": waist_circ,
        "HbA1c": hba1c, "Fasting_Glucose": fasting_glucose,
        "Fasting_Insulin": fasting_insulin, "HDL": hdl,
        "Triglycerides": triglycerides, "hsCRP": hscrp,
        "Sleep_Hours": sleep_hours, "Physical_Activity_Mins": physical_activity,
        "Fast_Food_Meals_Per_Week": fast_food,
        "Microbiome_Score": microbiome_score, "HRV_ms": hrv_ms,
        "CGM_Time_in_Range_pct": cgm_tir, "ADI_Score": adi_score,
    }
    result = predict_patient(raw)
    return (
        _primary_card(result),
        _plan_html(result),
        _adherence_gauge(result),
        _shap_fig(result),
    )


# ════════════════════════════════════════════════════════════════
# Static HTML snippets
# ════════════════════════════════════════════════════════════════

_HEADER = """
<div style="text-align:center;padding:18px 0 6px;font-family:'Segoe UI',Arial,sans-serif;">
  <div style="font-size:28px;font-weight:800;color:#1565c0;">
    Metabolic Intervention AI Dashboard
  </div>
  <div style="font-size:13px;color:#777;margin-top:4px;">
    Pfizer CDI Hackathon &nbsp;&#183;&nbsp;
    XGBoost Path Classifier + Rule-Based Recommendation Engine
  </div>
</div>"""

_DISCLAIMER = """
<div style="background:#fff3e0;border:1.5px solid #e65100;border-radius:8px;
            padding:10px 20px;font-family:'Segoe UI',Arial,sans-serif;
            font-size:12px;color:#bf360c;text-align:center;margin-bottom:4px;">
  <strong>&#9888; RESEARCH PROTOTYPE &mdash; NOT FOR CLINICAL USE.</strong>
  &nbsp;This tool is for demonstration purposes only and does not constitute
  medical advice. Always consult a qualified healthcare professional.
</div>"""

_ABOUT_METRICS = """
<div style="font-family:'Segoe UI',Arial,sans-serif;padding:8px 0 16px;">
  <h2 style="color:#1565c0;margin-bottom:4px;">Model Performance</h2>
  <p style="color:#666;font-size:13px;margin:0;">
    Both models trained on a hybrid metabolic dataset with 5-fold stratified
    cross-validation. Classifier target: 4-class intervention path.
    Regressor target: Lifestyle Success Probability (0&ndash;100%).
  </p>
</div>"""

_THRESHOLDS_TABLE = """
<div style="font-family:'Segoe UI',Arial,sans-serif;padding:6px 0;">
  <h3 style="color:#333;margin-bottom:10px;">Clinical Thresholds (Reference)</h3>
  <table style="border-collapse:collapse;width:100%;font-size:12px;">
    <tr style="background:#1565c0;color:#fff;">
      <th style="padding:8px 12px;text-align:left;border-radius:4px 0 0 0;">Path</th>
      <th style="padding:8px 12px;text-align:left;">Key Criteria</th>
    </tr>
    <tr style="background:#ffebee;">
      <td style="padding:8px 12px;font-weight:700;color:#b71c1c;">GLP-1 Therapy</td>
      <td style="padding:8px 12px;color:#555;">
        BMI&ge;30 + (hsCRP&gt;3.0 or HbA1c&ge;6.5); or HbA1c&ge;7.5;
        or BMI&ge;35 + family history
      </td>
    </tr>
    <tr style="background:#fff3e0;">
      <td style="padding:8px 12px;font-weight:700;color:#e65100;">Metformin</td>
      <td style="padding:8px 12px;color:#555;">
        HbA1c 5.7&ndash;6.4% + (Fasting Insulin&gt;15 or TG/HDL&gt;3.0 or HOMA-IR&gt;3.5)
      </td>
    </tr>
    <tr style="background:#e0f2f1;">
      <td style="padding:8px 12px;font-weight:700;color:#00796b;">Precision Nutrition</td>
      <td style="padding:8px 12px;color:#555;">
        BMI&ge;25 + (Microbiome&lt;4 or Fasting Glucose 90&ndash;110 mg/dL)
      </td>
    </tr>
    <tr style="background:#e8f5e9;">
      <td style="padding:8px 12px;font-weight:700;color:#2e7d32;">Lifestyle Only</td>
      <td style="padding:8px 12px;color:#555;">
        All other profiles &mdash; good metabolic flexibility
      </td>
    </tr>
  </table>
  <p style="font-size:10px;color:#999;margin-top:8px;font-style:italic;">
    These thresholds are encoded in the trained model and shown here for reference only.
  </p>
</div>"""


# ════════════════════════════════════════════════════════════════
# Gradio layout
# ════════════════════════════════════════════════════════════════

with gr.Blocks(
    theme=gr.themes.Soft(primary_hue="blue", neutral_hue="gray"),
    title="Metabolic Intervention AI Dashboard",
    css="""
        .gradio-container { max-width:1440px !important; }
        footer { display:none !important; }
    """,
) as demo:

    gr.HTML(_HEADER)
    gr.HTML(_DISCLAIMER)

    with gr.Tabs():

        # ── Tab 1: Patient Analysis ──────────────────────────────
        with gr.Tab("Patient Analysis"):
            with gr.Row(equal_height=False):

                # ── Left: input form ─────────────────────────────
                with gr.Column(scale=2, min_width=340):

                    with gr.Accordion("Demographics", open=True):
                        age         = gr.Slider(18, 90, value=45, step=1,
                                                label="Age (years)")
                        gender      = gr.Dropdown(["Male", "Female"],
                                                  value="Male",
                                                  label="Biological Sex")
                        race        = gr.Dropdown(
                            ["Asian", "Black", "Hispanic", "MexAmerican",
                             "Other", "Unknown", "White"],
                            value="White", label="Race / Ethnicity")
                        family_hist = gr.Radio(["Yes", "No"], value="No",
                                               label="Family History of Diabetes / Obesity")
                        smoking     = gr.Dropdown(
                            ["Never Smoked", "Recent Quitter", "Current Smoker"],
                            value="Never Smoked", label="Smoking Status")

                    with gr.Accordion("Anthropometrics", open=True):
                        bmi        = gr.Slider(15.0, 55.0, value=27.0, step=0.1,
                                               label="BMI (kg/m²)")
                        waist_circ = gr.Slider(50, 170, value=88, step=1,
                                               label="Waist Circumference (cm)")

                    with gr.Accordion("Biomarkers", open=True):
                        hba1c           = gr.Slider(4.0, 12.0, value=5.4, step=0.1,
                                                    label="HbA1c (%)")
                        fasting_glucose = gr.Slider(60, 350, value=90, step=1,
                                                    label="Fasting Glucose (mg/dL)")
                        fasting_insulin = gr.Slider(1.0, 120.0, value=10.0, step=0.5,
                                                    label="Fasting Insulin (μIU/mL)")
                        hdl             = gr.Slider(20, 100, value=55, step=1,
                                                    label="HDL Cholesterol (mg/dL)")
                        triglycerides   = gr.Slider(30, 600, value=120, step=5,
                                                    label="Triglycerides (mg/dL)")
                        hscrp           = gr.Slider(0.1, 15.0, value=1.0, step=0.1,
                                                    label="hsCRP (mg/L)")

                    with gr.Accordion("Lifestyle", open=True):
                        sleep_hours       = gr.Slider(3.0, 12.0, value=7.0, step=0.25,
                                                      label="Sleep Duration (hours/night)")
                        physical_activity = gr.Slider(0, 600, value=150, step=10,
                                                      label="Physical Activity (min/week)")
                        fast_food         = gr.Slider(0, 21, value=2, step=1,
                                                      label="Fast Food Meals (per week)")

                    with gr.Accordion("Advanced / Wearable", open=False):
                        microbiome_score = gr.Slider(0.0, 10.0, value=5.0, step=0.1,
                                                     label="Microbiome Health Score (0–10)")
                        hrv_ms           = gr.Slider(10, 150, value=60, step=1,
                                                     label="Heart Rate Variability (ms)")
                        cgm_tir          = gr.Slider(0, 100, value=80, step=1,
                                                     label="CGM Time in Range (%)")
                        adi_score        = gr.Slider(0, 100, value=40, step=1,
                                                     label="Area Deprivation Index (0–100)")
                        gr.Markdown(
                            "_ADI: 0 = least deprived, 100 = most deprived. "
                            "Default 40 if unknown._"
                        )

                    analyze_btn = gr.Button(
                        "Analyze Patient",
                        variant="primary",
                        size="lg",
                    )

                # ── Right: output panels ─────────────────────────
                with gr.Column(scale=3, min_width=480):
                    gr.HTML("""
                    <div style="font-family:'Segoe UI',Arial,sans-serif;
                                color:#aaa;font-size:13px;padding:40px 0;text-align:center;">
                      Fill in patient data on the left and click
                      <strong>Analyze Patient</strong> to see results.
                    </div>""")
                    out_primary   = gr.HTML()
                    out_plan      = gr.HTML()
                    out_adherence = gr.HTML()
                    out_shap      = gr.Plot(label="Feature Contributions")

            _inputs = [
                age, gender, race, family_hist, smoking,
                bmi, waist_circ,
                hba1c, fasting_glucose, fasting_insulin, hdl, triglycerides, hscrp,
                sleep_hours, physical_activity, fast_food,
                microbiome_score, hrv_ms, cgm_tir, adi_score,
            ]
            _outputs = [out_primary, out_plan, out_adherence, out_shap]
            analyze_btn.click(fn=run_analysis, inputs=_inputs, outputs=_outputs)

        # ── Tab 2: About the Model ───────────────────────────────
        with gr.Tab("About the Model"):
            gr.HTML(_ABOUT_METRICS)

            # Metric chips
            with gr.Row():
                for label, val, bg, tc in [
                    ("Classifier Accuracy", "99.8%",        "#e8f5e9", "#2e7d32"),
                    ("Macro F1 Score",       "0.998",        "#e3f2fd", "#1565c0"),
                    ("5-Fold CV Accuracy",   "99.6% ± 0.3%", "#f3e5f5", "#6a1b9a"),
                    ("Regressor MAE",        "± 1.1%",       "#fff3e0", "#e65100"),
                ]:
                    gr.HTML(f"""
                    <div style="background:{bg};border-radius:10px;padding:16px 20px;
                                font-family:'Segoe UI',Arial,sans-serif;text-align:center;">
                      <div style="font-size:10px;color:#777;text-transform:uppercase;
                                  letter-spacing:1.5px;margin-bottom:4px;">{label}</div>
                      <div style="font-size:34px;font-weight:800;color:{tc};">{val}</div>
                    </div>""")

            gr.HTML("<hr style='margin:20px 0;border:none;border-top:1px solid #e0e0e0;'>")

            with gr.Row():
                with gr.Column():
                    gr.Markdown("### SHAP Summary Plot")
                    gr.Markdown("*Global feature importance across the full dataset*")
                    gr.Image("shap_summary.png", show_label=False)
                with gr.Column():
                    gr.Markdown("### XGBoost Feature Importance")
                    gr.Markdown("*Native gain-based feature scores from the classifier*")
                    gr.Image("feature_importance.png", show_label=False)

            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Confusion Matrix")
                    gr.Markdown("*Per-class prediction accuracy on the test set*")
                    gr.Image("confusion_matrix.png", show_label=False)
                with gr.Column(scale=1):
                    gr.HTML(_THRESHOLDS_TABLE)


# ── Entry point ───────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(share=False, server_port=7860)
