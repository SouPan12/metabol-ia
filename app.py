"""
app.py — Metabol-IA Dashboard
Gradio clinical decision-support tool for the Pfizer CDI Hackathon.
Deploy to Hugging Face Spaces (sdk: gradio).
"""
import warnings
warnings.filterwarnings("ignore")

import os
import base64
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

# ── Pre-build SHAP explainer once at startup ─────────────────────
print("Initialising SHAP explainer ...")
try:
    _explainer = shap.TreeExplainer(_classifier)
    _shap_ok   = True
    print("  SHAP explainer ready.")
except Exception as _shap_err:
    _shap_ok = False
    print(f"  SHAP unavailable ({_shap_err}) -- using feature_importances_ fallback.")

# ── Load logo once at startup ────────────────────────────────────
def _b64_img(path: str, max_height: int = 140) -> str:
    """
    Load an image, resize it so its height <= max_height (2× display
    size for retina), and return a base64-encoded PNG string.
    Resizing is critical for large source files: a raw 6 MB PNG becomes
    ~8 MB of base64 which Gradio's HTML sanitiser truncates; a 140 px
    tall thumbnail is ~40-80 KB and renders reliably.
    """
    if not os.path.exists(path):
        return ""
    try:
        from PIL import Image
        import io as _io
        img = Image.open(path).convert("RGBA")
        w, h = img.size
        if h > max_height:
            new_w = max(1, int(w * max_height / h))
            img = img.resize((new_w, max_height), Image.LANCZOS)
        buf = _io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        return base64.b64encode(buf.getvalue()).decode()
    except Exception as e:
        print(f"  Logo load failed: {e}")
        return ""

_LOGO_B64 = _b64_img("logo.png")


# ════════════════════════════════════════════════════════════════
# Display constants
# ════════════════════════════════════════════════════════════════

PATH_LIGHT = {
    "Lifestyle & Sleep Coaching Only":           "#e8f5e9",
    "Precision Nutrition + Behavioral Coaching": "#e0f2f1",
    "Metformin + Low-Carb Nutrition":            "#fff3e0",
    "GLP-1 Therapy + Intensive Lifestyle":       "#ffebee",
}

PILLAR_META = {
    "diet":     ("Dietary Protocol",    "#1565c0"),
    "sleep":    ("Sleep Protocol",      "#4527a0"),
    "stress":   ("Stress & Behavioral", "#00695c"),
    "activity": ("Physical Activity",   "#bf360c"),
}

# Plain-language versions of every Level-2 protocol
_PROTOCOL_PLAIN = {
    "Mediterranean":              "Follow a Mediterranean diet rich in vegetables, olive oil, and fish",
    "Keto / Very Low-Carb":       "Try a low-carb or ketogenic eating pattern for 8-12 weeks",
    "Time-Restricted Eating":     "Limit eating to an 8-hour window each day (e.g. 11 am - 7 pm)",
    "Low-Fat / High-Fiber":       "Choose high-fibre, low-fat foods and cut processed carbohydrates",
    "Anti-inflammatory Med":      "Adopt an anti-inflammatory Mediterranean diet to reduce inflammation",
    "Microbiome Repair":          "Eat fermented foods and fibre-rich vegetables daily to support gut health",
    "CBT-I (in-person)":          "Work with a sleep therapist to rebuild healthy sleep patterns",
    "Digital CBT-I":              "Use a guided sleep improvement app (CBT-I) for 6 weeks",
    "CBT-I + telephone support":  "Try a CBT-I sleep programme with weekly phone coaching",
    "Sleep Hygiene Education":    "Aim for 7-9 hours of sleep and keep a consistent bedtime every night",
    "CBT for Emotional Eating":   "Work with a therapist to break the stress-eating cycle",
    "Mindfulness (MBSR)":         "Practice 10-15 minutes of mindfulness or breathing exercises daily",
    "Stress Management Coaching": "Build daily habits around relaxation, journalling, or outdoor time",
    "General Lifestyle Coaching": "Focus on consistent habits: regular meals, good sleep, and movement",
    "Walking Program":            "Start with a 20-minute daily walk and build up gradually each week",
    "Structured 150min/week":     "Aim for 30 minutes of brisk walking or cycling, 5 days a week",
    "Structured 200min/week":     "Aim for 40 minutes of moderate exercise most days of the week",
    "Strength + HIIT":            "Add 2 strength training or HIIT sessions per week alongside cardio",
    "Community-Adapted Program":  "Join a community walking group or try home-based exercise videos",
}

# One-sentence friendly plan descriptions per path
_PATH_PLAN_SENTENCES = {
    "Lifestyle & Sleep Coaching Only":
        "Your personalised plan focuses on improving sleep quality and reducing stress through evidence-based coaching.",
    "Precision Nutrition + Behavioral Coaching":
        "Your personalised plan centres on targeted nutrition changes and lifestyle coaching to restore metabolic balance.",
    "Metformin + Low-Carb Nutrition":
        "Your personalised plan combines Metformin medication with a low-carbohydrate diet and targeted lifestyle changes.",
    "GLP-1 Therapy + Intensive Lifestyle":
        "Your personalised plan combines a GLP-1 medication with intensive lifestyle support for meaningful weight and metabolic improvement.",
}

# Vital area definitions: name → (dependency fields, threshold function)
# Dependency fields are raw input keys; if any were in missing_vitals → skip area.
def _area_signal(area: str, vitals: dict):
    """Return (emoji, label, bg_color, text_color) for a vital area."""
    G = ("&#128994;", "Healthy",    "#e8f5e9", "#2e7d32")
    A = ("&#128993;", "Borderline", "#fff8e1", "#f57f17")
    R = ("&#128308;", "Elevated",   "#ffebee", "#c62828")

    v = vitals
    if area == "Blood Sugar":
        if v["HbA1c"] >= 6.5 or v["Fasting_Glucose"] >= 126:   return R
        if v["HbA1c"] >= 5.7 or v["Fasting_Glucose"] >= 100:   return A
        return G
    if area == "Insulin Sensitivity":
        if v["HOMA_IR"] > 3.5:  return ("&#128308;", "Resistant",  "#ffebee", "#c62828")
        if v["HOMA_IR"] > 2.0:  return ("&#128993;", "Borderline", "#fff8e1", "#f57f17")
        return ("&#128994;", "Sensitive", "#e8f5e9", "#2e7d32")
    if area == "Inflammation":
        if v["hsCRP"] > 3.0:   return R
        if v["hsCRP"] > 1.0:   return A
        return G
    if area == "Sleep Quality":
        if v["Sleep_Hours"] < 6:   return R
        if v["Sleep_Hours"] < 7:   return A
        return G
    if area == "Physical Activity":
        if v["Physical_Activity_Mins"] < 75:   return R
        if v["Physical_Activity_Mins"] < 150:  return A
        return G
    if area == "Gut Health":
        if v["Microbiome_Score"] < 4:   return R
        if v["Microbiome_Score"] < 7:   return A
        return G
    if area == "Stress / HRV":
        if v["HRV_ms"] < 40:   return R
        if v["HRV_ms"] < 60:   return A
        return G
    return G

# area name → required raw fields (any missing → skip area)
_AREA_DEPS = {
    "Blood Sugar":         ["HbA1c", "Fasting_Glucose"],
    "Insulin Sensitivity": ["Fasting_Glucose", "Fasting_Insulin"],
    "Inflammation":        ["hsCRP"],
    "Sleep Quality":       ["Sleep_Hours"],
    "Physical Activity":   ["Physical_Activity_Mins"],
    "Gut Health":          ["Microbiome_Score"],
    "Stress / HRV":        ["HRV_ms"],
}

_AREA_SUBTITLES = {
    "Blood Sugar":         "HbA1c + fasting glucose",
    "Insulin Sensitivity": "HOMA-IR index",
    "Inflammation":        "hsCRP marker",
    "Sleep Quality":       "hours per night",
    "Physical Activity":   "minutes per week",
    "Gut Health":          "microbiome score",
    "Stress / HRV":        "heart rate variability",
}

# How many of the 29 model features each optional NM field contributes.
# ADI_Score is NOT a model feature (engine only) → 0.
_NM_FEATURE_COUNTS: dict = {
    "WaistCirc":              1,
    "Fasting_Insulin":        1,
    "hsCRP":                  1,
    "Sleep_Hours":            1,
    "Physical_Activity_Mins": 1,
    "Fast_Food_Meals_Per_Week": 1,
    "Microbiome_Score":       1,
    "HRV_ms":                 1,
    "CGM_Time_in_Range_pct":  1,
    "ADI_Score":              0,
}

# Human-readable display labels for ALL possible missing-field names
# (both categorical dropdowns and NM-checkbox fields).
_ALL_MISSING_LABELS: dict = {
    # categoricals
    "Gender":               "Biological Sex",
    "Race":                 "Race / Ethnicity",
    "FamilyHistory":        "Family History",
    "Smoking":              "Smoking Status",
    # NM-checkbox optionals
    "WaistCirc":            "Waist Circumference",
    "Fasting_Insulin":      "Fasting Insulin",
    "hsCRP":                "hsCRP",
    "Sleep_Hours":          "Sleep Duration",
    "Physical_Activity_Mins": "Physical Activity",
    "Fast_Food_Meals_Per_Week": "Fast Food intake",
    "Microbiome_Score":     "Microbiome Score",
    "HRV_ms":               "Heart Rate Variability",
    "CGM_Time_in_Range_pct": "CGM Time in Range",
    "ADI_Score":            "Area Deprivation Index",
}


# ════════════════════════════════════════════════════════════════
# Enhancement 2 — Branding header
# ════════════════════════════════════════════════════════════════

def _make_header() -> str:
    logo_tag = ""
    if _LOGO_B64:
        logo_tag = (
            f'<img src="data:image/png;base64,{_LOGO_B64}" '
            f'style="height:70px;margin-right:22px;flex-shrink:0;">'
        )
    return f"""
<div style="display:flex;align-items:center;padding:16px 0 8px;
            font-family:'Segoe UI',Arial,sans-serif;flex-wrap:wrap;gap:8px;">
  {logo_tag}
  <div>
    <div style="font-size:34px;font-weight:900;color:#1565c0;
                letter-spacing:-1px;line-height:1.1;">Metabol-IA</div>
    <div style="font-size:14px;color:#444;font-weight:600;margin-top:3px;">
      Precision Metabolic Care &mdash; A Novel AI Copilot for Clinicians
    </div>
    <div style="font-size:12px;color:#888;margin-top:2px;font-style:italic;">
      Replacing trial-and-error medicine with a predictive treatment switchboard
    </div>
  </div>
</div>"""


# ════════════════════════════════════════════════════════════════
# HTML builders — Primary card, Plan, Adherence, SHAP
# ════════════════════════════════════════════════════════════════

def _conf_bars(all_conf: dict, predicted: str) -> str:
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
    provided = dc["provided_features"]
    total    = dc["total_features"]
    if not dc["is_partial"]:
        return (
            f'<div style="font-size:11px;color:#2e7d32;font-weight:600;margin-top:8px;">'
            f'&#10003; Complete data &mdash; prediction based on all {total} model parameters'
            f'</div>'
        )
    missing_str = ", ".join(
        _ALL_MISSING_LABELS.get(f, f) for f in dc["missing_fields"]
    )
    return (
        f'<div style="font-size:11px;color:#b71c1c;font-weight:600;'
        f'background:#fff8e1;border:1px solid #ffe082;border-radius:5px;'
        f'padding:5px 10px;margin-top:8px;">'
        f'&#9888; Partial data &mdash; prediction based on {provided}/{total} '
        f'model parameters. Missing: {missing_str}. Interpret with caution.'
        f'</div>'
    )


def _primary_card(result: dict) -> str:
    path  = result["primary_path"]
    col   = result["path_color"]
    light = PATH_LIGHT[path]
    conf  = result["confidence"]
    prob  = result["initial_probability"]
    prob_txt = f"{prob:.1f}%" if prob is not None else "N/A &mdash; pharmacotherapy indicated"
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


def _plan_html(result: dict) -> str:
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
        d_str = f"+{delta}%" if delta > 0 else (f"{delta}%" if delta < 0 else "&#177;0%")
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
        <div style="width:{min(pers,100)}%;background:{col};height:100%;border-radius:4px;"></div>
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


def _adherence_gauge(result: dict) -> str:
    score   = result["combined_adherence"]
    col     = result["path_color"]
    pct     = score / 100.0
    arc_len = 251.3
    dash    = pct * arc_len

    if score >= 60:   grade, gc = "Good outlook", "#2e7d32"
    elif score >= 40: grade, gc = "Moderate",     "#e65100"
    else:             grade, gc = "Challenging",  "#b71c1c"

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
    <text x="95" y="86" text-anchor="middle" font-size="30" font-weight="800"
          fill="{gc}" font-family="Segoe UI,Arial,sans-serif">{score}%</text>
    <text x="95" y="101" text-anchor="middle" font-size="11" fill="#888"
          font-family="Segoe UI,Arial,sans-serif">{grade}</text>
  </svg>
  <div style="font-size:12px;color:#666;margin-top:4px;line-height:1.55;
              max-width:380px;margin-left:auto;margin-right:auto;">
    Estimated probability of metabolic improvement if the patient follows
    <strong>all</strong> recommended protocols simultaneously.
  </div>
</div>"""


def _shap_fig(result: dict):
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
            shap_row = sv[0, :, pred_idx] if not isinstance(sv, list) else sv[pred_idx][0]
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
        ax.set_xlabel("Contribution  (feature importance x patient deviation from mean)",
                      fontsize=8, color="#555")
        note = "Approximation -- SHAP unavailable"

    ax.set_title(f"Top Feature Contributions -- {path}\n({note})",
                 fontsize=9, fontweight="bold", pad=8, color="#222")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=8, colors="#555")
    ax.tick_params(axis="y", labelsize=8.5, colors="#333")
    fig.tight_layout(pad=1.2)
    return fig


# ════════════════════════════════════════════════════════════════
# Enhancement 3 — Digital Phenotype card
# ════════════════════════════════════════════════════════════════

def _metabolic_summary(vitals: dict, missing_vitals: list) -> str:
    """One plain-language sentence about the patient's metabolic state."""
    mv = set(missing_vitals)
    parts = []

    # Blood sugar assessment
    if "HbA1c" not in mv and "Fasting_Glucose" not in mv:
        hba1c = vitals["HbA1c"]
        gluc  = vitals["Fasting_Glucose"]
        if hba1c >= 6.5 or gluc >= 126:
            parts.append("high blood sugar levels consistent with diabetes")
        elif hba1c >= 5.7 or gluc >= 100:
            parts.append("borderline blood sugar levels in the pre-diabetes range")
        else:
            parts.append("healthy blood sugar control")

    # Insulin resistance
    if "Fasting_Glucose" not in mv and "Fasting_Insulin" not in mv:
        if vitals["HOMA_IR"] > 3.5:
            parts.append("significant insulin resistance")
        elif vitals["HOMA_IR"] > 2.0:
            parts.append("early signs of insulin resistance")

    # Inflammation
    if "hsCRP" not in mv:
        if vitals["hsCRP"] > 3.0:
            parts.append("high systemic inflammation")
        elif vitals["hsCRP"] > 1.0:
            parts.append("mild inflammation")

    if not parts:
        return "Based on the available measurements, your metabolic profile is being assessed."

    if len(parts) == 1:
        return f"Your body shows {parts[0]}."
    if len(parts) == 2:
        return f"Your body shows {parts[0]} alongside {parts[1]}."
    return f"Your body shows {parts[0]}, {parts[1]}, and {parts[2]}."


def _phenotype_card(result: dict) -> str:
    vitals         = result["vitals"]
    missing_vitals = set(result["data_completeness"]["missing_vitals"])
    path           = result["primary_path"]
    col            = result["path_color"]
    plan           = result["lifestyle_plan"]

    # ── Determine which areas to show ────────────────────────────
    visible_areas = []
    for area, deps in _AREA_DEPS.items():
        if not any(d in missing_vitals for d in deps):
            visible_areas.append(area)

    # ── Plain-language metabolic summary ─────────────────────────
    summary = _metabolic_summary(vitals, list(missing_vitals))

    # ── Traffic-light indicators ──────────────────────────────────
    if visible_areas:
        indicator_html = "<div style=\"display:flex;flex-wrap:wrap;gap:10px;margin:14px 0;\">"
        for area in visible_areas:
            emoji_code, label, bg, tc = _area_signal(area, vitals)
            subtitle = _AREA_SUBTITLES.get(area, "")
            indicator_html += f"""
<div style="background:{bg};border-radius:10px;padding:10px 14px;
            min-width:130px;text-align:center;flex:1;">
  <div style="font-size:22px;">{emoji_code}</div>
  <div style="font-size:13px;font-weight:700;color:{tc};margin-top:2px;">{label}</div>
  <div style="font-size:11px;font-weight:700;color:#333;margin-top:1px;">{area}</div>
  <div style="font-size:10px;color:#888;margin-top:1px;">{subtitle}</div>
</div>"""
        indicator_html += "</div>"
    else:
        indicator_html = ""

    # Incomplete data note
    incomplete_note = ""
    if len(visible_areas) < 4:
        incomplete_note = """
<div style="font-size:12px;color:#888;font-style:italic;margin:8px 0;">
  Add more measurements for a complete phenotype profile.
</div>"""

    # ── Friendly plan sentence ────────────────────────────────────
    plan_sentence = _PATH_PLAN_SENTENCES.get(path, "Your personalised plan has been tailored to your metabolic profile.")

    # ── Top 3 lifestyle actions (lowest personalized_rate = most room to improve) ──
    sorted_pillars = sorted(plan.items(), key=lambda x: x[1]["personalized_rate"])[:3]
    actions_html = ""
    for _, rec in sorted_pillars:
        plain = _PROTOCOL_PLAIN.get(rec["protocol"], rec["protocol"])
        actions_html += f"""
<div style="display:flex;align-items:flex-start;gap:10px;margin:6px 0;">
  <div style="color:{col};font-size:16px;font-weight:700;flex-shrink:0;
              margin-top:1px;">&#10003;</div>
  <div style="font-size:14px;color:#333;line-height:1.4;">{plain}</div>
</div>"""

    return f"""
<div style="background:#fff;border-radius:14px;padding:22px 26px;
            box-shadow:0 4px 18px rgba(0,0,0,0.12);margin-top:14px;
            font-family:'Segoe UI',Arial,sans-serif;">

  <!-- Header -->
  <div style="display:flex;align-items:center;gap:10px;margin-bottom:4px;">
    <span style="font-size:22px;">&#129516;</span>
    <div style="font-size:17px;font-weight:800;color:#1565c0;">
      Patient Digital Phenotype</div>
  </div>
  <div style="font-size:11px;color:#aaa;margin-bottom:14px;
              border-bottom:1px solid #eee;padding-bottom:10px;">
    A plain-language summary of this patient's metabolic health &mdash; designed to be shared with the patient.
  </div>

  <!-- Summary sentence -->
  <div style="font-size:15px;color:#333;line-height:1.6;margin-bottom:4px;
              font-weight:500;">
    {summary}
  </div>

  <!-- Traffic lights -->
  {indicator_html}
  {incomplete_note}

  <!-- Plan sentence -->
  <div style="background:#f5f5f5;border-radius:8px;padding:12px 16px;margin:14px 0;">
    <div style="font-size:11px;font-weight:700;color:#666;text-transform:uppercase;
                letter-spacing:1px;margin-bottom:4px;">Your Personalised Plan</div>
    <div style="font-size:14px;color:#333;line-height:1.5;">{plan_sentence}</div>
  </div>

  <!-- Top 3 actions -->
  <div style="font-size:11px;font-weight:700;color:#666;text-transform:uppercase;
              letter-spacing:1px;margin-bottom:6px;">Your Top Actions</div>
  {actions_html}

</div>"""


# ════════════════════════════════════════════════════════════════
# Main prediction callback
# ════════════════════════════════════════════════════════════════

def run_analysis(
    age, gender, race, family_hist, smoking,
    bmi,
    waist_circ,        nm_waist_circ,
    hba1c, fasting_glucose,
    fasting_insulin,   nm_fasting_insulin,
    hdl, triglycerides,
    hscrp,             nm_hscrp,
    sleep_hours,       nm_sleep_hours,
    physical_activity, nm_physical_activity,
    fast_food,         nm_fast_food,
    microbiome_score,  nm_microbiome_score,
    hrv_ms,            nm_hrv_ms,
    cgm_tir,           nm_cgm_tir,
    adi_score,         nm_adi_score,
):
    # Build raw dict — pass None for every NM-ticked optional field.
    # predict.py _sanitise() handles None → clinical default + missing_vitals flag.
    raw = {
        "Age": age, "Gender": gender, "FamilyHistory": family_hist,
        "Smoking": smoking, "Race": race,
        "BMI": bmi,
        "WaistCirc":              None if nm_waist_circ        else waist_circ,
        "HbA1c": hba1c, "Fasting_Glucose": fasting_glucose,
        "Fasting_Insulin":        None if nm_fasting_insulin   else fasting_insulin,
        "HDL": hdl, "Triglycerides": triglycerides,
        "hsCRP":                  None if nm_hscrp             else hscrp,
        "Sleep_Hours":            None if nm_sleep_hours       else sleep_hours,
        "Physical_Activity_Mins": None if nm_physical_activity else physical_activity,
        "Fast_Food_Meals_Per_Week": None if nm_fast_food       else fast_food,
        "Microbiome_Score":       None if nm_microbiome_score  else microbiome_score,
        "HRV_ms":                 None if nm_hrv_ms            else hrv_ms,
        "CGM_Time_in_Range_pct":  None if nm_cgm_tir           else cgm_tir,
        "ADI_Score":              None if nm_adi_score          else adi_score,
    }

    result = predict_patient(raw)

    # Augment data_completeness with NM-checkbox info.
    # predict.py already counted categorical missing features;
    # here we subtract the NM-ticked optional feature counts.
    nm_map = {
        "WaistCirc":              nm_waist_circ,
        "Fasting_Insulin":        nm_fasting_insulin,
        "hsCRP":                  nm_hscrp,
        "Sleep_Hours":            nm_sleep_hours,
        "Physical_Activity_Mins": nm_physical_activity,
        "Fast_Food_Meals_Per_Week": nm_fast_food,
        "Microbiome_Score":       nm_microbiome_score,
        "HRV_ms":                 nm_hrv_ms,
        "CGM_Time_in_Range_pct":  nm_cgm_tir,
        "ADI_Score":              nm_adi_score,
    }
    nm_missing = [f for f, ticked in nm_map.items() if ticked]
    nm_feat_cost = sum(_NM_FEATURE_COUNTS[f] for f in nm_missing)

    dc = result["data_completeness"]
    dc["provided_features"] = max(0, dc["provided_features"] - nm_feat_cost)
    dc["missing_fields"]    = dc["missing_fields"] + nm_missing
    dc["is_partial"]        = dc["is_partial"] or bool(nm_missing)

    return (
        _primary_card(result),
        _plan_html(result),
        _adherence_gauge(result),
        _shap_fig(result),
        _phenotype_card(result),
    )


# ════════════════════════════════════════════════════════════════
# Static HTML snippets
# ════════════════════════════════════════════════════════════════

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
      <th style="padding:8px 12px;text-align:left;">Path</th>
      <th style="padding:8px 12px;text-align:left;">Key Criteria</th>
    </tr>
    <tr style="background:#ffebee;">
      <td style="padding:8px 12px;font-weight:700;color:#b71c1c;">GLP-1 Therapy</td>
      <td style="padding:8px 12px;color:#555;">
        BMI&ge;30 + (hsCRP&gt;3.0 or HbA1c&ge;6.5); or HbA1c&ge;7.5;
        or BMI&ge;35 + family history</td>
    </tr>
    <tr style="background:#fff3e0;">
      <td style="padding:8px 12px;font-weight:700;color:#e65100;">Metformin</td>
      <td style="padding:8px 12px;color:#555;">
        HbA1c 5.7&ndash;6.4% + (Fasting Insulin&gt;15 or TG/HDL&gt;3.0 or HOMA-IR&gt;3.5)</td>
    </tr>
    <tr style="background:#e0f2f1;">
      <td style="padding:8px 12px;font-weight:700;color:#00796b;">Precision Nutrition</td>
      <td style="padding:8px 12px;color:#555;">
        BMI&ge;25 + (Microbiome&lt;4 or Fasting Glucose 90&ndash;110 mg/dL)</td>
    </tr>
    <tr style="background:#e8f5e9;">
      <td style="padding:8px 12px;font-weight:700;color:#2e7d32;">Lifestyle Only</td>
      <td style="padding:8px 12px;color:#555;">
        All other profiles &mdash; good metabolic flexibility</td>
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
    title="Metabol-IA",
    css="""
        .gradio-container { max-width:1440px !important; }
        footer { display:none !important; }
    """,
) as demo:

    gr.HTML(_make_header())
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
                                                  value="Male", label="Biological Sex")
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
                        nm_waist_circ = gr.Checkbox(
                            label="Not measured / unavailable", value=False)

                    with gr.Accordion("Biomarkers", open=True):
                        hba1c           = gr.Slider(4.0, 12.0, value=5.4, step=0.1,
                                                    label="HbA1c (%)")
                        fasting_glucose = gr.Slider(60, 350, value=90, step=1,
                                                    label="Fasting Glucose (mg/dL)")
                        fasting_insulin = gr.Slider(1.0, 120.0, value=10.0, step=0.5,
                                                    label="Fasting Insulin (μIU/mL)")
                        nm_fasting_insulin = gr.Checkbox(
                            label="Not measured / unavailable", value=False)
                        hdl             = gr.Slider(20, 100, value=55, step=1,
                                                    label="HDL Cholesterol (mg/dL)")
                        triglycerides   = gr.Slider(30, 600, value=120, step=5,
                                                    label="Triglycerides (mg/dL)")
                        hscrp           = gr.Slider(0.1, 15.0, value=1.0, step=0.1,
                                                    label="hsCRP (mg/L)")
                        nm_hscrp        = gr.Checkbox(
                            label="Not measured / unavailable", value=False)

                    with gr.Accordion("Lifestyle", open=True):
                        sleep_hours = gr.Slider(3.0, 12.0, value=7.0, step=0.25,
                                                label="Sleep Duration (hours/night)")
                        nm_sleep_hours = gr.Checkbox(
                            label="Not measured / unavailable", value=False)
                        physical_activity = gr.Slider(0, 600, value=150, step=10,
                                                      label="Physical Activity (min/week)")
                        nm_physical_activity = gr.Checkbox(
                            label="Not measured / unavailable", value=False)
                        fast_food = gr.Slider(0, 21, value=2, step=1,
                                              label="Fast Food Meals (per week)")
                        nm_fast_food = gr.Checkbox(
                            label="Not measured / unavailable", value=False)

                    with gr.Accordion("Advanced / Wearable", open=False):
                        microbiome_score = gr.Slider(0.0, 10.0, value=5.0, step=0.1,
                                                     label="Microbiome Health Score (0–10)")
                        nm_microbiome_score = gr.Checkbox(
                            label="Not measured / unavailable", value=False)
                        hrv_ms = gr.Slider(10, 150, value=60, step=1,
                                           label="Heart Rate Variability (ms)")
                        nm_hrv_ms = gr.Checkbox(
                            label="Not measured / unavailable", value=False)
                        cgm_tir = gr.Slider(0, 100, value=80, step=1,
                                            label="CGM Time in Range (%)")
                        nm_cgm_tir = gr.Checkbox(
                            label="Not measured / unavailable", value=False)
                        adi_score = gr.Slider(0, 100, value=40, step=1,
                                              label="Area Deprivation Index (0–100)")
                        nm_adi_score = gr.Checkbox(
                            label="Not measured / unavailable", value=False)
                        gr.Markdown(
                            "_ADI: 0 = least deprived, 100 = most deprived. "
                            "Default 40 if unknown._"
                        )

                    analyze_btn = gr.Button("Analyze Patient", variant="primary", size="lg")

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
                    out_phenotype = gr.HTML()

            # ── Wire NM checkboxes → disable/enable sliders ──────
            _nm_pairs = [
                (nm_waist_circ,        waist_circ),
                (nm_fasting_insulin,   fasting_insulin),
                (nm_hscrp,             hscrp),
                (nm_sleep_hours,       sleep_hours),
                (nm_physical_activity, physical_activity),
                (nm_fast_food,         fast_food),
                (nm_microbiome_score,  microbiome_score),
                (nm_hrv_ms,            hrv_ms),
                (nm_cgm_tir,           cgm_tir),
                (nm_adi_score,         adi_score),
            ]
            for nm_cb, slider in _nm_pairs:
                nm_cb.change(
                    fn=lambda checked: gr.update(interactive=not checked),
                    inputs=[nm_cb],
                    outputs=[slider],
                )

            _inputs = [
                age, gender, race, family_hist, smoking,
                bmi,
                waist_circ,        nm_waist_circ,
                hba1c, fasting_glucose,
                fasting_insulin,   nm_fasting_insulin,
                hdl, triglycerides,
                hscrp,             nm_hscrp,
                sleep_hours,       nm_sleep_hours,
                physical_activity, nm_physical_activity,
                fast_food,         nm_fast_food,
                microbiome_score,  nm_microbiome_score,
                hrv_ms,            nm_hrv_ms,
                cgm_tir,           nm_cgm_tir,
                adi_score,         nm_adi_score,
            ]
            _outputs = [out_primary, out_plan, out_adherence, out_shap, out_phenotype]
            analyze_btn.click(fn=run_analysis, inputs=_inputs, outputs=_outputs)

        # ── Tab 2: About the Model ───────────────────────────────
        with gr.Tab("About the Model"):
            gr.HTML(_ABOUT_METRICS)

            with gr.Row():
                for label, val, bg, tc in [
                    ("Classifier Accuracy", "99.8%",        "#e8f5e9", "#2e7d32"),
                    ("Macro F1 Score",       "0.998",        "#e3f2fd", "#1565c0"),
                    ("5-Fold CV Accuracy",   "99.6% ± 0.3%", "#f3e5f5", "#6a1b9a"),
                    ("Regressor MAE",        "± 1.1%",  "#fff3e0", "#e65100"),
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
