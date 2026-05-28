"""
test_enhancements.py — Enhancement 4 verification.

Runs:
  1. Healthy patient       → expects Lifestyle & Sleep Coaching Only
  2. Severe patient        → expects GLP-1 Therapy + Intensive Lifestyle
  3. Prediabetic patient   → expects Metformin + Low-Carb Nutrition
  4. Partial-data patient  → Microbiome, HRV, Sleep all None
     - Paths must be unchanged vs full-data equivalents
     - Digital Phenotype renders with only available areas
     - Areas shown: Blood Sugar, Insulin Sensitivity, Inflammation, Physical Activity
     - Missing areas: Gut Health, Stress/HRV, Sleep Quality
"""
import sys, io, warnings
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

from predict import predict_patient

SEP  = "=" * 65
SEP2 = "-" * 65

def section(title):
    print(f"\n{SEP}\n  {title}\n{SEP2}")

def check(label, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {label}" + (f"  ({detail})" if detail else ""))
    return cond

# ─── Patient profiles ─────────────────────────────────────────────

HEALTHY = {
    "Age": 34, "Gender": "Female", "FamilyHistory": "No",
    "Smoking": "Never Smoked", "Race": "White",
    "BMI": 23.4, "WaistCirc": 76,
    "HbA1c": 5.1, "Fasting_Glucose": 84, "Fasting_Insulin": 7,
    "HDL": 62, "Triglycerides": 88, "hsCRP": 0.6,
    "Sleep_Hours": 5.2, "Physical_Activity_Mins": 90,
    "Fast_Food_Meals_Per_Week": 4, "Microbiome_Score": 8.5,
    "HRV_ms": 25, "CGM_Time_in_Range_pct": 92, "ADI_Score": 28,
}

SEVERE = {
    "Age": 58, "Gender": "Male", "FamilyHistory": "Yes",
    "Smoking": "Current Smoker", "Race": "Hispanic",
    "BMI": 37.2, "WaistCirc": 118,
    "HbA1c": 7.4, "Fasting_Glucose": 148, "Fasting_Insulin": 28,
    "HDL": 34, "Triglycerides": 280, "hsCRP": 4.8,
    "Sleep_Hours": 5.0, "Physical_Activity_Mins": 30,
    "Fast_Food_Meals_Per_Week": 7, "Microbiome_Score": 2.5,
    "HRV_ms": 28, "CGM_Time_in_Range_pct": 54, "ADI_Score": 72,
}

PREDIABETIC = {
    "Age": 49, "Gender": "Male", "FamilyHistory": "Yes",
    "Smoking": "Recent Quitter", "Race": "White",
    "BMI": 29.8, "WaistCirc": 98,
    "HbA1c": 6.2, "Fasting_Glucose": 112, "Fasting_Insulin": 20,
    "HDL": 40, "Triglycerides": 185, "hsCRP": 1.9,
    "Sleep_Hours": 6.8, "Physical_Activity_Mins": 100,
    "Fast_Food_Meals_Per_Week": 3, "Microbiome_Score": 6.0,
    "HRV_ms": 50, "CGM_Time_in_Range_pct": 71, "ADI_Score": 35,
}

# Partial-data: Microbiome, HRV, Sleep all None
PARTIAL = {
    "Age": 49, "Gender": "Male", "FamilyHistory": "Yes",
    "Smoking": "Recent Quitter", "Race": "White",
    "BMI": 29.8, "WaistCirc": 98,
    "HbA1c": 6.2, "Fasting_Glucose": 112, "Fasting_Insulin": 20,
    "HDL": 40, "Triglycerides": 185, "hsCRP": 1.9,
    "Sleep_Hours": None,           # missing
    "Physical_Activity_Mins": 100,
    "Fast_Food_Meals_Per_Week": 3,
    "Microbiome_Score": None,      # missing
    "HRV_ms": None,                # missing
    "CGM_Time_in_Range_pct": 71, "ADI_Score": 35,
}

all_pass = True

# ─── Test 1: Healthy ──────────────────────────────────────────────
section("TEST 1 — Healthy patient")
r1 = predict_patient(HEALTHY)
all_pass &= check("Path = Lifestyle & Sleep Coaching Only",
                  r1["primary_path"] == "Lifestyle & Sleep Coaching Only",
                  r1["primary_path"])
all_pass &= check("Confidence >= 90%",
                  r1["confidence"] >= 90, f"{r1['confidence']:.1f}%")
all_pass &= check("initial_probability is not None (lifestyle path)",
                  r1["initial_probability"] is not None)
all_pass &= check("No diet pillar (Path-1 rule)",
                  "diet" not in r1["lifestyle_plan"])
all_pass &= check("data_completeness is_partial = False",
                  not r1["data_completeness"]["is_partial"])
# Phenotype: all 7 areas should be visible (no missing vitals)
mv1 = r1["data_completeness"]["missing_vitals"]
all_pass &= check("No missing vitals", mv1 == [], str(mv1))
# Vitals dict present and populated
all_pass &= check("vitals dict present with HOMA_IR",
                  "HOMA_IR" in r1["vitals"])
# Blood Sugar area should be green (healthy)
bs_hba1c = r1["vitals"]["HbA1c"]
all_pass &= check(f"Blood Sugar: HbA1c={bs_hba1c} < 5.7 (green expected)",
                  bs_hba1c < 5.7, f"{bs_hba1c}")
print(f"  Plan sentence: \"{r1['lifestyle_plan'].keys()}\"")
print()

# ─── Test 2: Severe (GLP-1) ───────────────────────────────────────
section("TEST 2 — Severe patient (GLP-1)")
r2 = predict_patient(SEVERE)
all_pass &= check("Path = GLP-1 Therapy + Intensive Lifestyle",
                  r2["primary_path"] == "GLP-1 Therapy + Intensive Lifestyle",
                  r2["primary_path"])
all_pass &= check("initial_probability is None (pharma path)",
                  r2["initial_probability"] is None)
all_pass &= check("pharmacotherapy block present",
                  r2["pharmacotherapy"] is not None)
all_pass &= check("Diet pillar present (Path 2/3/4 rule)",
                  "diet" in r2["lifestyle_plan"])
all_pass &= check("is_partial = False (all data provided)",
                  not r2["data_completeness"]["is_partial"])
# HOMA_IR should be high (severe patient)
homa2 = r2["vitals"]["HOMA_IR"]
all_pass &= check(f"HOMA_IR={homa2:.1f} > 5 (resistant range expected)",
                  homa2 > 5, f"{homa2:.2f}")
print()

# ─── Test 3: Prediabetic (Metformin) ─────────────────────────────
section("TEST 3 — Prediabetic patient (Metformin)")
r3 = predict_patient(PREDIABETIC)
all_pass &= check("Path = Metformin + Low-Carb Nutrition",
                  r3["primary_path"] == "Metformin + Low-Carb Nutrition",
                  r3["primary_path"])
all_pass &= check("Confidence >= 70%",
                  r3["confidence"] >= 70, f"{r3['confidence']:.1f}%")
all_pass &= check("initial_probability is None (pharma path)",
                  r3["initial_probability"] is None)
all_pass &= check("Diet pillar present",
                  "diet" in r3["lifestyle_plan"])
all_pass &= check("Pharmacotherapy contains Metformin",
                  "Metformin" in r3["pharmacotherapy"]["drug"])
print()

# ─── Test 4: Partial data (Microbiome, HRV, Sleep = None) ─────────
section("TEST 4 — Partial data (Microbiome + HRV + Sleep = None)")
r4 = predict_patient(PARTIAL)

# Path should match PREDIABETIC (same clinical inputs, only wearables missing)
all_pass &= check("Path unchanged vs full-data equivalent",
                  r4["primary_path"] == r3["primary_path"],
                  r4["primary_path"])

# Missing vitals
mv4 = set(r4["data_completeness"]["missing_vitals"])
all_pass &= check("missing_vitals contains Sleep_Hours",     "Sleep_Hours"    in mv4)
all_pass &= check("missing_vitals contains Microbiome_Score","Microbiome_Score" in mv4)
all_pass &= check("missing_vitals contains HRV_ms",          "HRV_ms"         in mv4)
all_pass &= check("is_partial = False (no categorical missing)",
                  not r4["data_completeness"]["is_partial"])
print(f"  missing_vitals: {sorted(mv4)}")

# Visible phenotype areas
from app import _AREA_DEPS
visible = [a for a, deps in _AREA_DEPS.items()
           if not any(d in mv4 for d in deps)]
hidden  = [a for a, deps in _AREA_DEPS.items()
           if any(d in mv4 for d in deps)]
all_pass &= check("Blood Sugar visible",       "Blood Sugar"         in visible)
all_pass &= check("Insulin Sensitivity visible","Insulin Sensitivity" in visible)
all_pass &= check("Inflammation visible",      "Inflammation"        in visible)
all_pass &= check("Physical Activity visible", "Physical Activity"   in visible)
all_pass &= check("Sleep Quality hidden",      "Sleep Quality"       in hidden)
all_pass &= check("Gut Health hidden",         "Gut Health"          in hidden)
all_pass &= check("Stress / HRV hidden",       "Stress / HRV"        in hidden)
all_pass &= check("Exactly 4 visible areas (at threshold, no incomplete note)",
                  len(visible) == 4, str(visible))
print(f"  Visible: {visible}")
print(f"  Hidden:  {hidden}")

# Phenotype card renders without crashing
from app import _phenotype_card
card = _phenotype_card(r4)
all_pass &= check("Phenotype card renders (non-empty HTML)",
                  len(card) > 100)
all_pass &= check("Card does NOT contain 'Gut Health'",
                  "Gut Health" not in card)
all_pass &= check("Card does NOT contain 'Sleep Quality'",
                  "Sleep Quality" not in card)
all_pass &= check("Card contains 'Blood Sugar'",
                  "Blood Sugar" in card)
print()

# ─── Final summary ────────────────────────────────────────────────
print(SEP)
if all_pass:
    print("  ALL TESTS PASSED")
else:
    print("  SOME TESTS FAILED -- see details above")
print(SEP)
