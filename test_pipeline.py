"""
Step 2 test: run predict_patient() on 3 distinct profiles and print full output.
Verifies Path-1 no-diet rule on the healthy patient.
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

from predict import predict_patient, PHARMA_PATHS

SEP  = "=" * 65
SEP2 = "-" * 65

def print_result(label, raw, result):
    print(f"\n{SEP}")
    print(f"  PATIENT: {label}")
    print(SEP)
    print(f"  Primary Path    : {result['primary_path']}")
    print(f"  Confidence      : {result['confidence']:.1f}%")

    print(f"\n  All-class probabilities:")
    for path, pct in sorted(result["all_confidences"].items(), key=lambda x: -x[1]):
        marker = "  <<" if path == result["primary_path"] else ""
        print(f"    {pct:5.1f}%  {path}{marker}")

    if result["initial_probability"] is not None:
        print(f"\n  Lifestyle Success Probability : {result['initial_probability']}%")
    else:
        print(f"\n  Lifestyle Success Probability : N/A (pharmacotherapy indicated)")

    print(f"\n  Derived intermediates:")
    d = result["derived"]
    print(f"    HOMA-IR              = {d['HOMA_IR']}")
    print(f"    TG/HDL Ratio         = {d['TG_HDL_Ratio']}")
    print(f"    BMI adjusted         = {d['BMI_adjusted']}")
    print(f"    Metabolic Risk Score = {d['Metabolic_Risk_Score']}")

    if result["pharmacotherapy"]:
        p = result["pharmacotherapy"]
        print(f"\n  PHARMACOTHERAPY:")
        print(f"    Drug     : {p['drug']}")
        print(f"    Rationale: {p['rationale']}")

    print(f"\n  Lifestyle Plan pillars: {list(result['lifestyle_plan'].keys())}")
    for pillar, rec in result["lifestyle_plan"].items():
        print(f"\n  [{pillar.upper()}]")
        print(f"    Protocol       : {rec['protocol']}")
        print(f"    Base rate      : {rec['base_rate']}%  ({rec['citation']})")
        print(f"    Personalized   : {rec['personalized_rate']}%")
        print(f"    Rationale      : {rec['rationale']}")

    print(f"\n  Combined Adherence Score : {result['combined_adherence']}%")
    print(f"  (estimated success if ALL recommendations followed)\n")


# ─────────────────────────────────────────────────────────────────
# PATIENT 1 — Healthy young adult (should -> Lifestyle & Sleep)
# ─────────────────────────────────────────────────────────────────
patient_healthy = {
    "Age": 34, "Gender": "Female", "FamilyHistory": "No",
    "Smoking": "Never Smoked", "Race": "White",
    "BMI": 23.4, "WaistCirc": 76,
    "HbA1c": 5.1, "Fasting_Glucose": 84, "Fasting_Insulin": 7,
    "HDL": 62, "Triglycerides": 88,
    "hsCRP": 0.6,
    "Sleep_Hours": 5.2,          # poor sleep — key driver for Path 1
    "Physical_Activity_Mins": 90,
    "Fast_Food_Meals_Per_Week": 4,
    "Microbiome_Score": 8.5,
    "HRV_ms": 25,                # low HRV / high stress
    "CGM_Time_in_Range_pct": 92,
    "ADI_Score": 28,
}

# ─────────────────────────────────────────────────────────────────
# PATIENT 2 — Severe metabolic syndrome (should -> GLP-1)
# ─────────────────────────────────────────────────────────────────
patient_glp1 = {
    "Age": 58, "Gender": "Male", "FamilyHistory": "Yes",
    "Smoking": "Current Smoker", "Race": "Hispanic",
    "BMI": 37.2, "WaistCirc": 118,
    "HbA1c": 7.4, "Fasting_Glucose": 148, "Fasting_Insulin": 28,
    "HDL": 34, "Triglycerides": 280,
    "hsCRP": 4.8,
    "Sleep_Hours": 5.0,
    "Physical_Activity_Mins": 30,
    "Fast_Food_Meals_Per_Week": 7,
    "Microbiome_Score": 2.5,
    "HRV_ms": 28,
    "CGM_Time_in_Range_pct": 54,
    "ADI_Score": 72,
}

# ─────────────────────────────────────────────────────────────────
# PATIENT 3 — Prediabetic with insulin resistance (should -> Metformin)
# ─────────────────────────────────────────────────────────────────
patient_metformin = {
    "Age": 49, "Gender": "Male", "FamilyHistory": "Yes",
    "Smoking": "Recent Quitter", "Race": "White",
    "BMI": 29.8, "WaistCirc": 98,
    "HbA1c": 6.2, "Fasting_Glucose": 112, "Fasting_Insulin": 20,
    "HDL": 40, "Triglycerides": 185,
    "hsCRP": 1.9,
    "Sleep_Hours": 6.8,
    "Physical_Activity_Mins": 100,
    "Fast_Food_Meals_Per_Week": 3,
    "Microbiome_Score": 6.0,
    "HRV_ms": 50,
    "CGM_Time_in_Range_pct": 71,
    "ADI_Score": 35,
}

print("\nRunning 3-profile pipeline test...\n")

r1 = predict_patient(patient_healthy)
r2 = predict_patient(patient_glp1)
r3 = predict_patient(patient_metformin)

print_result("Healthy young adult  (expected -> Lifestyle & Sleep Coaching Only)", patient_healthy, r1)
print_result("Severe metabolic syndrome  (expected -> GLP-1 Therapy)", patient_glp1, r2)
print_result("Prediabetic + insulin resistance  (expected -> Metformin)", patient_metformin, r3)

# ─── Path-1 no-diet rule verification ────────────────────────────
print(SEP)
print("  PATH-1 NO-DIET RULE VERIFICATION")
print(SEP)
pillars_p1 = list(r1["lifestyle_plan"].keys())
assert r1["primary_path"] == "Lifestyle & Sleep Coaching Only", \
    f"Patient 1 did not land on Path 1 — got: {r1['primary_path']}"
assert "diet" not in pillars_p1, \
    f"VIOLATION: 'diet' found in Path-1 pillars: {pillars_p1}"
print(f"  Patient 1 path   : {r1['primary_path']}")
print(f"  Pillars returned : {pillars_p1}")
print(f"  'diet' present   : NO  [PASS]")

# ─── Pharma paths must show None success probability ─────────────
print(SEP2)
print("  PHARMA PATHS -> initial_probability = None VERIFICATION")
print(SEP2)
assert r2["initial_probability"] is None, "FAIL: GLP-1 path returned a success prob"
assert r3["initial_probability"] is None, "FAIL: Metformin path returned a success prob"
print(f"  GLP-1 patient initial_probability   : {r2['initial_probability']}  [PASS]")
print(f"  Metformin patient initial_probability: {r3['initial_probability']}  [PASS]")

print(f"\n[ALL ASSERTIONS PASSED] Pipeline is correct.\n")
