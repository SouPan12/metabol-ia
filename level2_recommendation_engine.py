"""
===================================================================
LEVEL 2 — RECOMMENDATION ENGINE
Continues the output of Level 1 (XGBoost path classifier).

PATH → PILLARS mapping (which lifestyle pillars apply per path):
  Path 1 (Lifestyle & Sleep Coaching Only):
      → Sleep + Stress + Activity     (NO specific diet — patient
        already has good biomarkers, only needs habit improvement)

  Path 2 (Precision Nutrition + Behavioral Coaching):
      → Diet + Sleep + Stress + Activity   (diet is the centerpiece)

  Path 3 (Metformin + Low-Carb Nutrition):
      → Drug + Diet + Sleep + Stress + Activity

  Path 4 (GLP-1 Therapy + Intensive Lifestyle):
      → Drug + Diet + Sleep + Stress + Activity

Each recommendation has:
  • base_success_rate: from clinical trials literature
  • personalized_rate: adjusted for this specific patient's profile
  • clinical_rationale: WHY this was chosen

Combined adherence: estimated success if ALL recommendations followed.
===================================================================
"""

# ── Path → Pillars configuration ─────────────────────────────────
PATH_PILLARS = {
    "Lifestyle & Sleep Coaching Only":
        ["sleep", "stress", "activity"],

    "Precision Nutrition + Behavioral Coaching":
        ["diet", "sleep", "stress", "activity"],

    "Metformin + Low-Carb Nutrition":
        ["diet", "sleep", "stress", "activity"],

    "GLP-1 Therapy + Intensive Lifestyle":
        ["diet", "sleep", "stress", "activity"],
}

# ── BASE SUCCESS RATES FROM CLINICAL TRIALS LITERATURE ───────────
# Each tuple: (rate, citation_short)
BASE_RATES = {
    # Diet
    "Mediterranean":              (65, "PREDIMED-Plus 2019"),
    "Keto / Very Low-Carb":       (72, "HKD Trial 2024"),
    "Time-Restricted Eating":     (58, "TRE Meta-analysis 2025"),
    "Low-Fat / High-Fiber":       (50, "DPP Trial"),
    "Anti-inflammatory Med":      (62, "PREDIMED + CRP studies"),
    "Microbiome Repair":          (60, "Zoe / DayTwo studies"),

    # Sleep
    "CBT-I (in-person)":          (60, "Morin 2006 / Mitchell 2012"),
    "Digital CBT-I":              (50, "Horsch 2015"),
    "CBT-I + telephone support":  (75, "Smartphone CBT-I RCT 2023"),
    "Sleep Hygiene Education":    (35, "AASM guidelines"),

    # Stress / Behavioral
    "CBT for Emotional Eating":   (55, "CBT obesity literature"),
    "Mindfulness (MBSR)":         (50, "MBSR meta-analyses"),
    "Stress Management Coaching": (52, "General behavioral literature"),
    "General Lifestyle Coaching": (45, "Standard care"),

    # Activity
    "Structured 150min/week":     (50, "ACSM / Cal Poly RCT"),
    "Structured 200min/week":     (65, "Exercise Duration Trial 2005"),
    "Strength + HIIT":            (70, "ACSM 2023 guidelines"),
    "Walking Program":            (45, "Sedentary adult studies"),
    "Community-Adapted Program":  (55, "SDOH-adapted interventions"),
}


# =================================================================
# DIET RECOMMENDATION
# =================================================================
def recommend_diet(patient):
    """Returns: (protocol_name, personalized_rate, rationale)"""
    homa    = patient.get("HOMA_IR", 2.0)
    tg_hdl  = patient.get("TG_HDL_Ratio", 2.0)
    micro   = patient.get("Microbiome_Score", 5.0)
    hsCRP   = patient.get("hsCRP", 1.0)
    hba1c   = patient.get("HbA1c", 5.4)
    bmi     = patient.get("BMI", 28)
    adi     = patient.get("ADI_Score", 40)

    # ─── Decision logic ─────────────────────────────────────────
    if homa > 3.5 and tg_hdl > 3.0:
        protocol = "Keto / Very Low-Carb"
        rationale = (f"Severe insulin resistance (HOMA-IR={homa:.1f}) and "
                     f"high TG/HDL ratio ({tg_hdl:.1f}) → ketogenic protocol "
                     f"shown to outperform low-fat by 4-5% weight loss "
                     f"(HKD Trial 2024).")

    elif micro < 4 and hsCRP > 2:
        protocol = "Microbiome Repair"
        rationale = (f"Gut dysbiosis (Microbiome={micro:.1f}) + inflammation "
                     f"(hsCRP={hsCRP:.1f}) → anti-inflammatory protocol with "
                     f"fermented foods & prebiotics.")

    elif hsCRP > 2 and micro >= 4:
        protocol = "Anti-inflammatory Med"
        rationale = (f"Elevated inflammation (hsCRP={hsCRP:.1f}) without "
                     f"dysbiosis → Mediterranean anti-inflammatory pattern.")

    elif hba1c >= 5.7 and hba1c < 6.5:
        protocol = "Time-Restricted Eating"
        rationale = (f"Prediabetic HbA1c ({hba1c:.1f}%) → 16:8 TRE improves "
                     f"glucose & insulin sensitivity (TRE Meta-analysis 2025).")

    elif tg_hdl <= 2.5 and homa <= 2.5:
        protocol = "Low-Fat / High-Fiber"
        rationale = (f"Good metabolic flexibility (HOMA-IR={homa:.1f}) → "
                     f"low-fat diet works well for this phenotype.")

    else:
        protocol = "Mediterranean"
        rationale = ("Balanced profile → Mediterranean diet "
                     "(PREDIMED-Plus: 30% CV risk reduction).")

    # ─── Personalization ────────────────────────────────────────
    base, citation = BASE_RATES[protocol]
    score = base

    # Penalties / bonuses
    if adi > 70:                         score -= 12   # food access barrier
    if patient.get("Fast_Food_Meals_Per_Week", 3) >= 6:  score -= 10
    if patient.get("Age", 50) > 65:      score -= 5
    if homa > 5:                         score -= 8
    if micro >= 7:                       score += 5    # healthy gut helps
    if patient.get("Sleep_Hours", 7) >= 7: score += 3  # rested = better adherence

    score = max(15, min(95, score))
    return {
        "protocol":          protocol,
        "base_rate":         base,
        "personalized_rate": score,
        "rationale":         rationale,
        "citation":          citation,
    }


# =================================================================
# SLEEP RECOMMENDATION
# =================================================================
def recommend_sleep(patient):
    sleep = patient.get("Sleep_Hours", 7)
    hrv   = patient.get("HRV_ms", 60)
    adi   = patient.get("ADI_Score", 40)

    if sleep < 5:
        protocol = "CBT-I (in-person)"
        rationale = (f"Severe sleep deprivation ({sleep:.1f}h) → in-person CBT-I "
                     f"strongly indicated. Insufficient sleep blocks weight loss.")
    elif sleep < 6 and hrv < 40:
        protocol = "CBT-I + telephone support"
        rationale = (f"Poor sleep ({sleep:.1f}h) + high stress (HRV={hrv}ms) → "
                     f"app-based CBT-I with coaching (77% remission rate).")
    elif sleep < 6:
        protocol = "Digital CBT-I"
        rationale = (f"Mild sleep deficit ({sleep:.1f}h) → digital CBT-I sufficient.")
    elif 6 <= sleep < 7:
        protocol = "Sleep Hygiene Education"
        rationale = (f"Borderline sleep ({sleep:.1f}h) → sleep hygiene + tracking.")
    else:
        protocol = "Sleep Hygiene Education"
        rationale = (f"Adequate sleep ({sleep:.1f}h) → maintenance plan.")

    base, citation = BASE_RATES[protocol]
    score = base

    # Personalization
    if hrv < 30:                         score -= 10
    if hrv >= 60:                        score += 5
    if adi > 70:                         score -= 8   # harder to access therapy
    if patient.get("Age", 50) < 40:      score += 5   # young = better outcomes
    if patient.get("Smoking_Status") == "Current Smoker": score -= 5

    score = max(15, min(95, score))
    return {
        "protocol":          protocol,
        "base_rate":         base,
        "personalized_rate": score,
        "rationale":         rationale,
        "citation":          citation,
    }


# =================================================================
# STRESS / BEHAVIORAL RECOMMENDATION
# =================================================================
def recommend_stress(patient):
    hrv   = patient.get("HRV_ms", 60)
    ff    = patient.get("Fast_Food_Meals_Per_Week", 3)
    bmi   = patient.get("BMI", 28)
    adi   = patient.get("ADI_Score", 40)

    if hrv < 30 and ff > 5:
        protocol = "CBT for Emotional Eating"
        rationale = (f"High stress (HRV={hrv}ms) + high fast-food intake "
                     f"({ff}/week) → classic emotional eating pattern. "
                     f"CBT addresses the root cause.")
    elif hrv < 40:
        protocol = "Mindfulness (MBSR)"
        rationale = (f"Chronic stress (HRV={hrv}ms) → MBSR reduces cortisol "
                     f"& improves emotional regulation.")
    elif bmi > 30:
        protocol = "Stress Management Coaching"
        rationale = (f"BMI {bmi:.1f} + moderate stress → structured stress "
                     f"management to prevent emotional eating relapse.")
    else:
        protocol = "General Lifestyle Coaching"
        rationale = "Low stress markers → general coaching for habit reinforcement."

    base, citation = BASE_RATES[protocol]
    score = base

    # Personalization
    if adi > 70:                         score -= 10
    if patient.get("Smoking_Status") == "Current Smoker": score -= 8
    if patient.get("Sleep_Hours", 7) >= 7: score += 5
    if patient.get("Age", 50) > 60:      score += 3   # better adherence in older

    score = max(15, min(95, score))
    return {
        "protocol":          protocol,
        "base_rate":         base,
        "personalized_rate": score,
        "rationale":         rationale,
        "citation":          citation,
    }


# =================================================================
# ACTIVITY RECOMMENDATION
# =================================================================
def recommend_activity(patient):
    pa     = patient.get("Physical_Activity_Mins", 100)
    bmi    = patient.get("BMI", 28)
    age    = patient.get("Age", 50)
    adi    = patient.get("ADI_Score", 40)

    if adi > 75:
        protocol = "Community-Adapted Program"
        rationale = (f"High ADI ({adi:.0f}) → community-based walking groups "
                     f"or home-based exercise (no gym membership needed).")
    elif pa < 60 and bmi > 30:
        protocol = "Walking Program"
        rationale = (f"Sedentary ({pa} min/week) + obese (BMI {bmi:.1f}) → "
                     f"start gradual walking to avoid injury & dropout.")
    elif pa < 150:
        protocol = "Structured 150min/week"
        rationale = (f"Below ACSM threshold ({pa} min/week) → reach 150 min "
                     f"baseline; only 50% of sedentary adults adhere.")
    elif bmi > 28 and age < 60:
        protocol = "Strength + HIIT"
        rationale = (f"Active baseline + BMI {bmi:.1f} → add resistance "
                     f"training to preserve muscle during weight loss.")
    else:
        protocol = "Structured 200min/week"
        rationale = ("Solid activity baseline → increase to 200+ min/week "
                     "for long-term weight maintenance.")

    base, citation = BASE_RATES[protocol]
    score = base

    # Personalization
    if age > 65:                         score -= 5
    if bmi > 35:                         score -= 8   # mobility barrier
    if patient.get("HRV_ms", 60) >= 60:  score += 5
    if patient.get("Sleep_Hours", 7) >= 7: score += 5
    if patient.get("Smoking_Status") == "Current Smoker": score -= 8

    score = max(15, min(95, score))
    return {
        "protocol":          protocol,
        "base_rate":         base,
        "personalized_rate": score,
        "rationale":         rationale,
        "citation":          citation,
    }


# =================================================================
# COMBINED ADHERENCE SCORE
# Estimates probability of success if ALL recommendations followed
# Uses the SAME penalty logic as our Level 1 success probability
# =================================================================
def combined_adherence_score(patient, recommendations):
    """
    Starts from average of individual scores, then applies whole-patient
    modifiers (same logic as Level 1 Lifestyle_Success_Probability).
    """
    individual_scores = [r["personalized_rate"] for r in recommendations.values()]
    avg_individual = sum(individual_scores) / len(individual_scores)

    # Bonus for synergy: doing ALL pillars together is more effective
    # than the average suggests (lifestyle interventions compound)
    synergy_bonus = 8

    score = avg_individual + synergy_bonus

    # Whole-patient modifiers
    homa = patient.get("HOMA_IR", 2.0)
    if homa > 4:                          score -= 12
    elif homa > 2.5:                      score -= 5

    if patient.get("Sleep_Hours", 7) < 5:  score -= 10
    if patient.get("HRV_ms", 60) < 30:     score -= 8

    if patient.get("Fast_Food_Meals_Per_Week", 3) >= 6: score -= 8

    if patient.get("ADI_Score", 40) > 75:  score -= 7

    if patient.get("Microbiome_Score", 5) < 3: score -= 5

    if patient.get("Smoking_Status") == "Current Smoker": score -= 5

    # Positive: young + supportive environment
    if patient.get("Age", 50) <= 40:       score += 5
    if patient.get("Physical_Activity_Mins", 100) >= 150: score += 5

    return int(max(10, min(95, score)))


# =================================================================
# MAIN ENTRY POINT — call this after Level 1 XGBoost prediction
# =================================================================
def generate_full_recommendation(patient_dict, primary_path, initial_probability):
    """
    Parameters
    ----------
    patient_dict : dict     All patient features (Age, BMI, HbA1c, etc.)
    primary_path : str      Output of XGBoost (one of 4 paths)
    initial_probability : int  Lifestyle Success % from Level 1

    Returns
    -------
    dict with full structured recommendation (Outputs 1 + 2 + 3)
    """
    # Pharma component (if applicable)
    pharma = None
    if primary_path == "Metformin + Low-Carb Nutrition":
        pharma = {
            "drug": "Metformin 500mg BID titrating to 1000mg BID",
            "rationale": "Insulin resistance + prediabetic HbA1c (ADA Standards).",
        }
    elif primary_path == "GLP-1 Therapy + Intensive Lifestyle":
        pharma = {
            "drug": "Semaglutide (Wegovy/Ozempic) titrated to 2.4mg weekly",
            "rationale": ("Obesity + cardiometabolic risk (FDA-approved; SELECT "
                          "Trial showed 20% MACE reduction)."),
        }

    # Determine which pillars to generate based on path
    applicable_pillars = PATH_PILLARS.get(primary_path,
                                          ["diet", "sleep", "stress", "activity"])

    # Map pillar name → recommender function
    pillar_functions = {
        "diet":     recommend_diet,
        "sleep":    recommend_sleep,
        "stress":   recommend_stress,
        "activity": recommend_activity,
    }

    # Generate only the applicable lifestyle pillar recommendations
    recommendations = {
        pillar: pillar_functions[pillar](patient_dict)
        for pillar in applicable_pillars
    }

    # Combined adherence score
    combined = combined_adherence_score(patient_dict, recommendations)

    return {
        # ─── OUTPUT 1 (from Level 1) ────────────────────────────
        "primary_path":          primary_path,
        "initial_probability":   initial_probability,
        "pharmacotherapy":       pharma,

        # ─── OUTPUT 2 (4 pillars + individual scores) ───────────
        "lifestyle_plan":        recommendations,

        # ─── OUTPUT 3 (combined score) ──────────────────────────
        "combined_adherence":    combined,
    }


# =================================================================
# PRETTY PRINTER — for testing in the notebook
# =================================================================
def print_recommendation(result):
    print("=" * 65)
    print(f"  PRIMARY PATH:  {result['primary_path']}")
    print(f"  INITIAL SUCCESS PROB:  {result['initial_probability']}%")
    print("=" * 65)

    if result["pharmacotherapy"]:
        print(f"\n💊 PHARMACOTHERAPY")
        print(f"   Drug:     {result['pharmacotherapy']['drug']}")
        print(f"   Why:      {result['pharmacotherapy']['rationale']}")

    icons = {"diet": "🥗", "sleep": "😴", "stress": "🧘", "activity": "🏃"}
    titles = {"diet": "DIET", "sleep": "SLEEP", "stress": "STRESS/BEHAVIORAL",
              "activity": "PHYSICAL ACTIVITY"}

    print(f"\n📋 PERSONALIZED LIFESTYLE PLAN")
    print("─" * 65)
    for pillar, rec in result["lifestyle_plan"].items():
        print(f"\n{icons[pillar]} {titles[pillar]}")
        print(f"   Protocol:       {rec['protocol']}")
        print(f"   Base rate:      {rec['base_rate']}%  ({rec['citation']})")
        print(f"   Personalized:   {rec['personalized_rate']}%  "
              f"({'↑' if rec['personalized_rate'] > rec['base_rate'] else '↓' if rec['personalized_rate'] < rec['base_rate'] else '='}"
              f" {abs(rec['personalized_rate']-rec['base_rate'])} from base)")
        print(f"   Reasoning:      {rec['rationale']}")

    print("\n" + "═" * 65)
    print(f"  📊 COMBINED ADHERENCE SCORE: {result['combined_adherence']}%")
    print(f"     (estimated success if ALL recommendations followed together)")
    print("═" * 65)


# =================================================================
# DEMO — test with 3 different patient profiles
# =================================================================
if __name__ == "__main__":
    print("\n" + "█" * 65)
    print("█  DEMO: 3 DIFFERENT PATIENT PROFILES")
    print("█" * 65)

    # ─── Patient A: Severe metabolic syndrome → GLP-1 ─────────
    patient_A = {
        "Age": 55, "BMI": 35, "HbA1c": 7.2,
        "HOMA_IR": 5.5, "TG_HDL_Ratio": 4.2, "hsCRP": 4.5,
        "Microbiome_Score": 3.5, "HRV_ms": 32, "Sleep_Hours": 5.5,
        "Fast_Food_Meals_Per_Week": 6, "Physical_Activity_Mins": 60,
        "ADI_Score": 65, "Smoking_Status": "Current Smoker",
    }
    result_A = generate_full_recommendation(
        patient_A, "GLP-1 Therapy + Intensive Lifestyle", 28
    )
    print("\n\n👤 PATIENT A — Severe metabolic dysfunction")
    print_recommendation(result_A)

    # ─── Patient B: Prediabetic with insulin resistance → Metformin
    patient_B = {
        "Age": 48, "BMI": 28.5, "HbA1c": 6.1,
        "HOMA_IR": 3.8, "TG_HDL_Ratio": 3.2, "hsCRP": 1.8,
        "Microbiome_Score": 6.5, "HRV_ms": 55, "Sleep_Hours": 6.8,
        "Fast_Food_Meals_Per_Week": 3, "Physical_Activity_Mins": 120,
        "ADI_Score": 35, "Smoking_Status": "Never Smoked",
    }
    result_B = generate_full_recommendation(
        patient_B, "Metformin + Low-Carb Nutrition", 55
    )
    print("\n\n👤 PATIENT B — Prediabetic + insulin resistance")
    print_recommendation(result_B)

    # ─── Patient C: Mostly healthy, stressed → Lifestyle only
    patient_C = {
        "Age": 38, "BMI": 26, "HbA1c": 5.3,
        "HOMA_IR": 1.8, "TG_HDL_Ratio": 1.5, "hsCRP": 0.9,
        "Microbiome_Score": 8.5, "HRV_ms": 28, "Sleep_Hours": 5.0,
        "Fast_Food_Meals_Per_Week": 5, "Physical_Activity_Mins": 80,
        "ADI_Score": 30, "Smoking_Status": "Never Smoked",
    }
    result_C = generate_full_recommendation(
        patient_C, "Lifestyle & Sleep Coaching Only", 72
    )
    print("\n\n👤 PATIENT C — Stressed but biologically healthy")
    print_recommendation(result_C)
