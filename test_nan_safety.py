"""
test_nan_safety.py — Verify all 10 NaN/None risks are fixed.

Test cases:
  1. All four categoricals set to None  → no crash, warning badge data present,
                                          provided_features == 19 (29 - 10)
  2. Smoking=None only                  → provided_features == 28
  3. Race=None only                     → provided_features == 22 (29 - 7)
  4. HDL=0 via API                      → no ZeroDivisionError
  5. Fasting_Glucose=None via API       → no TypeError
  6. HRV_ms=float('nan') via API        → no crash, uses default 60
  7. Full valid patient (control)       → provided_features == 29, is_partial == False
"""
import sys, io, warnings
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

from predict import predict_patient

SEP = "-" * 65

def check(label, result, expected_provided, expected_partial, expected_missing=None):
    dc = result["data_completeness"]
    ok_provided = dc["provided_features"] == expected_provided
    ok_partial  = dc["is_partial"] == expected_partial
    ok_missing  = (expected_missing is None) or (set(dc["missing_fields"]) == set(expected_missing))
    # Confirm no NaN leaked into the df
    ok_no_nan   = not result["_df"].isnull().any().any()

    status = "PASS" if (ok_provided and ok_partial and ok_missing and ok_no_nan) else "FAIL"
    print(f"[{status}] {label}")
    print(f"       provided={dc['provided_features']}/{dc['total_features']}  "
          f"is_partial={dc['is_partial']}  "
          f"missing={dc['missing_fields']}")
    print(f"       path={result['primary_path']}  "
          f"confidence={result['confidence']:.1f}%  "
          f"NaN in df={result['_df'].isnull().any().any()}")
    if not ok_provided:
        print(f"       !! expected provided_features={expected_provided}, "
              f"got {dc['provided_features']}")
    if not ok_partial:
        print(f"       !! expected is_partial={expected_partial}, "
              f"got {dc['is_partial']}")
    if not ok_no_nan:
        print(f"       !! NaN detected in feature DataFrame!")
    return status == "PASS"

# ── Base patient (all numeric fields valid) ───────────────────────
BASE = {
    "Age": 45, "BMI": 27.0, "WaistCirc": 88,
    "HbA1c": 5.4, "Fasting_Glucose": 90, "Fasting_Insulin": 10.0,
    "HDL": 55, "Triglycerides": 120, "hsCRP": 1.0,
    "Sleep_Hours": 7.0, "Physical_Activity_Mins": 150,
    "Fast_Food_Meals_Per_Week": 2, "Microbiome_Score": 5.0,
    "HRV_ms": 60, "CGM_Time_in_Range_pct": 80, "ADI_Score": 40,
}

all_pass = True
print(SEP)
print("  NaN / None safety tests")
print(SEP)

# Test 1: All 4 categoricals None (Gender=1, FamilyHistory=1, Smoking=1, Race=7 = 10 features)
t1 = predict_patient({**BASE, "Gender": None, "Race": None,
                       "FamilyHistory": None, "Smoking": None})
all_pass &= check(
    "All 4 categoricals None → 19/29 features",
    t1, expected_provided=19, expected_partial=True,
    expected_missing=["Gender", "Race", "FamilyHistory", "Smoking"],
)
print()

# Test 2: Only Smoking None → 1 feature missing
t2 = predict_patient({**BASE, "Gender": "Female", "Race": "Black",
                       "FamilyHistory": "Yes", "Smoking": None})
all_pass &= check(
    "Smoking=None only → 28/29 features",
    t2, expected_provided=28, expected_partial=True,
    expected_missing=["Smoking"],
)
print()

# Test 3: Only Race None → 7 features missing
t3 = predict_patient({**BASE, "Gender": "Male", "Race": None,
                       "FamilyHistory": "No", "Smoking": "Never Smoked"})
all_pass &= check(
    "Race=None only → 22/29 features",
    t3, expected_provided=22, expected_partial=True,
    expected_missing=["Race"],
)
print()

# Test 4: HDL=0 via API (zero-division guard)
t4 = predict_patient({**BASE, "Gender": "Male", "Race": "White",
                       "FamilyHistory": "No", "Smoking": "Never Smoked",
                       "HDL": 0})
all_pass &= check(
    "HDL=0 via API → clamped to 1.0, no ZeroDivisionError",
    t4, expected_provided=29, expected_partial=False,
)
print()

# Test 5: Fasting_Glucose=None via API
t5 = predict_patient({**BASE, "Gender": "Male", "Race": "White",
                       "FamilyHistory": "No", "Smoking": "Never Smoked",
                       "Fasting_Glucose": None})
all_pass &= check(
    "Fasting_Glucose=None via API → uses default 90",
    t5, expected_provided=29, expected_partial=False,
)
print()

# Test 6: HRV_ms=NaN via API
t6 = predict_patient({**BASE, "Gender": "Male", "Race": "White",
                       "FamilyHistory": "No", "Smoking": "Never Smoked",
                       "HRV_ms": float("nan")})
all_pass &= check(
    "HRV_ms=NaN via API → uses default 60",
    t6, expected_provided=29, expected_partial=False,
)
print()

# Test 7: Fully valid patient (control — no imputation)
t7 = predict_patient({**BASE, "Gender": "Female", "Race": "Asian",
                       "FamilyHistory": "Yes", "Smoking": "Current Smoker"})
all_pass &= check(
    "Fully valid patient → 29/29, no warning",
    t7, expected_provided=29, expected_partial=False,
    expected_missing=[],
)
print()

# Test 8: Partial data badge content check (test 1's result)
print(SEP)
print("  Badge content check (from Test 1 — all 4 categoricals None)")
print(SEP)
dc = t1["data_completeness"]
assert dc["provided_features"] == 19
assert dc["total_features"] == 29
assert dc["is_partial"] is True
assert set(dc["missing_fields"]) == {"Gender", "Race", "FamilyHistory", "Smoking"}
print(f"  provided_features : {dc['provided_features']}")
print(f"  total_features    : {dc['total_features']}")
print(f"  is_partial        : {dc['is_partial']}")
print(f"  missing_fields    : {dc['missing_fields']}")
print(f"  [PASS] Badge data is correct")
print()

print(SEP)
if all_pass:
    print("  ALL TESTS PASSED")
else:
    print("  SOME TESTS FAILED — see details above")
print(SEP)
