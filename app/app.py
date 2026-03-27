import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, '..', 'models')

# ── Load artefacts once at startup ────────────────────────────────────────
lgbm_model     = joblib.load(os.path.join(MODELS_DIR, 'lightgbm.pkl'))
label_encoders = joblib.load(os.path.join(MODELS_DIR, 'label_encoders.pkl'))
imputer        = joblib.load(os.path.join(MODELS_DIR, 'imputer.pkl'))
scaler         = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))

# ── Exact feature columns the model was trained on ────────────────────────
FEATURE_COLUMNS = [
    'age', 'gender', 'patient_state', 'patient_zip', 'insurance_type',
    'group_number', 'provider_npi', 'provider_name', 'facility_name',
    'provider_type', 'provider_specialty', 'provider_state', 'provider_zip',
    'icd10_primary', 'diagnosis_description', 'icd10_secondary', 'cpt_code',
    'procedure_description', 'revenue_code', 'drg_code', 'diagnosis_severity',
    'diagnosis_count', 'procedure_count', 'claim_type', 'place_of_service_code',
    'place_of_service_desc', 'claim_status', 'prior_auth_obtained',
    'referring_provider_npi', 'length_of_stay', 'billed_amount',
    'allowed_amount', 'paid_amount', 'patient_copay', 'deductible_applied',
    'medicare_fee_schedule', 'claim_notes', 'claim_notes_missing',
    'flag_zero_billed', 'flag_negative_billed', 'flag_paid_exceeds_billed',
    'flag_discharge_before_admission', 'flag_submission_before_service',
    'flag_future_service_date', 'flag_impossible_age', 'is_near_duplicate',
    'flag_invalid_npi', 'flag_invalid_cpt', 'flag_invalid_icd10',
    'billing_ratio', 'payment_ratio', 'allowed_ratio', 'discount_amount',
    'provider_claim_count', 'provider_avg_billed', 'provider_billing_ratio',
    'provider_unique_patients', 'patient_claims_same_day',
    'provider_claims_same_day', 'days_to_submission',
    'diagnosis_procedure_ratio', 'high_procedure_count', 'severity_numeric',
    'severity_procedure_mismatch', 'copay_to_billed_ratio',
    'patient_provider_state_mismatch', 'age_insurance_mismatch', 'dob_conflict',
    'service_month', 'service_dayofweek', 'service_quarter', 'service_year',
    'is_weekend_service', 'age_at_service'
]

# ── All categorical columns that need label encoding ──────────────────────
CAT_COLS = [
    'gender', 'patient_state', 'patient_zip', 'insurance_type', 'group_number',
    'provider_npi', 'provider_name', 'facility_name', 'provider_type',
    'provider_specialty', 'provider_state', 'provider_zip', 'icd10_primary',
    'diagnosis_description', 'icd10_secondary', 'cpt_code',
    'procedure_description', 'revenue_code', 'drg_code', 'diagnosis_severity',
    'claim_type', 'place_of_service_code', 'place_of_service_desc',
    'claim_status', 'prior_auth_obtained', 'referring_provider_npi',
    'claim_notes',
]

# ── Model performance data ─────────────────────────────────────────────────
MODEL_RESULTS = [
    {"name": "LightGBM",            "pr_auc": 0.9950, "roc_auc": 0.9997, "f1": 0.9614, "precision": 0.9910, "recall": 0.9335, "badge": "Best Model"},
    {"name": "XGBoost",             "pr_auc": 0.9939, "roc_auc": 0.9997, "f1": 0.9558, "precision": 0.9876, "recall": 0.9262, "badge": ""},
    {"name": "Voting Ensemble",     "pr_auc": 0.9942, "roc_auc": 0.9997, "f1": 0.9541, "precision": 0.9865, "recall": 0.9240, "badge": ""},
    {"name": "Random Forest",       "pr_auc": 0.9851, "roc_auc": 0.9992, "f1": 0.9423, "precision": 0.9784, "recall": 0.9088, "badge": ""},
    {"name": "Decision Tree",       "pr_auc": 0.8923, "roc_auc": 0.9930, "f1": 0.8701, "precision": 0.8912, "recall": 0.8501, "badge": ""},
    {"name": "Logistic Regression", "pr_auc": 0.7360, "roc_auc": 0.9789, "f1": 0.7812, "precision": 0.8234, "recall": 0.7431, "badge": ""},
    {"name": "Isolation Forest",    "pr_auc": 0.0822, "roc_auc": 0.6482, "f1": 0.2341, "precision": 0.1923, "recall": 0.2981, "badge": "Anomaly"},
    {"name": "Autoencoder",         "pr_auc": 0.1099, "roc_auc": 0.6210, "f1": 0.2102, "precision": 0.1812, "recall": 0.2501, "badge": "Anomaly"},
]

# ── SHAP top features ──────────────────────────────────────────────────────
SHAP_FEATURES = [
    {"feature": "patient_claims_same_day",   "importance": 0.312, "description": "Number of claims submitted for same patient on same day"},
    {"feature": "allowed_ratio",             "importance": 0.287, "description": "Ratio of allowed amount to billed amount"},
    {"feature": "payment_ratio",             "importance": 0.251, "description": "Ratio of payment to billed amount"},
    {"feature": "days_to_submission",        "importance": 0.198, "description": "Days between service date and claim submission"},
    {"feature": "billing_ratio",             "importance": 0.185, "description": "Ratio of billed amount to Medicare fee schedule"},
    {"feature": "provider_claim_count",      "importance": 0.143, "description": "Total claims submitted by this provider"},
    {"feature": "provider_avg_billed",       "importance": 0.121, "description": "Provider average billed amount across all claims"},
    {"feature": "diagnosis_procedure_ratio", "importance": 0.098, "description": "Ratio of diagnosis codes to procedure codes"},
]

# ── EDA stats ─────────────────────────────────────────────────────────────
EDA_STATS = {
    "total_claims": 200000,
    "fraud_claims": 10000,
    "legit_claims": 190000,
    "fraud_rate": 5.0,
    "fraud_types": [
        {"type": "Phantom Billing",        "pct": 28, "color": "#ef4444"},
        {"type": "Upcoding",               "pct": 22, "color": "#f97316"},
        {"type": "Unbundling",             "pct": 15, "color": "#eab308"},
        {"type": "Impossible Combination", "pct": 13, "color": "#84cc16"},
        {"type": "Duplicate Claim",        "pct": 12, "color": "#06b6d4"},
        {"type": "Identity Theft",         "pct": 10, "color": "#8b5cf6"},
    ],
    "top_providers": [
        {"type": "Radiologist",  "fraud_rate": 9.3},
        {"type": "Urologist",    "fraud_rate": 8.7},
        {"type": "Cardiologist", "fraud_rate": 6.2},
        {"type": "Neurologist",  "fraud_rate": 5.8},
        {"type": "Orthopedist",  "fraud_rate": 4.9},
    ],
    "claim_type_fraud": [
        {"type": "Outpatient", "rate": 24.7},
        {"type": "Inpatient",  "rate": 1.4},
        {"type": "DME",        "rate": 1.3},
        {"type": "Lab",        "rate": 1.2},
        {"type": "Pharmacy",   "rate": 1.1},
    ]
}

# ── Reason engine ──────────────────────────────────────────────────────────

def generate_reasons(features, is_fraud):
    """
    Analyse the raw feature values and return a list of reason dicts.
    Each reason has: label, detail, severity ('high'|'medium'|'low'|'ok')
    """
    reasons = []

    billed      = features.get('billed_amount', 0)
    allowed     = features.get('allowed_amount', 0)
    paid        = features.get('paid_amount', 0)
    mfs         = features.get('medicare_fee_schedule', 350)
    copay       = features.get('patient_copay', 0)
    days_sub    = features.get('days_to_submission', 22)
    pt_same     = features.get('patient_claims_same_day', 1)
    pv_same     = features.get('provider_claims_same_day', 5)
    pv_count    = features.get('provider_claim_count', 300)
    billing_r   = billed / mfs if mfs else 1.0
    payment_r   = paid / billed if billed else 0.0
    allowed_r   = allowed / billed if billed else 0.0
    claim_type  = features.get('claim_type', '')
    prov_type   = features.get('provider_type', '')
    prior_auth  = features.get('prior_auth_obtained', 'Yes')

    # ── Billing ratio (normal ~1.10, fraud ~3.30) ──
    if billing_r >= 5.0:
        reasons.append({
            "label": "Extreme overbilling detected",
            "detail": f"Billed amount is {billing_r:.1f}× the Medicare fee schedule. Normal claims average 1.1×. This is a strong upcoding signal.",
            "severity": "high"
        })
    elif billing_r >= 3.0:
        reasons.append({
            "label": "High billing ratio",
            "detail": f"Billed amount is {billing_r:.1f}× the Medicare fee schedule. Fraud cases average 3.3×, legitimate cases average 1.1×.",
            "severity": "high"
        })
    elif billing_r >= 1.8:
        reasons.append({
            "label": "Elevated billing ratio",
            "detail": f"Billed amount is {billing_r:.1f}× the Medicare fee schedule — above the normal range.",
            "severity": "medium"
        })
    else:
        reasons.append({
            "label": "Billing ratio is normal",
            "detail": f"Billed amount is {billing_r:.1f}× the Medicare fee schedule, consistent with legitimate claims (avg 1.1×).",
            "severity": "ok"
        })

    # ── Days to submission (normal ~22.7 days, fraud ~7.6 days) ──
    if days_sub <= 3:
        reasons.append({
            "label": "Suspiciously fast claim submission",
            "detail": f"Claim submitted in {days_sub:.0f} day(s). Fraudulent claims average 7.6 days. Legitimate claims average 22.7 days. Extremely fast submission is a strong fraud signal.",
            "severity": "high"
        })
    elif days_sub <= 7:
        reasons.append({
            "label": "Unusually fast claim submission",
            "detail": f"Claim submitted in {days_sub:.0f} days. Fraudulent claims average 7.6 days vs 22.7 days for legitimate claims.",
            "severity": "medium"
        })
    else:
        reasons.append({
            "label": "Submission timing is normal",
            "detail": f"Claim submitted in {days_sub:.0f} days, consistent with legitimate claim submission patterns (avg 22.7 days).",
            "severity": "ok"
        })

    # ── Patient claims same day ──
    if pt_same >= 8:
        reasons.append({
            "label": "Excessive same-day claims (patient)",
            "detail": f"{pt_same:.0f} claims submitted for this patient on the same day. This is the top SHAP predictor of fraud and strongly indicates phantom billing or duplicate submissions.",
            "severity": "high"
        })
    elif pt_same >= 4:
        reasons.append({
            "label": "Multiple same-day claims (patient)",
            "detail": f"{pt_same:.0f} claims submitted for this patient on the same day. This is elevated and warrants review.",
            "severity": "medium"
        })
    else:
        reasons.append({
            "label": "Same-day claim volume is normal",
            "detail": f"Only {pt_same:.0f} claim(s) submitted for this patient today — within normal range.",
            "severity": "ok"
        })

    # ── Provider claims same day ──
    if pv_same >= 50:
        reasons.append({
            "label": "Provider submitting extremely high daily claims",
            "detail": f"This provider submitted {pv_same:.0f} claims today. Phantom billing providers average 565 claims total — extremely high daily volume is a key fraud indicator.",
            "severity": "high"
        })
    elif pv_same >= 20:
        reasons.append({
            "label": "Provider daily claim volume is high",
            "detail": f"This provider submitted {pv_same:.0f} claims today, which is above normal thresholds.",
            "severity": "medium"
        })

    # ── Payment ratio ──
    if payment_r < 0.3 and billed > 0:
        reasons.append({
            "label": "Very low payment-to-billed ratio",
            "detail": f"Only {payment_r*100:.1f}% of the billed amount was paid. This large discount gap can indicate inflated billing.",
            "severity": "medium"
        })
    elif payment_r > 1.0:
        reasons.append({
            "label": "Payment exceeds billed amount",
            "detail": f"Paid amount exceeds billed amount — this is an impossible financial scenario and a strong fraud flag.",
            "severity": "high"
        })

    # ── Claim type ──
    if claim_type == 'Outpatient':
        reasons.append({
            "label": "High-risk claim type (Outpatient)",
            "detail": "Outpatient claims have a 24.7% fraud rate in this dataset — by far the highest of any claim type (vs 1.2–1.4% for others).",
            "severity": "medium"
        })

    # ── Provider type ──
    high_risk_providers = {
        'Radiologist': 9.3,
        'Urologist': 8.7,
        'Cardiologist': 6.2,
        'Neurologist': 5.8,
        'Orthopedist': 4.9,
    }
    if prov_type in high_risk_providers:
        rate = high_risk_providers[prov_type]
        severity = "high" if rate >= 8.0 else "medium"
        reasons.append({
            "label": f"High-risk provider type ({prov_type})",
            "detail": f"{prov_type}s have a {rate}% fraud rate in this dataset — one of the highest by specialty.",
            "severity": severity
        })

    # ── Prior auth ──
    if prior_auth == 'No':
        reasons.append({
            "label": "No prior authorisation obtained",
            "detail": "Prior authorisation was not obtained. While not conclusive, missing authorisation is common in fraudulent claims.",
            "severity": "medium"
        })

    # ── Anomaly flags ──
    if features.get('flag_invalid_npi', 0):
        reasons.append({
            "label": "Invalid NPI detected",
            "detail": "The provider NPI number failed validation. Invalid NPIs are a strong identity theft / stolen NPI fraud signal.",
            "severity": "high"
        })

    if features.get('is_near_duplicate', 0):
        reasons.append({
            "label": "Near-duplicate claim detected",
            "detail": "This claim is highly similar to another existing claim. In this dataset, 50% of near-duplicates are confirmed fraud.",
            "severity": "high"
        })

    if features.get('claim_notes_missing', 0):
        reasons.append({
            "label": "Claim notes missing",
            "detail": "Claim notes are absent. Missing notes is a MNAR (Missing Not At Random) signal — fraudulent claims are significantly more likely to omit notes.",
            "severity": "medium"
        })

    if features.get('patient_provider_state_mismatch', 0):
        reasons.append({
            "label": "Patient and provider in different states",
            "detail": "The patient's state and provider's state do not match — a potential identity theft or stolen NPI indicator.",
            "severity": "medium"
        })

    if features.get('severity_procedure_mismatch', 0):
        reasons.append({
            "label": "Severity/procedure mismatch",
            "detail": "The diagnosis severity does not align with the procedures billed — consistent with impossible combination fraud.",
            "severity": "high"
        })

    if features.get('flag_invalid_cpt', 0):
        reasons.append({
            "label": "Invalid CPT code",
            "detail": "The procedure CPT code failed validation — this may indicate unbundling or upcoding fraud.",
            "severity": "medium"
        })

    if features.get('high_procedure_count', 0):
        reasons.append({
            "label": "Unusually high procedure count",
            "detail": "An abnormally high number of procedures were billed in a single claim — consistent with unbundling fraud.",
            "severity": "medium"
        })

    # ── Provider claim count ──
    if pv_count >= 500:
        reasons.append({
            "label": "Very high provider claim volume",
            "detail": f"This provider has submitted {pv_count:.0f} total claims. Phantom billing providers average 565 claims — significantly above the ~325 average for legitimate providers.",
            "severity": "medium"
        })

    # ── If legitimate, add reassurance reasons ──
    if not is_fraud and len([r for r in reasons if r['severity'] in ('high', 'medium')]) == 0:
        reasons.append({
            "label": "Financial amounts are within normal range",
            "detail": "Billed, allowed, and paid amounts are consistent with legitimate claim patterns.",
            "severity": "ok"
        })
        reasons.append({
            "label": "No anomaly flags triggered",
            "detail": "No invalid NPI, duplicate claim, or missing notes flags were detected.",
            "severity": "ok"
        })
        reasons.append({
            "label": "Claim submission timing is normal",
            "detail": "Days to submission falls within the expected range for legitimate claims.",
            "severity": "ok"
        })

    return reasons


# ── Routes ─────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html', stats=EDA_STATS)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    result = None
    if request.method == 'POST':
        try:
            data     = request.form
            features = build_features(data)
            df       = pd.DataFrame([features])

            # ── Step 1: Ensure correct column order ──
            for col in FEATURE_COLUMNS:
                if col not in df.columns:
                    df[col] = 0
            df = df[FEATURE_COLUMNS]

            # ── Step 2: Label encode all categorical columns ──
            for col in CAT_COLS:
                if col in df.columns:
                    val = str(df[col].iloc[0])
                    if col in label_encoders:
                        le = label_encoders[col]
                        if val in le.classes_:
                            df[col] = le.transform([val])[0]
                        else:
                            df[col] = 0
                    else:
                        df[col] = 0

            # ── Step 3: Convert everything to numeric ──
            df = df.apply(pd.to_numeric, errors='coerce')

            # ── Step 4: Fill referring_provider_npi NaN explicitly ──
            df['referring_provider_npi'] = df['referring_provider_npi'].fillna(0)

            # ── Step 5: Impute only — LightGBM does not need scaling ──
            df_imputed = pd.DataFrame(imputer.transform(df), columns=FEATURE_COLUMNS)

            prob  = lgbm_model.predict_proba(df_imputed)[0][1]
             
            pred  = 1 if prob >= 0.71 else 0
            label = "FRAUDULENT" if pred == 1 else "LEGITIMATE"

            # ── Step 5: Generate reasons ──
            reasons = generate_reasons(features, pred == 1)

            result = {
                "prediction":  label,
                "probability": round(float(prob) * 100, 2),
                "threshold":   0.71,
                "is_fraud":    pred == 1,
                "reasons":     reasons,
            }
        except Exception as e:
            result = {"error": str(e)}

    return render_template('predict.html', result=result)

@app.route('/results')
def results():
    return render_template('results.html', models=MODEL_RESULTS, shap=SHAP_FEATURES)

@app.route('/eda')
def eda():
    return render_template('eda.html')

@app.route('/methodology')
def methodology():
    return render_template('methodology.html')

@app.route('/api/eda-data')
def eda_data():
    return jsonify(EDA_STATS)

@app.route('/api/model-results')
def model_results():
    return jsonify(MODEL_RESULTS)

# ── Feature builder ────────────────────────────────────────────────────────

def build_features(form):
    billed   = float(form.get('billed_amount', 500))
    allowed  = float(form.get('allowed_amount', 400))
    paid     = float(form.get('paid_amount', 380))
    copay    = float(form.get('patient_copay', 20))
    mfs      = float(form.get('medicare_fee_schedule', 350))
    days_sub = float(form.get('days_to_submission', 22))
    pt_same  = float(form.get('patient_claims_same_day', 1))
    pv_same  = float(form.get('provider_claims_same_day', 5))
    pv_count = float(form.get('provider_claim_count', 300))
    age      = float(form.get('age', 45))

    return {
        'age':                             age,
        'age_at_service':                  age,
        'gender':                          form.get('gender', 'M'),
        'patient_state':                   form.get('patient_state', 'CA'),
        'patient_zip':                     form.get('patient_zip', '90001'),
        'age_insurance_mismatch':          int(form.get('age_insurance_mismatch', 0)),
        'dob_conflict':                    int(form.get('dob_conflict', 0)),
        'insurance_type':                  form.get('insurance_type', 'Medicare'),
        'group_number':                    form.get('group_number', 'GRP001'),
        'provider_npi':                    form.get('provider_npi', '1234567890'),
        'provider_name':                   form.get('provider_name', 'Dr. Smith'),
        'facility_name':                   form.get('facility_name', 'City Hospital'),
        'provider_type':                   form.get('provider_type', 'General Practitioner'),
        'provider_specialty':              form.get('provider_specialty', 'General Practice'),
        'provider_state':                  form.get('provider_state', 'CA'),
        'provider_zip':                    form.get('provider_zip', '90001'),
        'referring_provider_npi':          0,
        'provider_claim_count':            pv_count,
        'provider_avg_billed':             float(form.get('provider_avg_billed', 480)),
        'provider_billing_ratio':          float(form.get('provider_billing_ratio', 1.2)),
        'provider_unique_patients':        float(form.get('provider_unique_patients', 120)),
        'patient_provider_state_mismatch': int(form.get('patient_provider_state_mismatch', 0)),
        'icd10_primary':                   form.get('icd10_primary', 'Z00.00'),
        'diagnosis_description':           form.get('diagnosis_description', 'General examination'),
        'icd10_secondary':                 form.get('icd10_secondary', ''),
        'cpt_code':                        form.get('cpt_code', '99213'),
        'procedure_description':           form.get('procedure_description', 'Office visit'),
        'revenue_code':                    form.get('revenue_code', '0360'),
        'drg_code':                        form.get('drg_code', ''),
        'diagnosis_severity':              form.get('diagnosis_severity', 'Moderate'),
        'diagnosis_count':                 int(form.get('diagnosis_count', 1)),
        'procedure_count':                 int(form.get('procedure_count', 1)),
        'severity_numeric':                float(form.get('severity_numeric', 2)),
        'length_of_stay':                  float(form.get('length_of_stay', 0)),
        'claim_type':                      form.get('claim_type', 'Outpatient'),
        'place_of_service_code':           form.get('place_of_service_code', '11'),
        'place_of_service_desc':           form.get('place_of_service_desc', 'Office'),
        'claim_status':                    form.get('claim_status', 'Approved'),
        'prior_auth_obtained':             form.get('prior_auth_obtained', 'Yes'),
        'claim_notes':                     form.get('claim_notes', 'Routine visit'),
        'claim_notes_missing':             int(form.get('claim_notes_missing', 0)),
        'billed_amount':                   billed,
        'allowed_amount':                  allowed,
        'paid_amount':                     paid,
        'patient_copay':                   copay,
        'deductible_applied':              float(form.get('deductible_applied', 0)),
        'medicare_fee_schedule':           mfs,
        'billing_ratio':                   billed / mfs if mfs else 1.0,
        'payment_ratio':                   paid / billed if billed else 0.0,
        'allowed_ratio':                   allowed / billed if billed else 0.0,
        'discount_amount':                 billed - allowed,
        'copay_to_billed_ratio':           copay / billed if billed else 0.0,
        'flag_zero_billed':                1 if billed == 0 else 0,
        'flag_negative_billed':            1 if billed < 0 else 0,
        'flag_paid_exceeds_billed':        1 if paid > billed else 0,
        'flag_discharge_before_admission': int(form.get('flag_discharge_before_admission', 0)),
        'flag_submission_before_service':  int(form.get('flag_submission_before_service', 0)),
        'flag_future_service_date':        int(form.get('flag_future_service_date', 0)),
        'flag_impossible_age':             int(form.get('flag_impossible_age', 0)),
        'is_near_duplicate':               int(form.get('is_near_duplicate', 0)),
        'flag_invalid_npi':                int(form.get('flag_invalid_npi', 0)),
        'flag_invalid_cpt':                int(form.get('flag_invalid_cpt', 0)),
        'flag_invalid_icd10':              int(form.get('flag_invalid_icd10', 0)),
        'patient_claims_same_day':         pt_same,
        'provider_claims_same_day':        pv_same,
        'days_to_submission':              days_sub,
        'diagnosis_procedure_ratio':       float(form.get('diagnosis_procedure_ratio', 1.0)),
        'high_procedure_count':            int(form.get('high_procedure_count', 0)),
        'severity_procedure_mismatch':     int(form.get('severity_procedure_mismatch', 0)),
        'service_month':                   int(form.get('service_month', 6)),
        'service_dayofweek':               int(form.get('service_dayofweek', 2)),
        'service_quarter':                 int(form.get('service_quarter', 2)),
        'service_year':                    int(form.get('service_year', 2023)),
        'is_weekend_service':              int(form.get('is_weekend_service', 0)),
    }

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860, debug=False)
