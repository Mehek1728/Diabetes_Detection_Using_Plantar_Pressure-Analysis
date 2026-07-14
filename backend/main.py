from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import joblib
import pandas as pd
import os

app = FastAPI(
    title="Diabetes Risk Prediction API",
    description="Predicts diabetes risk using plantar pressure and biometric features.",
    version="1.0.0"
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load Pipeline ─────────────────────────────────────────────────────────────
PIPELINE_PATH = os.getenv("PIPELINE_PATH", "dia_complete_pipeline.pkl")

try:
    pipeline     = joblib.load(PIPELINE_PATH)
    preprocessor = pipeline["preprocessor"]
    selector     = pipeline["feature_selector"]
    model        = pipeline["model"]
    EXPECTED_COLS = list(preprocessor.feature_names_in_)
    print(f"[OK] Pipeline loaded from '{PIPELINE_PATH}'")
    print(f"[OK] Expected columns ({len(EXPECTED_COLS)}): {EXPECTED_COLS}")
except FileNotFoundError:
    raise RuntimeError(
        f"Pipeline file not found at '{PIPELINE_PATH}'. "
        "Set the PIPELINE_PATH env variable or place the .pkl file next to main.py."
    )

# ── Request Schema ─────────────────────────────────────────────────────────────
class PatientFeatures(BaseModel):
    age:                               Optional[str] = None
    gender:                            Optional[str] = None
    features_weight_kg:                Optional[str] = None
    features_height_cm:                Optional[str] = None
    features_bmi:                      Optional[str] = None
    features_test_condition_wide_based: Optional[str] = None
    features_test_condition_eyes_open:  Optional[str] = None
    features_weight_dist_left_pct:     Optional[str] = None
    features_weight_dist_right_pct:    Optional[str] = None
    features_lr_weight_diff_pct:       Optional[str] = None
    features_pressure_asymmetry_pct:   Optional[str] = None
    features_asymmetry_flag:           Optional[str] = None
    features_max_pressure_left_kpa:    Optional[str] = None
    features_max_pressure_right_kpa:   Optional[str] = None
    features_max_pressure_diff_kpa:    Optional[str] = None
    features_max_pressure_ratio_lr:    Optional[str] = None
    features_arch_index_left:          Optional[str] = None
    features_arch_index_right:         Optional[str] = None
    features_arch_index_diff:          Optional[str] = None
    features_arch_class_left:          Optional[str] = None
    features_arch_class_right:         Optional[str] = None
    features_forefoot_pct_left:        Optional[str] = None
    features_hindfoot_pct_left:        Optional[str] = None
    features_forefoot_pct_right:       Optional[str] = None
    features_hindfoot_pct_right:       Optional[str] = None
    features_ff_hf_ratio_left:         Optional[str] = None
    features_ff_hf_ratio_right:        Optional[str] = None
    features_foot_length_left_cm:      Optional[str] = None
    features_foot_length_right_cm:     Optional[str] = None
    features_foot_length_diff_cm:      Optional[str] = None
    features_forefoot_width_left_cm:   Optional[str] = None
    features_forefoot_width_right_cm:  Optional[str] = None
    features_forefoot_width_diff_cm:   Optional[str] = None
    features_hindfoot_width_left_cm:   Optional[str] = None
    features_hindfoot_width_right_cm:  Optional[str] = None
    features_hindfoot_width_diff_cm:   Optional[str] = None
    features_hindfoot_width_asym_pct:  Optional[str] = None
    features_foot_area_proxy_left_cm2: Optional[str] = None
    features_foot_area_proxy_right_cm2: Optional[str] = None
    features_pressure_per_area_left:   Optional[str] = None
    features_pressure_per_area_right:  Optional[str] = None
    features_bmi_adj_pressure_left:    Optional[str] = None
    features_bmi_adj_pressure_right:   Optional[str] = None
    label_arch_type_left:              Optional[str] = None
    label_arch_type_right:             Optional[str] = None
    label_asymmetry_flag:              Optional[str] = None

    class Config:
        extra = "allow"   # accept any additional fields without error


# ── Response Schema ────────────────────────────────────────────────────────────
class PredictionResponse(BaseModel):
    predicted_class:         int
    probability_diabetes:    float
    probability_no_diabetes: float
    risk_label:              str


# ── Prediction Helper ──────────────────────────────────────────────────────────
def run_prediction(patient_dict: dict) -> dict:
    df = pd.DataFrame([patient_dict])

    for col in EXPECTED_COLS:
        if col not in df.columns:
            df[col] = pd.NA

    df = df[EXPECTED_COLS]

    X_processed     = preprocessor.transform(df)
    X_selected      = selector.transform(X_processed)
    predicted_class = int(model.predict(X_selected)[0])
    probs           = model.predict_proba(X_selected)[0]

    return {
        "predicted_class":         predicted_class,
        "probability_diabetes":    float(probs[1]),
        "probability_no_diabetes": float(probs[0]),
        "risk_label": "HIGH RISK OF DIABETES" if predicted_class == 1 else "LOW RISK OF DIABETES",
    }


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def health_check():
    return {"status": "ok", "pipeline": PIPELINE_PATH, "version": "1.0.0"}


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(patient: PatientFeatures):
    """
    Submit patient biometric + plantar-pressure features -> diabetes risk result.
    Send all feature values as strings to match training data format.
    """
    try:
        return run_prediction(patient.dict())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.get("/features", tags=["Meta"])
def list_features():
    """Returns the ordered list of feature names the model was trained on."""
    return {"expected_features": EXPECTED_COLS, "count": len(EXPECTED_COLS)}
