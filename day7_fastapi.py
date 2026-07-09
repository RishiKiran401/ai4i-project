import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ---------------------------------------------------------
# BLOCK 1: Pydantic BaseModel Engineering
# ---------------------------------------------------------
# These classes map the exact data types mandated by the AI4I feature space.
# We use Field aliases because Python variables cannot contain spaces or brackets,
# but our incoming JSON payload from telemetry sensors will.
class TelemetryInput(BaseModel):
    Type: str = Field(..., description="Product quality variant (L, M, H)")
    Air_temperature_K: float = Field(..., alias="Air temperature [K]")
    Process_temperature_K: float = Field(..., alias="Process temperature [K]")
    Rotational_speed_rpm: int = Field(..., alias="Rotational speed [rpm]")
    Torque_Nm: float = Field(..., alias="Torque [Nm]")
    Tool_wear_min: int = Field(..., alias="Tool wear [min]")

    class Config:
        populate_by_name = True

app = FastAPI(title="Cognitive Maintenance Orchestrator API")

# Pre-load the models into memory when the server starts
try:
    clf_pipeline = joblib.load("classification_pipeline.pkl")
    reg_pipeline = joblib.load("regression_pipeline.pkl")
except FileNotFoundError:
    clf_pipeline = None
    reg_pipeline = None

# ---------------------------------------------------------
# BLOCK 2: The /predict POST Endpoint
# ---------------------------------------------------------
@app.post("/predict")
async def predict_failure(telemetry: TelemetryInput):
    if not clf_pipeline or not reg_pipeline:
        raise HTTPException(status_code=500, detail="ML pipelines not found on disk.")

    # Reconstruct the exact dictionary keys expected by our Pandas transformers
    raw_data = {
        "Type": telemetry.Type,
        "Air temperature [K]": telemetry.Air_temperature_K,
        "Process temperature [K]": telemetry.Process_temperature_K,
        "Rotational speed [rpm]": telemetry.Rotational_speed_rpm,
        "Torque [Nm]": telemetry.Torque_Nm,
        "Tool wear [min]": telemetry.Tool_wear_min
    }
    
    live_df = pd.DataFrame([raw_data])

    try:
        # Execute dual inference tasks
        failure_pred = int(clf_pipeline.predict(live_df)[0])
        failure_prob = float(clf_pipeline.predict_proba(live_df)[0][1])
        rul_pred = float(reg_pipeline.predict(live_df)[0])
        
        # Placeholder for the SHAP extraction (to be fully integrated in Day 9)
        shap_placeholder = {"PCA_Component_1": 0.45, "PCA_Component_2": -0.12}

        return {
            "status": "success",
            "telemetry": raw_data,
            "predictions": {
                "machine_failure": failure_pred,
                "failure_probability": failure_prob,
                "estimated_rul_minutes": rul_pred
            },
            "shap_values": shap_placeholder
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Inference error: {str(e)}")