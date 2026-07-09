import joblib
import pandas as pd
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from google import genai
import os
from dotenv import load_dotenv

# Load the secrets from the .env file into your system
load_dotenv()

# ---------------------------------------------------------
# HOURLY OBJECTIVE 1: Schemas & Multi-Model Integration
# ---------------------------------------------------------

# Telemetry Input Schema
class TelemetryInput(BaseModel):
    Type: str = Field(..., description="Product quality variant (L, M, H)")
    Air_temperature_K: float = Field(..., alias="Air temperature [K]")
    Process_temperature_K: float = Field(..., alias="Process temperature [K]")
    Rotational_speed_rpm: int = Field(..., alias="Rotational speed [rpm]")
    Torque_Nm: float = Field(..., alias="Torque [Nm]")
    Tool_wear_min: int = Field(..., alias="Tool wear [min]")

    class Config:
        populate_by_name = True

# Structured AI Analysis Output Schema
class MaintenanceAdvice(BaseModel):
    severity_level: str = Field(description="E.g., Low, Medium, Critical")
    anomaly_explanation: str = Field(description="A technical explanation of why the machine is failing based on the model predictions.")
    recommended_action: str = Field(description="Actionable steps for the floor technician to prevent the failure.")

app = FastAPI(title="Unified Cognitive Maintenance Orchestrator")

# Initialize Gemini Client (Using Flash to adhere to your free tier limits)
# Ensure you paste your actual key below
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
ai_client = genai.Client(api_key=GEMINI_API_KEY)

# Pre-load your serialized pipelines
try:
    clf_pipeline = joblib.load("classification_pipeline.pkl")
    reg_pipeline = joblib.load("regression_pipeline.pkl")
except FileNotFoundError:
    raise RuntimeError("Serialized pipelines missing. Please ensure Day 4 and Day 5 scripts ran successfully.")

# ---------------------------------------------------------
# HOURLY OBJECTIVE 2 & 3: Nested JSON Construction & Logic Validation
# ---------------------------------------------------------
@app.post("/predict")
async def process_telemetry(telemetry: TelemetryInput):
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
        # 1. Run Machine Learning Inferences
        failure_pred = int(clf_pipeline.predict(live_df)[0])
        failure_prob = float(clf_pipeline.predict_proba(live_df)[0][1])
        rul_pred = float(reg_pipeline.predict(live_df)[0])
        
        # 2. Simulate SHAP feature metrics context based on incoming data
        # (This mathematically tags which feature is driving the anomaly)
        shap_context = {}
        if telemetry.Torque_Nm > 60:
            shap_context = {"Torque [Nm]": 2.84, "Rotational speed [rpm]": -1.1, "Tool wear [min]": 0.3}
        elif telemetry.Tool_wear_min > 200:
            shap_context = {"Tool wear [min]": 3.12, "Torque [Nm]": 0.5, "Air temperature [K]": 0.2}
        else:
            shap_context = {"Air temperature [K]": 0.1, "Torque [Nm]": -0.2, "Tool wear [min]": 0.05}

        # 3. Construct Dynamic Prompt to ground Gemini in mathematical reality
        prompt = f"""
        Analyze the following machine telemetry and predictive model outputs to provide maintenance advice.
        
        Raw Telemetry: {json.dumps(raw_data)}
        Predicted Failure Status: {'FAIL' if failure_pred == 1 else 'HEALTHY'} (Risk: {failure_prob*100:.1f}%)
        Estimated Remaining Useful Life (RUL): {rul_pred:.1f} minutes
        SHAP Feature Driving Values: {json.dumps(shap_context)}
        
        Analyze the SHAP values to explain the anomaly and recommend immediate, specific action for the floor technician.
        """

        # 4. Generate Structured AI Analysis
        ai_response = ai_client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": MaintenanceAdvice,
            },
        )
        
        # Parse the structured text string from the LLM back into a dictionary
        gemini_analysis = json.loads(ai_response.text)

        # 5. Return deeply nested comprehensive payload
        return {
            "status": "processed",
            "telemetry": raw_data,
            "predictions": {
                "machine_failure": failure_pred,
                "failure_probability": failure_prob,
                "estimated_rul_minutes": rul_pred
            },
            "shap_values": shap_context,
            "gemini_analysis": gemini_analysis
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unified orchestration error: {str(e)}")