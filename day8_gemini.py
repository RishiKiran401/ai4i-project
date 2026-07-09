import json
from pydantic import BaseModel, Field
from google import genai
import os
from dotenv import load_dotenv

# Load the secrets from the .env file into your system
load_dotenv()

# ---------------------------------------------------------
# HOUR 1: Secondary Pydantic Schema
# ---------------------------------------------------------
# This forces the LLM to reply exactly in this format, preventing 
# it from giving conversational text that would break our API.
class MaintenanceAdvice(BaseModel):
    severity_level: str = Field(description="E.g., Low, Medium, Critical")
    anomaly_explanation: str = Field(description="A technical explanation of why the machine is failing based on the SHAP values.")
    recommended_action: str = Field(description="Actionable steps for the floor technician to prevent the failure.")

def main():
    print("Initializing Gemini API...")
    
    # REPLACE THIS with your actual Gemini API key
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    client = genai.Client(api_key=GEMINI_API_KEY)

    # Simulated outputs from our Day 7 models & Day 6 SHAP function
    simulated_telemetry = {
        "Type": "M", "Air temperature [K]": 298.1, "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1551, "Torque [Nm]": 62.8, "Tool wear [min]": 210
    }
    simulated_prediction = "FAIL (89% Risk of Overstrain Failure)"
    simulated_shap_values = {"Torque [Nm]": 2.45, "Tool wear [min]": 1.12, "Rotational speed [rpm]": -0.5}

    # ---------------------------------------------------------
    # HOUR 2: Dynamic Prompt Engineering
    # ---------------------------------------------------------
    print("Constructing the dynamic prompt...")
    prompt = f"""
    You are an expert industrial AI orchestrator. Analyze the following machine telemetry and predictive model outputs to provide maintenance advice.
    
    Raw Telemetry: {json.dumps(simulated_telemetry)}
    Predicted Failure Status: {simulated_prediction}
    SHAP Feature Contributions (Mathematical drivers of the prediction): {json.dumps(simulated_shap_values)}
    
    Analyze the SHAP values to explain the anomaly and recommend immediate action for the floor technician.
    """
    # ---------------------------------------------------------
    # HOUR 3: Structured API Call
    # ---------------------------------------------------------
    print("Calling Gemini API (forcing JSON output)...\n")
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": MaintenanceAdvice,
        },
    )
    
    print("--- Gemini Response ---")
    # Because we used response_schema, the text is guaranteed to be a valid JSON string matching our Pydantic model
    parsed_response = json.loads(response.text)
    print(json.dumps(parsed_response, indent=2))

if __name__ == "__main__":
    main()