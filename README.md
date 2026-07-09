🏭 Unified Cognitive Maintenance Orchestrator
An end-to-end automated machine learning pipeline that ingests simulated IoT factory telemetry, predicts machine failures in real-time, estimates Remaining Useful Life (RUL), and leverages Google Gemini to provide actionable maintenance advice.
🚀 Project Architecture:
<img width="1920" height="1020" alt="OUTPUT_1" src="https://github.com/user-attachments/assets/8a4efa11-7d44-4ea5-940e-0b53397d4f6f" />

This project leverages a microservice architecture:
IoT Emitter (`emitter.py`): Simulates real-time factory machine data (Temperature, RPM, Torque, Tool Wear) and pushes payloads every 5 seconds.
Orchestration Layer (n8n & Docker): An event-driven webhook that catches incoming telemetry and routes it to the AI backend.
AI Brain (FastAPI):
Runs incoming data through pre-trained Scikit-Learn models.
Predicts Failure Risk (Classification) and RUL (Regression).
Prompts Google Gemini 2.5 Flash with simulated mathematical SHAP values to generate technical explanations.
Database (SQLite): Automatically logs all raw data, predictions, and AI advice for future auditing.
🛠️ Tech Stack
Backend: Python 3.10+, FastAPI, Uvicorn
Machine Learning: Scikit-Learn, Pandas, Joblib
Generative AI: Google GenAI SDK (Gemini 2.5 Flash)
Orchestration: n8n (Docker containerized)
Database: SQLite
📸 Live Action Output:
<img width="1920" height="1020" alt="OUTPUT_2" src="https://github.com/user-attachments/assets/955218cf-46c5-4cb0-8256-e70a8a9c1185" />

Sample AI Prediction Payload
When the orchestration pipeline detects telemetry entering the danger zone, it successfully generates this comprehensive payload:
```json
{
  "status": "processed",
  "telemetry": {
    "Type": "H",
    "Air temperature [K]": 298.1,
    "Process temperature [K]": 308.6,
    "Rotational speed [rpm]": 1551,
    "Torque [Nm]": 62.8,
    "Tool wear [min]": 210
  },
  "predictions": {
    "machine_failure": 1,
    "failure_probability": 0.89,
    "estimated_rul_minutes": 12.4
  },
  "shap_values": {
    "Torque [Nm]": 2.45,
    "Tool wear [min]": 1.12,
    "Rotational speed [rpm]": -0.5
  },
  "gemini_analysis": {
    "severity_level": "Critical",
    "anomaly_explanation": "The SHAP values indicate that the high Torque (62.8 Nm) is the primary driver of the failure probability, compounded by significant tool wear.",
    "recommended_action": "Immediately halt the machine, relieve torque load, and inspect the spindle and cutting tool for replacement."
  }
}
```
💻 How to Run Locally
To spin up this pipeline on your local machine, open three separate command prompt windows:
Terminal 1: Start the Orchestrator
```bash
docker compose up -d
# Access dashboard at http://localhost:5678
```
Terminal 2: Start the AI Server
```bash
# Activate virtual environment
venv\Scripts\activate
# Run the server
uvicorn day9_unified:app --host 0.0.0.0 --port 8000
```
Terminal 3: Start the IoT Sensor Stream
```bash
# Activate virtual environment
venv\Scripts\activate
# Run the simulator
python emitter.py
```
