import requests
import random
import time
import json

# IMPORTANT: Replace this URL with your actual n8n Webhook Test URL!
# For example: http://localhost:5678/webhook-test/telemetry
WEBHOOK_URL = "http://localhost:5678/webhook/telemetry" 

def generate_telemetry():
    """Generates synthetic machine telemetry data."""
    return {
        "Type": random.choice(["L", "M", "H"]),
        "Air temperature [K]": round(random.uniform(295.0, 304.0), 1),
        "Process temperature [K]": round(random.uniform(305.0, 314.0), 1),
        "Rotational speed [rpm]": random.randint(1100, 2900),
        "Torque [Nm]": round(random.uniform(20.0, 75.0), 1),
        "Tool wear [min]": random.randint(0, 260)
    }

if __name__ == "__main__":
    print(f"Starting IoT Emitter...")
    print(f"Firing data at: {WEBHOOK_URL}\n")
    print("Press Ctrl+C to stop.")
    
    try:
        while True:
            data = generate_telemetry()
            print(f"Sending payload: {json.dumps(data)}")
            
            # Send the POST request to n8n
            response = requests.post(WEBHOOK_URL, json=data)
            
            print(f"Response Status: {response.status_code}")
            print("-" * 40)
            
            # Wait 5 seconds before sending the next data point
            time.sleep(5) 
            
    except KeyboardInterrupt:
        print("\nIoT Emitter gracefully stopped.")