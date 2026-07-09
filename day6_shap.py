import pandas as pd
import shap
import joblib
import time

def extract_shap_contributions(live_row_df, pipeline, explainer):
    """
    Accepts a single row of live telemetry, transforms it, extracts SHAP values,
    and formats them into a sorted dictionary.
    """
    # Transform the raw data through the preprocessor and PCA steps only
    transformed_data = pipeline[:-1].transform(live_row_df)
    
    # Extract SHAP values using the explainer
    shap_values = explainer.shap_values(transformed_data)
    
    # HistGradientBoosting output format handling for binary classification
    if isinstance(shap_values, list):
        vals = shap_values[1][0]
    else:
        vals = shap_values[0]
        
    # Since we used PCA, the features going into the classifier are PCA components
    feature_names = [f"PCA_Component_{i+1}" for i in range(len(vals))]
    
    # Format into a dictionary
    contributions = {feature_names[i]: float(vals[i]) for i in range(len(feature_names))}
    
    # Sort by absolute contribution magnitude to prioritize the most impactful features
    sorted_contributions = dict(sorted(contributions.items(), key=lambda item: abs(item[1]), reverse=True))
    
    return sorted_contributions

def main():
    print("Loading Classification Pipeline for SHAP Integration...")
    try:
        pipeline = joblib.load("classification_pipeline.pkl")
    except FileNotFoundError:
        print("Error: 'classification_pipeline.pkl' not found. Run Day 4 script first.")
        return

    # ---------------------------------------------------------
    # HOUR 1: Instantiate TreeExplainer
    # ---------------------------------------------------------
    print("[Hour 1] Instantiating SHAP TreeExplainer for HistGradientBoosting...")
    # Isolate the fitted classifier from the end of the pipeline
    classifier = pipeline.named_steps['classifier']
    explainer = shap.TreeExplainer(classifier)

    # ---------------------------------------------------------
    # HOUR 2: Extract and Format SHAP Values
    # ---------------------------------------------------------
    print("\n[Hour 2] Extracting marginal SHAP contributions...")
    # Simulate a raw telemetry payload
    raw_telemetry = {
        "Type": "M",
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1551,
        "Torque [Nm]": 42.8,
        "Tool wear [min]": 15
    }
    live_df = pd.DataFrame([raw_telemetry])

    contributions = extract_shap_contributions(live_df, pipeline, explainer)
    
    print("--- Sorted SHAP Contributions ---")
    for component, value in contributions.items():
        print(f"{component}: {value:.4f}")

    # ---------------------------------------------------------
    # HOUR 3: Latency Profiling
    # ---------------------------------------------------------
    print("\n[Hour 3] Executing latency profiling (< 500ms SLA)...")
    iterations = 100
    
    # Start high-precision timer
    start_time = time.perf_counter()
    
    for _ in range(iterations):
        _ = extract_shap_contributions(live_df, pipeline, explainer)
        
    end_time = time.perf_counter()
    
    # Calculate average time in milliseconds
    avg_time_ms = ((end_time - start_time) / iterations) * 1000
    
    print(f"Average execution time per row: {avg_time_ms:.2f} ms")
    
    if avg_time_ms < 500:
        print("Status: SUCCESS. SLA Met! SHAP extraction is well under the 500ms threshold.")
    else:
        print("Status: FAILED. SHAP extraction is too slow. Optimization required.")

if __name__ == "__main__":
    main()