import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
import joblib

def main():
    print("Loading AI4I 2020 dataset for Regression...")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
    df = pd.read_csv(url)

    # ---------------------------------------------------------
    # HOUR 1: Clone Architecture & Target Engineering
    # ---------------------------------------------------------
    print("[Hour 1] Synthesizing continuous RUL target...")
    MAX_TOOL_LIFE = 240
    df['RUL'] = MAX_TOOL_LIFE - df['Tool wear [min]']
    df.loc[(df['TWF'] == 1) | (df['OSF'] == 1), 'RUL'] = 0

    # Ensure identical feature space to the Classification pipeline
    X = df.drop(columns=['UDI', 'Product ID', 'Machine failure', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF', 'RUL'])
    y = df['RUL']

    continuous_features = ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
    categorical_features = ['Type']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), continuous_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('pca', PCA(n_components=5, random_state=42)),
        ('regressor', HistGradientBoostingRegressor(random_state=42))
    ])

    # ---------------------------------------------------------
    # HOUR 2: Regression Hyperparameter Tuning
    # ---------------------------------------------------------
    print("[Hour 2] Tuning Hyperparameters (optimizing for R2 and MSE)...")
    param_grid = {
        'regressor__learning_rate': [0.05, 0.1],
        'regressor__max_depth': [3, 5],
        'regressor__l2_regularization': [0.0, 0.1]
    }

    grid_search = GridSearchCV(
        pipeline, 
        param_grid, 
        cv=5, 
        scoring='r2', # R2 is the default for regression, prioritizing variance explanation
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X, y)

    print(f"\nOptimization Complete!")
    print(f"Best Parameters: {grid_search.best_params_}")
    print(f"Best CV R2-Score: {grid_search.best_score_:.4f}")

    best_pipeline = grid_search.best_estimator_
    joblib.dump(best_pipeline, "regression_pipeline.pkl")
    print("Regression pipeline successfully serialized as 'regression_pipeline.pkl'.")

    # ---------------------------------------------------------
    # HOUR 3: Integration Testing
    # ---------------------------------------------------------
    print("\n[Hour 3] Executing Integration Test with raw JSON-compatible dictionary...")
    
    # Simulate a raw JSON payload arriving from a telemetry stream
    raw_telemetry = {
        "Type": "M",
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1551,
        "Torque [Nm]": 42.8,
        "Tool wear [min]": 15
    }

    # Convert the dictionary to a single-row Pandas DataFrame for sklearn
    live_df = pd.DataFrame([raw_telemetry])
    
    try:
        # Load the classification pipeline from Day 4
        clf_pipeline = joblib.load("classification_pipeline.pkl")
        
        # Run predictions
        failure_pred = clf_pipeline.predict(live_df)[0]
        failure_prob = clf_pipeline.predict_proba(live_df)[0][1]
        rul_pred = best_pipeline.predict(live_df)[0]

        print("\n--- Integration Test Successful! ---")
        print(f"Machine Failure Prediction: {'FAIL' if failure_pred == 1 else 'HEALTHY'} ({failure_prob*100:.1f}% risk)")
        print(f"Estimated Remaining Useful Life (RUL): {rul_pred:.1f} minutes")

    except Exception as e:
        print(f"\nIntegration Test Failed! Dimensional or loading error occurred: {e}")

if __name__ == "__main__":
    main()