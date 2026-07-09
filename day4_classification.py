import pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import make_scorer, f1_score
import joblib

def main():
    print("Loading AI4I 2020 dataset for Classification...")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
    df = pd.read_csv(url)

    # Prepare features and target
    # Dropping informational columns and specific failure modes to predict generalized 'Machine failure'
    X = df.drop(columns=['UDI', 'Product ID', 'Machine failure', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF'])
    y = df['Machine failure']

    print(f"Target Distribution:\n{y.value_counts(normalize=True)}\n")

    # ---------------------------------------------------------
    # HOUR 1: Partition using Stratified K-Fold
    # ---------------------------------------------------------
    print("[Hour 1] Initializing Stratified K-Fold to preserve ~4% failure imbalance...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # ---------------------------------------------------------
    # HOUR 2 & 3: Model Implementation, Grid Search & Serialization
    # ---------------------------------------------------------
    print("[Hour 2] Constructing the Pipeline...")
    
    continuous_features = ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
    categorical_features = ['Type']

    # 1. Preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), continuous_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])

    # 2. Complete Pipeline Binding (Preprocessor -> PCA -> Classifier)
    # Note: In a fully integrated module, you would import and insert your custom 
    # OperationalRegimeClusterer from Day 3 here instead of standard PCA.
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('pca', PCA(n_components=5, random_state=42)), 
        ('classifier', HistGradientBoostingClassifier(random_state=42))
    ])

    # 3. Hyperparameter Tuning Space
    param_grid = {
        'classifier__learning_rate': [0.01, 0.1],
        'classifier__max_depth': [3, 5, None],
        'classifier__l2_regularization': [0.0, 0.1]
    }

    # Prioritize F1-score for the minority class (failures)
    f1_scorer = make_scorer(f1_score, pos_label=1)

    grid_search = GridSearchCV(
        pipeline, 
        param_grid, 
        cv=skf, 
        scoring=f1_scorer, 
        n_jobs=-1,
        verbose=1
    )

    print("Executing Grid Search to tune learning rate, max depth, and L2 regularization...")
    grid_search.fit(X, y)

    print(f"\nOptimization Complete!")
    print(f"Best Parameters: {grid_search.best_params_}")
    print(f"Best CV F1-Score: {grid_search.best_score_:.4f}")

    print("\n[Hour 3] Persisting the optimized Pipeline to disk...")
    best_pipeline = grid_search.best_estimator_
    joblib.dump(best_pipeline, "classification_pipeline.pkl")
    print("Pipeline successfully serialized as 'classification_pipeline.pkl'.")

if __name__ == "__main__":
    main()