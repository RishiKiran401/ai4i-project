import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def main():
    print("Loading AI4I 2020 dataset...")
    # Load the data directly (or you can point this to a local CSV if you saved it in Day 1)
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
    df = pd.read_csv(url)

    # ---------------------------------------------------------
    # HOUR 1: Synthesize Remaining Useful Life (RUL)
    # ---------------------------------------------------------
    print("\n[Hour 1] Synthesizing RUL...")
    # The dataset tracks "Tool wear [min]". Tool wear failures (TWF) and 
    # Overstrain failures (OSF) typically occur at higher wear levels.
    # We will assume a theoretical maximum tool life of 240 minutes for this synthesis.
    MAX_TOOL_LIFE = 240
    
    # RUL is the maximum life minus the current wear
    df['RUL'] = MAX_TOOL_LIFE - df['Tool wear [min]']
    
    # If a tool has already failed due to TWF or OSF, its RUL is 0
    df.loc[(df['TWF'] == 1) | (df['OSF'] == 1), 'RUL'] = 0
    
    print("RUL synthesis complete. Sample of RUL values:")
    print(df[['Tool wear [min]', 'TWF', 'OSF', 'RUL']].head())

    # ---------------------------------------------------------
    # HOUR 2: scikit-learn ColumnTransformer
    # ---------------------------------------------------------
    print("\n[Hour 2] Applying ColumnTransformer (Scaling & Encoding)...")
    # Identify our continuous and categorical columns
    continuous_features = [
        'Air temperature [K]', 
        'Process temperature [K]', 
        'Rotational speed [rpm]', 
        'Torque [Nm]', 
        'Tool wear [min]'
    ]
    categorical_features = ['Type'] # Type contains L, M, H (Low, Medium, High quality)

    # Set up the transformer: StandardScaler for numbers, OneHotEncoder for categories
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), continuous_features),
            ('cat', OneHotEncoder(), categorical_features)
        ])

    # Apply the transformations
    processed_data = preprocessor.fit_transform(df)
    print(f"Data transformed successfully. New shape: {processed_data.shape}")

    # ---------------------------------------------------------
    # HOUR 3: Correlation Matrices
    # ---------------------------------------------------------
    print("\n[Hour 3] Generating Correlation Matrix...")
    # Calculate the Pearson correlation matrix for the continuous features
    corr_matrix = df[continuous_features].corr()
    
    print("\n--- Correlation Matrix ---")
    print(corr_matrix)
    
    # Save it to a file so you can review it later to justify Day 3's PCA
    corr_matrix.to_csv("correlation_matrix.csv")
    print("\nCorrelation matrix saved to 'correlation_matrix.csv'.")
    print("Notice the high correlation between Air temperature and Process temperature, as well as Rotational speed and Torque!")

if __name__ == "__main__":
    main()