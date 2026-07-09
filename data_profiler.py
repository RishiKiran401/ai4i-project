import pandas as pd
import urllib.error

def main():
    # The direct URL to the AI4I 2020 dataset on the UCI Machine Learning Repository
    dataset_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
    
    print("Downloading and parsing the AI4I 2020 dataset...")
    
    try:
        # Pandas can read the CSV directly from the web URL
        df = pd.read_csv(dataset_url)
        print("Download successful!\n")
        
        # Display the first few rows to verify parsing
        print("--- Data Preview ---")
        print(df.head(), "\n")
        
        # Generate the statistical profile
        print("--- Statistical Profile ---")
        profile = df.describe()
        print(profile)
        
        # Save the statistical profile to a local text file
        with open("dataset_profile.txt", "w") as file:
            file.write("AI4I 2020 Dataset Statistical Profile\n")
            file.write("======================================\n\n")
            file.write(profile.to_string())
            
        print("\nSuccess! The statistical profile has been saved to 'dataset_profile.txt'.")
        
    except urllib.error.URLError as e:
        print(f"Failed to download the dataset. Please check your internet connection or the URL. Error: {e}")

if __name__ == "__main__":
    main()