import pandas as pd
import os


# Input dataset path
input_path = r"C:\Users\ADMIN\OneDrive\Desktop\HousePricePrediction\data\raw\bengaluru_house_prices.csv"


# Output path
output_path = r"C:\Users\ADMIN\OneDrive\Desktop\HousePricePrediction\data\processed\cleaned_data.csv"


# Create processed folder if it does not exist
os.makedirs(
    os.path.dirname(output_path),
    exist_ok=True
)


# Load dataset

df = pd.read_csv(input_path)


print("Original Dataset")
print(df.shape)


# Remove missing values

df = df.dropna()


# Remove duplicate records

df = df.drop_duplicates()


# Save cleaned dataset

df.to_csv(
    output_path,
    index=False
)


print("Preprocessing Completed")
print("Cleaned Dataset Saved")
print("Final Dataset Shape:")
print(df.shape)