import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error


# Load processed dataset

data_path = r"C:\Users\ADMIN\OneDrive\Desktop\HousePricePrediction\data\processed\cleaned_data.csv"

df = pd.read_csv(data_path)


print("Dataset Loaded")
print(df.shape)


# Split features and target

X = df.drop("price", axis=1)

y = df["price"]


# Load preprocessing pipeline

preprocessor = pickle.load(
    open(
        r"C:\Users\ADMIN\OneDrive\Desktop\HousePricePrediction\models\preprocessor.pkl",
        "rb"
    )
)


# Transform data

X_processed = preprocessor.transform(X)


# Split data

X_train, X_test, y_train, y_test = train_test_split(
    X_processed,
    y,
    test_size=0.2,
    random_state=42
)


# Load trained model

model = pickle.load(
    open(
        r"C:\Users\ADMIN\OneDrive\Desktop\HousePricePrediction\models\house_price_model.pkl",
        "rb"
    )
)


# Prediction

prediction = model.predict(X_test)


# Evaluation metrics

r2 = r2_score(
    y_test,
    prediction
)


mae = mean_absolute_error(
    y_test,
    prediction
)


print("R2 Score:", r2)
print("Mean Absolute Error:", mae)


# Create output folder

os.makedirs(
    r"C:\Users\ADMIN\OneDrive\Desktop\HousePricePrediction\outputs",
    exist_ok=True
)


# Save report

with open(
    r"C:\Users\ADMIN\OneDrive\Desktop\HousePricePrediction\outputs\evaluation_report.txt",
    "w"
) as file:

    file.write(
        f"R2 Score : {r2}\n"
    )

    file.write(
        f"Mean Absolute Error : {mae}\n"
    )


print("Evaluation Report Generated")