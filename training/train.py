import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer


# Load processed dataset

data_path = r"C:\Users\ADMIN\OneDrive\Desktop\HousePricePrediction\data\processed\cleaned_data.csv"

df = pd.read_csv(data_path)


print("Dataset Loaded")
print(df.shape)


# Separate features and target

X = df.drop("price", axis=1)

y = df["price"]


# Identify categorical columns

categorical_columns = X.select_dtypes(
    include=["object"]
).columns


print("Categorical Columns:")
print(categorical_columns)


# Preprocessing pipeline

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_columns
        )
    ],
    remainder="passthrough"
)


# Apply preprocessing

X_processed = preprocessor.fit_transform(X)


# Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X_processed,
    y,
    test_size=0.2,
    random_state=42
)


# Train model

model = LinearRegression()


model.fit(
    X_train,
    y_train
)


# Create models folder if missing

os.makedirs(
    r"C:\Users\ADMIN\OneDrive\Desktop\HousePricePrediction\models",
    exist_ok=True
)


# Save model

pickle.dump(
    model,
    open(
        r"C:\Users\ADMIN\OneDrive\Desktop\HousePricePrediction\models\house_price_model.pkl",
        "wb"
    )
)


# Save preprocessor also

pickle.dump(
    preprocessor,
    open(
        r"C:\Users\ADMIN\OneDrive\Desktop\HousePricePrediction\models\preprocessor.pkl",
        "wb"
    )
)


print("Training Completed")
print("Model Saved Successfully")