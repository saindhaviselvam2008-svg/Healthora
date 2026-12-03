
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Create models folder
os.makedirs("models", exist_ok=True)


def train_model(file_path, target_column, model_name):

    print("\n" + "=" * 50)
    print(f"Training {model_name} Model")
    print("=" * 50)

    # Load dataset
    data = pd.read_csv(file_path)

    # Clean column names
    data.columns = data.columns.str.strip()

    # Remove unwanted spaces and common missing-value markers
    for col in data.select_dtypes(include="object").columns:
        data[col] = data[col].str.strip()
        data[col] = data[col].replace(
            ["?", "", "NA", "N/A", "nan"], pd.NA
        )

    # Check target column
    if target_column not in data.columns:
        raise ValueError(
            f"Target '{target_column}' not found in {file_path}. "
            f"Available columns: {list(data.columns)}"
        )

    # Remove rows without target values
    data = data.dropna(subset=[target_column])

    # Separate features and target
    X = data.drop(columns=[target_column])
    y = data[target_column]

    # Convert numeric-looking object columns
    for col in X.select_dtypes(include="object").columns:
        converted = pd.to_numeric(X[col], errors="coerce")

        if converted.notna().mean() >= 0.8:
            X[col] = converted

    # Convert target labels
    if model_name == "CKD":
        y = y.astype(str).str.strip().str.lower()
        y = y.map({
            "ckd": 1,
            "notckd": 0,
            "not ckd": 0
        })

        valid = y.notna()
        X = X.loc[valid]
        y = y.loc[valid].astype(int)

    else:
        y = pd.to_numeric(y, errors="raise")

    # Identify feature types
    numeric_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["int64", "float64"]
    ).columns.tolist()

    # Preprocessing
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    # Complete ML pipeline
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Train model
    model.fit(X_train, y_train)

    # Evaluate model
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"\nAccuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    # Save trained model
    save_path = f"models/{model_name.lower()}_model.pkl"
    joblib.dump(model, save_path)

    print(f"Model saved successfully: {save_path}")


# Train three disease models
if __name__ == "__main__":
    train_model("datasets/diabetes_prediction_dataset.csv", "diabetes", "Diabetes")
    train_model("datasets/heart_cleveland_upload.csv", "condition", "Heart")
    train_model("datasets/kidney_disease.csv", "classification", "CKD")

    print("\nAll three models trained successfully!")
