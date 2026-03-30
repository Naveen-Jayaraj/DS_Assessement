from pathlib import Path

import kagglehub
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_FILES = {
    "random_forest": MODELS_DIR / "random_forest_model.pt",
    "logistic_regression": MODELS_DIR / "logistic_regression_model.pt",
}

FEATURES = [
    "Age",
    "BusinessTravel",
    "DailyRate",
    "Department",
    "DistanceFromHome",
    "Education",
    "EducationField",
    "EmployeeCount",
    "EmployeeNumber",
    "EnvironmentSatisfaction",
    "Gender",
    "HourlyRate",
    "JobInvolvement",
    "JobLevel",
    "JobRole",
    "JobSatisfaction",
    "MaritalStatus",
    "MonthlyIncome",
    "MonthlyRate",
    "NumCompaniesWorked",
    "Over18",
    "OverTime",
    "PercentSalaryHike",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StandardHours",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]

LABELS = {
    "Age": "Age",
    "BusinessTravel": "Business Travel",
    "DailyRate": "Daily Rate",
    "Department": "Department",
    "DistanceFromHome": "Distance From Home",
    "Education": "Education",
    "EducationField": "Education Field",
    "EmployeeCount": "Employee Count",
    "EmployeeNumber": "Employee Number",
    "EnvironmentSatisfaction": "Environment Satisfaction",
    "Gender": "Gender",
    "HourlyRate": "Hourly Rate",
    "JobInvolvement": "Job Involvement",
    "JobLevel": "Job Level",
    "JobRole": "Job Role",
    "JobSatisfaction": "Job Satisfaction",
    "MaritalStatus": "Marital Status",
    "MonthlyIncome": "Monthly Income",
    "MonthlyRate": "Monthly Rate",
    "NumCompaniesWorked": "Number Of Companies Worked",
    "Over18": "Over 18",
    "OverTime": "Over Time",
    "PercentSalaryHike": "Percent Salary Hike",
    "PerformanceRating": "Performance Rating",
    "RelationshipSatisfaction": "Relationship Satisfaction",
    "StandardHours": "Standard Hours",
    "StockOptionLevel": "Stock Option Level",
    "TotalWorkingYears": "Total Working Years",
    "TrainingTimesLastYear": "Training Times Last Year",
    "WorkLifeBalance": "Work Life Balance",
    "YearsAtCompany": "Years At Company",
    "YearsInCurrentRole": "Years In Current Role",
    "YearsSinceLastPromotion": "Years Since Last Promotion",
    "YearsWithCurrManager": "Years With Current Manager",
}

NUMERIC_FEATURES = [
    "Age",
    "DailyRate",
    "DistanceFromHome",
    "Education",
    "EmployeeCount",
    "EmployeeNumber",
    "EnvironmentSatisfaction",
    "HourlyRate",
    "JobInvolvement",
    "JobLevel",
    "JobSatisfaction",
    "MonthlyIncome",
    "MonthlyRate",
    "NumCompaniesWorked",
    "PercentSalaryHike",
    "PerformanceRating",
    "RelationshipSatisfaction",
    "StandardHours",
    "StockOptionLevel",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "WorkLifeBalance",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]

CATEGORICAL_FEATURES = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "Over18",
    "OverTime",
]

MODEL_LABELS = {
    "random_forest": "Random Forest",
    "logistic_regression": "Logistic Regression",
}


def _load_dataset():
    dataset_dir = Path(kagglehub.dataset_download("pavansubhasht/ibm-hr-analytics-attrition-dataset"))
    csv_files = list(dataset_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError("No CSV file found in the downloaded dataset.")
    return pd.read_csv(csv_files[0])


def _build_inference_assets():
    df = _load_dataset()

    missing_columns = [column for column in FEATURES + ["Attrition"] if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_columns)}")

    df = df[FEATURES + ["Attrition"]].copy()

    feature_encoders = {}
    for column in CATEGORICAL_FEATURES:
        encoder = LabelEncoder()
        df[column] = encoder.fit_transform(df[column].astype(str))
        feature_encoders[column] = encoder

    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(df["Attrition"].astype(str))
    X = df[FEATURES]

    X_train, _, _, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    scaler = StandardScaler()
    scaler.fit(X_train)

    form_options = {
        column: sorted(feature_encoders[column].classes_.tolist())
        for column in CATEGORICAL_FEATURES
    }
    numeric_ranges = {
        column: {
            "min": int(df[column].min()),
            "max": int(df[column].max()),
            "median": int(df[column].median()),
        }
        for column in NUMERIC_FEATURES
    }

    return {
        "feature_encoders": feature_encoders,
        "target_encoder": target_encoder,
        "scaler": scaler,
        "form_options": form_options,
        "numeric_ranges": numeric_ranges,
    }


def _load_models():
    missing_models = [str(path.name) for path in MODEL_FILES.values() if not path.exists()]
    if missing_models:
        raise FileNotFoundError(
            "Missing model files in `models/`: " + ", ".join(missing_models)
        )

    return {
        model_key: torch.load(model_path, map_location="cpu", weights_only=False)
        for model_key, model_path in MODEL_FILES.items()
    }


def get_model_bundle():
    inference_assets = _build_inference_assets()
    models = _load_models()
    return {
        "models": models,
        "features": FEATURES,
        "labels": LABELS,
        "model_labels": MODEL_LABELS,
        "form_options": inference_assets["form_options"],
        "numeric_ranges": inference_assets["numeric_ranges"],
        "feature_encoders": inference_assets["feature_encoders"],
        "target_encoder": inference_assets["target_encoder"],
        "scaler": inference_assets["scaler"],
    }


def prepare_input_row(form_values, bundle):
    row = pd.DataFrame([[form_values[feature] for feature in FEATURES]], columns=FEATURES)
    for column in NUMERIC_FEATURES:
        row[column] = row[column].astype(int)

    for column, encoder in bundle["feature_encoders"].items():
        value = str(row.at[0, column])
        if value not in encoder.classes_:
            allowed = ", ".join(encoder.classes_)
            raise ValueError(f"Unsupported value for {LABELS[column]}: {value}. Allowed values: {allowed}")
        row[column] = encoder.transform([value])[0]

    return row


def predict_attrition(form_values, model_key, bundle):
    if model_key not in bundle["models"]:
        raise ValueError("Selected model is not available.")

    prepared_row = prepare_input_row(form_values, bundle)
    model = bundle["models"][model_key]

    if model_key == "logistic_regression":
        model_input = bundle["scaler"].transform(prepared_row)
    else:
        model_input = prepared_row

    encoded_prediction = int(model.predict(model_input)[0])
    prediction = bundle["target_encoder"].inverse_transform([encoded_prediction])[0]

    probability = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(model_input)[0]
        if len(proba) > 1:
            yes_index = list(bundle["target_encoder"].classes_).index("Yes")
            probability = round(float(proba[yes_index]) * 100, 2)

    return prediction, probability
