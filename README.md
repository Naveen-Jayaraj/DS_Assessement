# Attrition Insight Studio

A Flask web application for predicting employee attrition from the IBM HR Analytics dataset using two saved scikit-learn models stored as PyTorch `.pt` files:

- `models/random_forest_model.pt`
- `models/logistic_regression_model.pt`

The app provides a clean, minimalist interface for entering employee information, generating a prediction, viewing attrition probability, and exploring the result through lightweight visual indicators.

## What The App Does

- Loads saved Random Forest and Logistic Regression models from the local `models/` folder
- Reconstructs the same inference preprocessing from the IBM HR dataset
- Accepts all 34 model input features required by the saved models
- Predicts `Attrition = Yes/No`
- Shows probability-based result visuals when the selected model supports `predict_proba`
- Includes a `Random Values` button to instantly populate the form with realistic dataset-based values

## Why The App Uses 34 Inputs

The saved `.pt` models in this project were trained with `34` input features.

That means:

- the Flask form must also provide all 34 features
- the backend must recreate the same label encoding and scaling behavior used during training
- a smaller form with only 9 columns will not work with the current saved models

If you want a 9-field app, the models must be retrained using those same 9 fields only.

## Project Structure

```text
DS_Naveen_Malu/
├── app.py
├── model_utils.py
├── requirements.txt
├── README.md
├── models/
│   ├── logistic_regression_model.pt
│   └── random_forest_model.pt
├── static/
│   └── css/
│       └── styles.css
└── templates/
    └── index.html
```

## Main Files

### [app.py](/Users/rova/Desktop/DS_Naveen_Malu/app.py)

The Flask entry point.

Responsibilities:

- defines the `/` route
- validates submitted form data
- loads model assets through `model_utils.py`
- runs prediction with the selected model
- passes result values to the template

### [model_utils.py](/Users/rova/Desktop/DS_Naveen_Malu/model_utils.py)

The inference and preprocessing layer.

Responsibilities:

- downloads the IBM HR dataset with `kagglehub`
- validates required columns
- rebuilds label encoders for categorical features
- rebuilds `StandardScaler` for logistic regression inference
- loads `.pt` model files from `models/`
- prepares numeric ranges for the random-fill button
- runs predictions and returns probability values

### [templates/index.html](/Users/rova/Desktop/DS_Naveen_Malu/templates/index.html)

The main Flask template.

Responsibilities:

- renders the full input form
- renders the model selector
- shows prediction output and probability visuals
- includes the client-side random-fill button logic

### [static/css/styles.css](/Users/rova/Desktop/DS_Naveen_Malu/static/css/styles.css)

The app styling layer.

Responsibilities:

- defines the minimalist visual design
- handles responsive layout
- styles form controls, result cards, gauge, probability bars, and risk scale

## Models Used

The app supports two saved models:

1. `Random Forest`
2. `Logistic Regression`

Both are loaded from `.pt` files using `torch.load(...)`.

Important:

- these files contain serialized scikit-learn models
- they are not native PyTorch neural network models
- the `.pt` extension is being used only as a storage format

## Dataset

The app relies on the IBM HR Analytics Attrition dataset downloaded via:

```python
kagglehub.dataset_download("pavansubhasht/ibm-hr-analytics-attrition-dataset")
```

Dataset source:

- Kaggle dataset slug: `pavansubhasht/ibm-hr-analytics-attrition-dataset`

## Required Input Features

The app currently uses these 34 features:

- `Age`
- `BusinessTravel`
- `DailyRate`
- `Department`
- `DistanceFromHome`
- `Education`
- `EducationField`
- `EmployeeCount`
- `EmployeeNumber`
- `EnvironmentSatisfaction`
- `Gender`
- `HourlyRate`
- `JobInvolvement`
- `JobLevel`
- `JobRole`
- `JobSatisfaction`
- `MaritalStatus`
- `MonthlyIncome`
- `MonthlyRate`
- `NumCompaniesWorked`
- `Over18`
- `OverTime`
- `PercentSalaryHike`
- `PerformanceRating`
- `RelationshipSatisfaction`
- `StandardHours`
- `StockOptionLevel`
- `TotalWorkingYears`
- `TrainingTimesLastYear`
- `WorkLifeBalance`
- `YearsAtCompany`
- `YearsInCurrentRole`
- `YearsSinceLastPromotion`
- `YearsWithCurrManager`

## Preprocessing Used At Inference Time

To match the saved models, the app rebuilds preprocessing from the dataset:

- categorical columns are transformed using `LabelEncoder`
- numeric columns are kept as integers
- logistic regression inputs are scaled with `StandardScaler`
- random forest inputs are passed without scaling

Categorical columns:

- `BusinessTravel`
- `Department`
- `EducationField`
- `Gender`
- `JobRole`
- `MaritalStatus`
- `Over18`
- `OverTime`

## User Interface Features

- minimalist two-panel layout
- model selector
- full feature form
- `Random Values` button for realistic auto-filled inputs
- prediction badge showing `Yes` or `No`
- probability gauge
- leave vs stay probability bars
- risk signal scale
- responsive layout for smaller screens

## Installation

### 1. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Ensure the model files exist

These files must be present:

```text
models/logistic_regression_model.pt
models/random_forest_model.pt
```

### 4. Configure Kaggle access

`kagglehub` must be able to download the dataset used to rebuild preprocessing.

Typical Kaggle setup:

1. Sign in to Kaggle
2. Create an API token from your Kaggle account settings
3. Download `kaggle.json`
4. Place it in your Kaggle config directory

Common locations:

- macOS/Linux: `~/.kaggle/kaggle.json`
- Windows: `%USERPROFILE%\.kaggle\kaggle.json`

Recommended permissions on macOS/Linux:

```bash
chmod 600 ~/.kaggle/kaggle.json
```

### 5. Run the Flask app

```bash
python3 app.py
```

Open:

```text
http://127.0.0.1:5000
```

## How Prediction Works

1. The app loads the dataset through `kagglehub`
2. It rebuilds encoders and scaling logic from the dataset
3. It loads the selected saved model from `models/`
4. It converts submitted form data into the expected numeric format
5. It runs prediction
6. It renders:
   - predicted label
   - selected model name
   - attrition probability when available
   - visual risk summaries

## Random Values Button

The `Random Values` button fills:

- categorical fields with a random valid category from the dataset
- numeric fields with a random value between the dataset minimum and maximum

This is useful for:

- quick demo runs
- UI testing
- verifying form behavior without typing every value manually

## Requirements

Current dependencies are listed in [requirements.txt](/Users/rova/Desktop/DS_Naveen_Malu/requirements.txt):

- `Flask`
- `kagglehub`
- `pandas`
- `scikit-learn`
- `torch`

Install with:

```bash
pip install -r requirements.txt
```

## Troubleshooting

### Model file not found

If you see an error about missing models:

- confirm both `.pt` files exist in `models/`
- confirm the file names match exactly:
  - `logistic_regression_model.pt`
  - `random_forest_model.pt`

### Kaggle download fails

If the dataset cannot be downloaded:

- verify your Kaggle API credentials are configured
- verify internet access is available
- verify the dataset slug is still valid

### Feature mismatch errors

If you see errors like:

```text
X has 9 features, but LogisticRegression is expecting 34 features
```

that means the form inputs do not match how the model was trained.

In this project, the saved models expect 34 inputs, so the app has been updated to use all 34 fields.

### Unsupported categorical value

If a categorical value is not recognized:

- confirm the submitted value exists in the original dataset categories
- avoid manually editing form payloads to send unknown values

### No probability shown

Probability appears only when the model supports `predict_proba`.

In this project, the saved scikit-learn models should support it, but if a different model artifact is substituted and does not expose that method, the probability visuals will not appear.

## Development Notes

- The app currently computes preprocessing at runtime from the dataset.
- This means Kaggle access is still required even though the models are already saved locally.
- A future improvement would be to save preprocessing artifacts locally so the app can run fully offline.

## Suggested Future Improvements

- save encoders and scaler into a local artifact file for offline inference
- group the 34 form fields into categories such as personal, role, compensation, and tenure
- add model metrics or training summary to the UI
- add input validation hints for fields with tight ranges
- add export of prediction results to PDF or CSV

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 app.py
```

Then open `http://127.0.0.1:5000`.
