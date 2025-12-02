# Sensor Data Analytics for Predictive Maintenance

This repository contains a comprehensive machine learning workflow designed to analyze sensor data. It demonstrates how to ingest raw telemetry, preprocess it, and train binary classification models to detect anomalies or predict failures.

## Real-World Context: Why This Matters

In industrial environments, machines (turbines, engines, assembly robots) are equipped with sensors that continuously log metrics such as temperature, vibration, pressure, and rotation speed.

1. **The Data Stream:** These machines generate massive streams of time-series data.
2. **The Problem:** Unexpected equipment failure leads to costly downtime and repairs.
3. **The Solution (Anomaly Detection):** By analyzing historical sensor patterns, we can classify the machine's state into two categories:
   - **Class 0:** Normal Operation
   - **Class 1:** Anomaly / Potential Failure detected

This project simulates the "backend" of a Predictive Maintenance system. By training models like XGBoost and LightGBM on this data, we create decision engines that alert operators before a catastrophic failure occurs, shifting the strategy from "fix it when it breaks" to "fix it when the data suggests it will break."

## Project Overview

This project includes a Jupyter Notebook (`Code.ipynb`) that executes the following pipeline:

1. **Data Ingestion:** Loads high-volume sensor data stored in Parquet format.
2. **Feature Engineering:** Extracts temporal features (day, month, year) from timestamps.
3. **Scaling & Balancing:** Normalizes sensor readings and handles class imbalance (where failures are rare compared to normal operations) using undersampling.
4. **Model Zoo:** Trains and compares multiple models:
   - Logistic Regression
   - Support Vector Machines (SVM)
   - Decision Trees & Random Forest
   - XGBoost & LightGBM
   - Deep Neural Networks (TensorFlow/Keras)
5. **Evaluation:** Compares models using Accuracy, F1-Score, and ROC-AUC curves to select the best predictor for anomalies.

## Prerequisites for VS Code

To run this project effectively in Visual Studio Code, ensure you have the following installed:

1. **VS Code:** The editor itself
2. **Python Extension for VS Code:** (Microsoft)
3. **Jupyter Extension for VS Code:** (Microsoft)
4. **Python 3.10+:** Installed on your system

## Installation

### 1. Clone the Repository

Open your terminal (or VS Code Integrated Terminal) and run:

```bash
git clone https://github.com/AkshayHarits/sensor-data-anomaly-detection.git
cd Sensor-Data-Analytics
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv

# Windows:
.\venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## How to Run in VS Code

1. Open the project folder in VS Code (`File > Open Folder`).
2. Open the file named `Code.ipynb`.
3. **Select Kernel:** In the top-right corner of the notebook editor, click "Select Kernel". Choose the Python environment where you installed the requirements (e.g., `venv` or your global Python installation).
4. **Run All:** Click the "Run All" button at the top of the notebook, or execute cells individually using `Shift + Enter`.

## Workflow Detail

### 1. Data Preprocessing

We load data from Parquet files for efficiency. Because sensor data often contains millions of "Normal" signals and very few "Failure" signals, we use `RandomUnderSampler` to create a balanced training set. This prevents the model from simply guessing "Normal" 100% of the time.

```python
import pandas as pd
from sklearn.preprocessing import StandardScaler
from imblearn.under_sampling import RandomUnderSampler

# Load Data
df_train = pd.read_parquet('train.parquet')

# Scale Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_train.drop(columns=['target']))

# Balance Classes
rus = RandomUnderSampler(random_state=42)
X_resampled, y_resampled = rus.fit_resample(X_scaled, df_train['target'])
```

### 2. Model Training (XGBoost Example)

We use Gradient Boosting methods because they are generally the state-of-the-art for tabular sensor data.

```python
from xgboost import XGBClassifier

model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
model.fit(X_train, y_train)
```

### 3. Evaluation

We look at the Confusion Matrix to understand how many anomalies we successfully caught vs. how many false alarms we raised.

```python
from sklearn.metrics import classification_report

y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))
```

## Contributing

Contributions are welcome. Please open an issue to discuss proposed changes or submit a Pull Request.

