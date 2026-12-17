"""Apply the saved final model to a CSV file.

Usage: python predict.py input.csv output.csv
The input must contain the feature columns listed in final_config.json.
Impossible zeros (Glucose, BloodPressure, SkinThickness, Insulin, BMI) and ages
outside 18 to 100 are set to missing, as in training. The model imputes them.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "outputs" / "models"
config = json.loads((MODEL_DIR / "final_config.json").read_text())
model = joblib.load(MODEL_DIR / config["model_file"])
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

def main(in_csv, out_csv):
    data = pd.read_csv(in_csv)
    X = data[config["features"]].astype(float).copy()
    for col in ZERO_AS_MISSING:
        X.loc[X[col] <= 0, col] = np.nan
    X.loc[(X["Age"] < 18) | (X["Age"] > 100), "Age"] = np.nan
    proba = model.predict_proba(X)[:, 1].astype("float64")
    data["predicted_probability"] = proba
    data["predicted_class"] = (proba >= config["decision_threshold"]).astype(int)
    data.to_csv(out_csv, index=False)
    print("Saved predictions to", out_csv)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
