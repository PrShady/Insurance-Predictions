from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent

MODEL_FILES = [
    ("Logistic Regression", BASE_DIR / "logistic_model.pkl"),
    ("K-Nearest Neighbors", BASE_DIR / "knn_model.pkl"),
    ("Support Vector Machine", BASE_DIR / "svm_model.pkl"),
    ("Decision Tree", BASE_DIR / "decision_tree_model.pkl"),
    ("Random Forest", BASE_DIR / "random_forest_model.pkl"),
]


def load_artifacts() -> tuple[object, Dict[str, object]]:
    """Load scaler and models once at startup."""
    scaler_path = BASE_DIR / "scaler.pkl"
    scaler = joblib.load(scaler_path)

    models: Dict[str, object] = {}
    for name, path in MODEL_FILES:
        models[name] = joblib.load(path)

    return scaler, models


app = Flask(__name__)
SCALER, MODELS = load_artifacts()


@app.get("/")
def index() -> str:
    return render_template("index.html")


def run_predictions(age: float, salary: float) -> List[Dict[str, object]]:
    features = SCALER.transform(np.array([[age, salary]], dtype=float))

    results: List[Dict[str, object]] = []
    for name, model in MODELS.items():
        raw_pred = model.predict(features)[0]
        prob = model.predict_proba(features)[0, 1] if hasattr(model, "predict_proba") else None
        results.append(
            {
                "model": name,
                "label": int(raw_pred),
                "probability": float(prob) if prob is not None else None,
            }
        )
    return results


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True) or {}
    try:
        age = float(payload.get("age"))
        salary = float(payload.get("salary"))
    except (TypeError, ValueError):
        return jsonify({"error": "Provide numeric age and salary."}), 400

    if age < 0 or salary < 0:
        return jsonify({"error": "Age and salary must be non-negative."}), 400

    predictions = run_predictions(age, salary)
    for item in predictions:
        item["decision"] = "Likely to purchase" if item["label"] == 1 else "Unlikely to purchase"
        if item["probability"] is not None:
            item["probability"] = round(item["probability"], 4)

    return jsonify({"age": age, "salary": salary, "predictions": predictions})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
