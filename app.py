"""
app.py  —  Flat Rent Prediction & Recommendation API
─────────────────────────────────────────────────────
Endpoints:
  GET  /health        →  liveness check
  GET  /metadata      →  valid cities, localities, furnishing types, ranges
  POST /predict       →  predict rent for one flat specification
  POST /recommend     →  list real matching flats from the dataset

Run locally:
    python app.py
    # API available at http://localhost:5000

Deploy on Render:
    Start command → python app.py
"""

import os
import json
import pickle
import logging

import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS

# ──────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
)
log = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────
# App & CORS
# ──────────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)   # allow all origins — tighten in production if needed

# ──────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_PATH = os.path.join(BASE_DIR, "data.csv")

# ──────────────────────────────────────────────────────────────────────
# Load artefacts at startup
# ──────────────────────────────────────────────────────────────────────
def load_artefacts():
    """Load model, scaler, encoders, metadata and dataset."""
    with open(os.path.join(MODEL_DIR, "best_model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "preprocessor.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "label_encoders.pkl"), "rb") as f:
        label_encoders = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "model_metadata.json")) as f:
        meta = json.load(f)
    df = pd.read_csv(DATA_PATH)
    # strip whitespace from string columns
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    return model, scaler, label_encoders, meta, df


try:
    MODEL, SCALER, LABEL_ENC, META, DATASET = load_artefacts()
    FEATURE_COLS = META["feature_cols"]
    log.info("✔ Artefacts loaded. Best model: %s", META["best_model"])
except Exception as exc:
    log.error("Could not load artefacts: %s  — run train_model.py first.", exc)
    MODEL = SCALER = LABEL_ENC = META = DATASET = None
    FEATURE_COLS = []

# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────
FURNISHING_ALIASES = {
    "semi":           "Semi-Furnished",
    "semi-furnished": "Semi-Furnished",
    "semi furnished": "Semi-Furnished",
    "unfurnished":    "Unfurnished",
    "un-furnished":   "Unfurnished",
    "furnished":      "Furnished",
}


def normalise_furnishing(val: str) -> str:
    """Normalise furnishing string to canonical form."""
    return FURNISHING_ALIASES.get(val.lower().strip(), val.strip())


def encode_feature(col: str, val: str) -> int:
    """Label-encode a categorical value; raise ValueError if unknown."""
    le      = LABEL_ENC[col]
    classes = list(le.classes_)
    val_stripped = val.strip()
    if val_stripped not in classes:
        raise ValueError(f"Unknown {col} '{val_stripped}'. Valid values: {classes}")
    return int(le.transform([val_stripped])[0])


def build_feature_vector(data: dict) -> np.ndarray:
    """Convert a request dict into a scaled (1, n_features) numpy array."""
    furnishing = normalise_furnishing(data.get("furnishing", ""))
    row = [
        float(data["area"]),
        int(data["beds"]),
        int(data["bathrooms"]),
        int(data.get("balconies", 0)),
        float(data.get("area_rate", 0)),
        encode_feature("city",       data["city"]),
        encode_feature("locality",   data["locality"]),
        encode_feature("furnishing", furnishing),
    ]
    return SCALER.transform([row])


def flat_to_dict(row: pd.Series) -> dict:
    """Serialize a dataset row to a JSON-safe dict."""
    return {
        "house_type": row.get("house_type", ""),
        "locality":   row["locality"],
        "city":       row["city"],
        "area":       float(row["area"]),
        "beds":       int(row["beds"]),
        "bathrooms":  int(row["bathrooms"]),
        "balconies":  int(row["balconies"]),
        "furnishing": row["furnishing"],
        "area_rate":  float(row["area_rate"]),
        "rent":       float(row["rent"]),
    }


def model_not_loaded():
    return jsonify({"error": "Model not loaded — run train_model.py first."}), 503


# ──────────────────────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    """Liveness check."""
    return jsonify({
        "status":       "ok",
        "model_loaded": MODEL is not None,
        "best_model":   META["best_model"] if META else None,
    })


@app.route("/metadata", methods=["GET"])
def metadata():
    """
    Return valid input values and ranges so the frontend
    can build dynamic dropdowns / validation.
    """
    if not META:
        return model_not_loaded()
    return jsonify({
        "cities":        META["cities"],
        "localities":    META["localities"],
        "furnishings":   META["furnishings"],
        "beds_range":    META["beds_range"],
        "area_range":    META["area_range"],
        "rent_range":    META["rent_range"],
        "model_results": META["model_results"],
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict the rent for ONE flat specification.

    Required JSON fields:
        city        — string   e.g. "Pune"
        locality    — string   e.g. "Hinjewadi"
        area        — number   sq ft
        beds        — int
        bathrooms   — int
        furnishing  — string   "Furnished" | "Semi-Furnished" | "Unfurnished"

    Optional JSON fields:
        balconies   — int     (default 0)
        area_rate   — number  ₹ per sq ft (default 0)

    Response:
        predicted_rent_inr   — float
        input_summary        — echo of normalised inputs
    """
    if not MODEL:
        return model_not_loaded()

    data    = request.get_json(force=True) or {}
    required = ["city", "locality", "area", "beds", "bathrooms", "furnishing"]
    missing  = [k for k in required if k not in data]
    if missing:
        return jsonify({"error": f"Missing required fields: {missing}"}), 400

    try:
        X              = build_feature_vector(data)
        predicted_rent = float(MODEL.predict(X)[0])
        return jsonify({
            "predicted_rent_inr": round(predicted_rent, 2),
            "input_summary": {
                "city":       data["city"],
                "locality":   data["locality"],
                "area_sqft":  data["area"],
                "beds":       int(data["beds"]),
                "bathrooms":  int(data["bathrooms"]),
                "balconies":  int(data.get("balconies", 0)),
                "furnishing": normalise_furnishing(data.get("furnishing", "")),
                "area_rate":  float(data.get("area_rate", 0)),
            },
        })
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        log.exception("Unexpected error in /predict")
        return jsonify({"error": str(exc)}), 500


@app.route("/recommend", methods=["POST"])
def recommend():
    if DATASET is None:
        return model_not_loaded()

    data = request.get_json(force=True) or {}

    required = ["city", "beds", "max_rent"]
    missing = [k for k in required if k not in data]
    if missing:
        return jsonify({"error": f"Missing required fields: {missing}"}), 400

    try:
        df = DATASET.copy()

        # ─────────────────────────────
        # 1. BASIC FILTER (ONLY IMPORTANT ONES)
        # ─────────────────────────────
        df = df[df["city"].str.lower() == data["city"].lower()]

        # Relaxed filters (not strict)
        df = df[df["beds"] >= int(data["beds"]) - 1]

        df = df[df["rent"] <= float(data["max_rent"]) * 1.3]

        # ─────────────────────────────
        # 2. OPTIONAL FILTERS (SOFT)
        # ─────────────────────────────
        locality = data.get("locality", "").strip().lower()
        furnishing = data.get("furnishing", "").strip().lower()

        # ─────────────────────────────
        # 3. PREDICT RENT (ML)
        # ─────────────────────────────
        try:
            X = build_feature_vector(data)
            predicted_rent = float(MODEL.predict(X)[0])
        except:
            predicted_rent = float(data["max_rent"])

        # ─────────────────────────────
        # 4. SCORING SYSTEM (CORE LOGIC 🔥)
        # ─────────────────────────────
        df["score"] = 0

        # locality match (high weight)
        if locality:
            df["score"] += df["locality"].str.lower().str.contains(locality).astype(int) * 5

        # beds similarity
        df["score"] += (df["beds"] == int(data["beds"])).astype(int) * 3

        # bathrooms match
        if "bathrooms" in data:
            df["score"] += (df["bathrooms"] >= int(data["bathrooms"])).astype(int) * 2

        # balconies match
        if "balconies" in data:
            df["score"] += (df["balconies"] >= int(data["balconies"])).astype(int)

        # furnishing match
        if furnishing:
            df["score"] += (
                df["furnishing"].str.lower() == furnishing
            ).astype(int) * 2

        # rent closeness (VERY IMPORTANT)
        df["score"] += 1 / (1 + abs(df["rent"] - predicted_rent))

        # area similarity
        if "area" in data:
            df["score"] += 1 / (1 + abs(df["area"] - float(data["area"])))

        # ─────────────────────────────
        # 5. SORT + LIMIT
        # ─────────────────────────────
        df = df.sort_values("score", ascending=False)

        top_n = min(int(data.get("top_n", 10)), 50)
        df = df.head(top_n)

        flats = [flat_to_dict(row) for _, row in df.iterrows()]

        return jsonify({
            "predicted_rent": round(predicted_rent, 2),
            "total_found": len(flats),
            "flats": flats
        })

    except Exception as exc:
        log.exception("Error in /recommend")
        return jsonify({"error": str(exc)}), 500


# ──────────────────────────────────────────────────────────────────────
# Entry point (VERY IMPORTANT 🔥)
# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print("🚀 Starting Flask server...")
    app.run(host="0.0.0.0", port=port, debug=True)