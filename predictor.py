"""Shared model loading and prediction, used by the Flask and Streamlit apps."""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "car_price_model.pkl"
META_PATH = ROOT / "model" / "metadata.json"

LABELS = {
    "symboling": "Insurance risk rating (-2 safe … 3 risky)",
    "normalized-losses": "Normalized losses",
    "make": "Make",
    "fuel-type": "Fuel type",
    "aspiration": "Aspiration",
    "num-of-doors": "Number of doors",
    "body-style": "Body style",
    "drive-wheels": "Drive wheels",
    "engine-location": "Engine location",
    "wheel-base": "Wheel base (in)",
    "length": "Length (in)",
    "width": "Width (in)",
    "height": "Height (in)",
    "curb-weight": "Curb weight (lbs)",
    "engine-type": "Engine type",
    "num-of-cylinders": "Number of cylinders",
    "engine-size": "Engine size (cu in)",
    "fuel-system": "Fuel system",
    "bore": "Bore",
    "stroke": "Stroke",
    "compression-ratio": "Compression ratio",
    "horsepower": "Horsepower",
    "peak-rpm": "Peak RPM",
    "city-mpg": "City MPG",
    "highway-mpg": "Highway MPG",
}

# Form sections: (title, fields)
SECTIONS = [
    ("Car", ["make", "body-style", "num-of-doors", "drive-wheels", "engine-location", "symboling"]),
    ("Engine", ["engine-size", "horsepower", "num-of-cylinders", "engine-type", "fuel-type",
                "aspiration", "fuel-system", "peak-rpm", "bore", "stroke", "compression-ratio"]),
    ("Size & weight", ["curb-weight", "length", "width", "height", "wheel-base"]),
    ("Economy & other", ["city-mpg", "highway-mpg", "normalized-losses"]),
]


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_metadata() -> dict:
    return json.loads(META_PATH.read_text())


def defaults() -> dict:
    meta = load_metadata()
    d = {c: v["default"] for c, v in meta["numeric"].items()}
    d.update({c: v["default"] for c, v in meta["categorical"].items()})
    return d


def validate(raw: dict) -> dict:
    """Fill missing fields with defaults, coerce types, check values.

    Raises ValueError with a readable message on bad input.
    """
    meta = load_metadata()
    clean = defaults()
    errors = []
    for col, spec in meta["numeric"].items():
        if col in raw and raw[col] not in (None, ""):
            try:
                clean[col] = float(raw[col])
            except (TypeError, ValueError):
                errors.append(f"{col}: '{raw[col]}' is not a number")
    for col, spec in meta["categorical"].items():
        if col in raw and raw[col] not in (None, ""):
            val = str(raw[col]).strip().lower()
            if val not in spec["options"]:
                errors.append(f"{col}: '{raw[col]}' must be one of {spec['options']}")
            else:
                clean[col] = val
    if errors:
        raise ValueError("; ".join(errors))
    return clean


def out_of_range(clean: dict) -> list[str]:
    """Numeric fields outside the range seen in training (prediction less reliable)."""
    meta = load_metadata()
    return [
        f"{LABELS[c]} = {clean[c]:g} (trained on {s['min']:g}–{s['max']:g})"
        for c, s in meta["numeric"].items()
        if not s["min"] <= clean[c] <= s["max"]
    ]


def predict(raw: dict) -> dict:
    clean = validate(raw)
    pipe = load_model()
    X = pd.DataFrame([clean])[load_metadata()["feature_order"]]
    price = float(pipe.predict(X)[0])

    # Spread of the individual trees gives a price range.
    Xt = pipe.named_steps["pre"].transform(X)
    trees = np.array([t.predict(Xt)[0] for t in pipe.named_steps["model"].estimators_])
    low, high = np.percentile(trees, [10, 90])

    return {
        "price": round(price, 2),
        "low": round(float(low), 2),
        "high": round(float(high), 2),
        "warnings": out_of_range(clean),
        "inputs": clean,
    }
