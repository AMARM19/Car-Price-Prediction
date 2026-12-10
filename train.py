"""Train the car price model and save it to model/.

Run:  python train.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "auto_imports.csv"
MODEL_DIR = ROOT / "model"

COLUMNS = [
    "symboling", "normalized-losses", "make", "fuel-type", "aspiration",
    "num-of-doors", "body-style", "drive-wheels", "engine-location",
    "wheel-base", "length", "width", "height", "curb-weight", "engine-type",
    "num-of-cylinders", "engine-size", "fuel-system", "bore", "stroke",
    "compression-ratio", "horsepower", "peak-rpm", "city-mpg", "highway-mpg",
    "price",
]
CATEGORICAL = [
    "make", "fuel-type", "aspiration", "num-of-doors", "body-style",
    "drive-wheels", "engine-location", "engine-type", "num-of-cylinders",
    "fuel-system",
]
NUMERIC = [c for c in COLUMNS if c not in CATEGORICAL + ["price"]]
TARGET = "price"


def load_data() -> pd.DataFrame:
    # '?' marks missing values in this dataset; reading it as NaN keeps
    # bore / stroke / horsepower / peak-rpm numeric.
    df = pd.read_csv(DATA, header=None, names=COLUMNS, na_values="?")
    return df.dropna(subset=[TARGET]).reset_index(drop=True)


def build_pipeline() -> Pipeline:
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])
    model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    return Pipeline([("pre", pre), ("model", model)])


def main() -> None:
    df = load_data()
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipe = build_pipeline()
    cv_r2 = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2")
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    metrics = {
        "cv_r2_mean": round(float(cv_r2.mean()), 3),
        "cv_r2_std": round(float(cv_r2.std()), 3),
        "test_r2": round(float(r2_score(y_test, pred)), 3),
        "test_mae": round(float(mean_absolute_error(y_test, pred)), 0),
        "test_rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 0),
        "test_mape_pct": round(float(np.mean(np.abs((y_test - pred) / y_test)) * 100), 1),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }

    # Refit on all rows for the saved model.
    pipe.fit(X, y)

    # Feature importance summed back to the original columns.
    names = pipe.named_steps["pre"].get_feature_names_out()
    imp = pipe.named_steps["model"].feature_importances_
    importance: dict[str, float] = {}
    for n, v in zip(names, imp):
        col = n.split("__", 1)[1]
        base = next((c for c in CATEGORICAL if col.startswith(c + "_")), col)
        importance[base] = importance.get(base, 0.0) + float(v)
    importance = dict(sorted(importance.items(), key=lambda kv: -kv[1]))

    metadata = {
        "numeric": {
            c: {
                "min": float(df[c].min()),
                "max": float(df[c].max()),
                "default": float(df[c].median()),
            }
            for c in NUMERIC
        },
        "categorical": {
            c: {
                "options": sorted(df[c].dropna().unique().tolist()),
                "default": str(df[c].mode()[0]),
            }
            for c in CATEGORICAL
        },
        "feature_order": NUMERIC + CATEGORICAL,
        "metrics": metrics,
        "importance": {k: round(v, 4) for k, v in importance.items()},
        "price_min": float(y.min()),
        "price_max": float(y.max()),
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_DIR / "car_price_model.pkl")
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))

    print(f"Rows: {len(df)}  |  features: {len(NUMERIC)} numeric + {len(CATEGORICAL)} categorical")
    print(json.dumps(metrics, indent=2))
    print("Top features:", list(importance)[:5])
    print("Saved model/car_price_model.pkl and model/metadata.json")


if __name__ == "__main__":
    main()
