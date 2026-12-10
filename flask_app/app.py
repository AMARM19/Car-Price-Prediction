"""Flask web app + JSON API for car price prediction.

Run from the project root:  python flask_app/app.py   ->  http://localhost:5000
"""
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import predictor  # noqa: E402

app = Flask(__name__)


def page_context(values: dict, **extra) -> dict:
    meta = predictor.load_metadata()
    return dict(
        sections=predictor.SECTIONS,
        labels=predictor.LABELS,
        numeric=meta["numeric"],
        categorical=meta["categorical"],
        metrics=meta["metrics"],
        values=values,
        **extra,
    )


@app.route("/")
def home():
    return render_template("index.html", **page_context(predictor.defaults()))


@app.route("/predict", methods=["POST"])
def predict_form():
    values = {**predictor.defaults(), **request.form.to_dict()}
    try:
        result = predictor.predict(request.form.to_dict())
        return render_template("index.html", **page_context(result["inputs"], result=result))
    except ValueError as e:
        return render_template("index.html", **page_context(values, error=str(e))), 400


@app.route("/api/predict", methods=["POST"])
def predict_api():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object of car features"), 400
    try:
        return jsonify(predictor.predict(data))
    except ValueError as e:
        return jsonify(error=str(e)), 400


@app.route("/api/schema")
def schema():
    meta = predictor.load_metadata()
    return jsonify(numeric=meta["numeric"], categorical=meta["categorical"], metrics=meta["metrics"])


@app.route("/health")
def health():
    predictor.load_model()
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
