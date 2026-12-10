# Car Price Prediction: Flask + Streamlit

Predicts a car's price from its specifications (1985 Auto Imports dataset, 201 cars, 25 features)
with a Random Forest regressor, served two ways:

* **Flask** web form + JSON REST API: `flask_app/`
* **Streamlit** interactive UI: `streamlit_app/`

## Live demo

| App | Link |
|---|---|
| Streamlit UI | https://car-price-ui.onrender.com |
| Flask web form + API | https://car-price-api-two0.onrender.com |
| API health check | https://car-price-api-two0.onrender.com/health |

Hosted on Render's free plan: the first visit after a quiet period can take up to a minute while the app wakes up.

## Model results

| Metric | Value |
|---|---|
| Test R² (80/20 split) | 0.927 |
| 5-fold CV R² (train set) | 0.86 ± 0.05 |
| Test MAE | $1,894 |
| Test MAPE | 10.3% |

Engine size and curb weight drive most of the price, followed by highway MPG, width and horsepower.
Each prediction also gives a likely range (10th–90th percentile of the forest's 300 trees).

## Project layout

```
data/auto_imports.csv        dataset (no header, '?' = missing)
train.py                     cleaning + sklearn Pipeline + training; writes model/
model/car_price_model.pkl    trained Pipeline (imputers + one-hot + RandomForest)
model/metadata.json          input options, defaults, ranges, metrics, importances
predictor.py                 shared load / validate / predict code
flask_app/app.py             Flask: web form (/), JSON API (/api/predict, /api/schema, /health)
streamlit_app/app.py         Streamlit UI
```

## Run it

```bash
pip install -r requirements.txt
python train.py                        # optional, retrains the model (~10 s)
python flask_app/app.py                # http://localhost:5000
streamlit run streamlit_app/app.py     # http://localhost:8501
```

By default Streamlit uses the model directly. To make it call the Flask API instead:

```bash
# PowerShell
$env:API_URL="http://localhost:5000"; streamlit run streamlit_app/app.py
```

## API example

```bash
curl -X POST http://localhost:5000/api/predict -H "Content-Type: application/json" \
     -d '{"make": "bmw", "engine-size": 209, "horsepower": 182, "num-of-cylinders": "six", "drive-wheels": "rwd"}'
```

```json
{"price": 32114.0, "low": 28176.0, "high": 40996.0, "warnings": [], "inputs": {...}}
```

Missing fields fall back to the typical value in the data. Unknown categories or non-numeric
values return HTTP 400 with a message. Values outside the training range are accepted, but the
response lists them under `warnings`.

## Notes on the data cleaning

* The CSV has no header and uses `?` for missing values. It is read with `na_values="?"` so that
  `bore`, `stroke`, `horsepower` and `peak-rpm` stay numeric. (Reading them as text one-hot encodes
  every distinct horsepower value as its own column, so unseen values are ignored.)
* Missing numeric values → median; missing categories → most frequent. This is done inside the
  pipeline, so the same steps run at prediction time.
* Prices are in 1985 US dollars.

## Deploy (Render / any host)

Flask: `gunicorn flask_app.app:app`. Streamlit: `streamlit run streamlit_app/app.py --server.port $PORT --server.address 0.0.0.0`.
