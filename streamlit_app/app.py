"""Streamlit UI for car price prediction.

Run from the project root:  streamlit run streamlit_app/app.py  ->  http://localhost:8501

By default it uses the model directly. Set API_URL (e.g. http://localhost:5000)
to send predictions to the Flask API instead.
"""
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import predictor  # noqa: E402

API_URL = os.environ.get("API_URL", "").rstrip("/")

st.set_page_config(page_title="Car Price Prediction", page_icon="🚗", layout="wide")

meta = predictor.load_metadata()
m = meta["metrics"]
defaults = predictor.defaults()


def run_prediction(values: dict) -> dict:
    if API_URL:
        import requests
        r = requests.post(f"{API_URL}/api/predict", json=values, timeout=15)
        body = r.json()
        if r.status_code != 200:
            raise ValueError(body.get("error", r.text))
        return body
    return predictor.predict(values)


st.title("🚗 Car Price Prediction")
st.caption(
    "Estimate a car's price from its specifications. Random Forest trained on the "
    "1985 Auto Imports dataset (201 cars). Defaults are the typical car in the data."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Test R²", m["test_r2"])
c2.metric("CV R² (5-fold)", f"{m['cv_r2_mean']} ± {m['cv_r2_std']}")
c3.metric("Avg error (MAPE)", f"{m['test_mape_pct']}%")
c4.metric("MAE", f"${m['test_mae']:,.0f}")

tab_predict, tab_model = st.tabs(["Predict", "About the model"])

with tab_predict:
    with st.form("car"):
        values = {}
        for title, fields in predictor.SECTIONS:
            st.subheader(title)
            cols = st.columns(3)
            for i, f in enumerate(fields):
                col = cols[i % 3]
                label = predictor.LABELS[f]
                if f in meta["categorical"]:
                    opts = meta["categorical"][f]["options"]
                    values[f] = col.selectbox(label, opts, index=opts.index(defaults[f]), key=f)
                else:
                    spec = meta["numeric"][f]
                    is_int = all(float(v).is_integer() for v in (spec["min"], spec["max"], spec["default"])) \
                        and f not in ("bore", "stroke", "compression-ratio")
                    values[f] = col.number_input(
                        label,
                        value=int(spec["default"]) if is_int else float(spec["default"]),
                        step=1 if is_int else 0.1,
                        help=f"Seen in training: {spec['min']:g} – {spec['max']:g}",
                        key=f,
                    )
        submitted = st.form_submit_button("Predict price", type="primary", use_container_width=True)

    if submitted:
        try:
            with st.spinner("Predicting…"):
                res = run_prediction(values)
        except Exception as e:  # noqa: BLE001
            st.error(f"Couldn't predict: {e}")
        else:
            st.success(f"### Estimated price: ${res['price']:,.0f}")
            st.write(f"Likely range: **${res['low']:,.0f} – ${res['high']:,.0f}** "
                     "(10th–90th percentile of the forest's trees)")
            if res["warnings"]:
                st.warning("Some inputs are outside the training range, so treat this with care:\n\n"
                           + "\n".join(f"- {w}" for w in res["warnings"]))

with tab_model:
    st.subheader("What drives the price")
    import altair as alt
    imp = (pd.Series(meta["importance"]).head(12).rename(index=predictor.LABELS)
           .rename_axis("feature").reset_index(name="importance"))
    st.altair_chart(
        alt.Chart(imp).mark_bar().encode(
            x=alt.X("importance:Q", title="Importance", axis=alt.Axis(format="%")),
            y=alt.Y("feature:N", sort="-x", title=None),
            tooltip=["feature", alt.Tooltip("importance:Q", format=".1%")],
        ),
        use_container_width=True,
    )
    st.markdown(
        f"""
- **Model:** scikit-learn Pipeline: median / most-frequent imputation, one-hot encoding,
  RandomForestRegressor (300 trees, `random_state=42`).
- **Evaluation:** 80/20 split, {m['n_train']} train / {m['n_test']} test cars.
  Test R² {m['test_r2']}, RMSE ${m['test_rmse']:,.0f}, MAE ${m['test_mae']:,.0f}.
- Prices are 1985 US dollars, from ${meta['price_min']:,.0f} to ${meta['price_max']:,.0f}.
- Mode: {"Flask API at " + API_URL if API_URL else "local model"}.
"""
    )
