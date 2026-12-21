import numpy as np
import pandas as pd
import streamlit as st

from src.data_generator import SEVERITY_LABELS, LITHOLOGY
from src.model import train_model, FEATURES

st.set_page_config(page_title="Landslide Severity Pilot", layout="wide")
st.title("Landslide Severity Prediction")
st.caption(
    "Demonstration pilot. The model is trained on synthetic data and must not be "
    "used for real hazard decisions."
)


@st.cache_resource(show_spinner="Training model on synthetic data...")
def load():
    return train_model()


model, df, metrics = load()

tab_predict, tab_data, tab_perf = st.tabs(["Predict", "Data explorer", "Model performance"])

# ---------- Predict ----------
with tab_predict:
    st.write("Adjust the site conditions and get a predicted landslide severity.")
    c1, c2 = st.columns(2)
    with c1:
        elevation = st.slider("Elevation (m)", 200, 2500, 800, 10)
        slope = st.slider("Slope (degrees)", 0, 70, 25)
        lith = st.selectbox("Lithology", list(LITHOLOGY.keys()),
                            format_func=lambda k: LITHOLOGY[k])
        dist = st.slider("Distance to fault (km)", 0.0, 40.0, 5.0, 0.5)
    with c2:
        rain3 = st.slider("Rainfall, last 3 days (mm)", 0, 250, 40)
        rain30 = st.slider("Rainfall, last 30 days (mm)", 0, 800, 150)
        moisture = st.slider("Soil moisture (volumetric fraction)", 0.05, 0.60, 0.35, 0.01)
        ndvi = st.slider("Vegetation index (NDVI)", -0.10, 0.90, 0.50, 0.01)

    if st.button("Predict severity", type="primary"):
        x = pd.DataFrame(
            [[elevation, slope, rain3, rain30, moisture, ndvi, dist, lith]],
            columns=FEATURES,
        )
        x["lithology"] = x["lithology"].astype(int)
        proba = model.predict_proba(x)[0]
        pred = int(np.argmax(proba))

        st.subheader(f"Predicted severity: {SEVERITY_LABELS[pred]}")
        st.bar_chart(pd.DataFrame({"probability": proba}, index=SEVERITY_LABELS))

# ---------- Data explorer ----------
with tab_data:
    st.write(f"Synthetic dataset: {len(df):,} sites")
    st.write("Severity distribution:")
    counts = df["severity"].map(dict(enumerate(SEVERITY_LABELS))).value_counts()
    st.bar_chart(counts)
    st.write("Sample of sites (map):")
    st.map(df.sample(min(1000, len(df)), random_state=1)[["lat", "lon"]])
    st.write("Sample rows:")
    st.dataframe(df.head(50), use_container_width=True)

# ---------- Performance ----------
with tab_perf:
    st.metric("Macro F1 score (held-out 20%)", f"{metrics['macro_f1']:.3f}")
    st.write("Confusion matrix (rows = actual, columns = predicted):")
    cm = pd.DataFrame(metrics["confusion"], index=SEVERITY_LABELS, columns=SEVERITY_LABELS)
    st.dataframe(cm, use_container_width=True)
    st.write("Per-class report:")
    report = pd.DataFrame(metrics["report"]).T.loc[SEVERITY_LABELS, ["precision", "recall", "f1-score", "support"]]
    st.dataframe(report.round(3), use_container_width=True)
    st.info(
        "Scores are high partly because the synthetic labels come from a rule-based risk "
        "formula. They show the pipeline works, not real-world accuracy. Real validation "
        "requires observed landslide inventories."
    )