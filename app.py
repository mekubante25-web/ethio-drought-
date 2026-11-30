import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ---------------------------------------------------------------------
# Drought Intelligence | Ethiopia
# Loads the fitted model produced by the training notebook/script.
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Drought Intelligence | Ethiopia",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).parent
MODEL_CANDIDATES = [
    ROOT / "outputs" / "ethiopian_drought_risk_model.joblib",
    ROOT / "ethiopian_drought_risk_model.joblib",
    ROOT / "models" / "ethiopian_drought_risk_model.joblib",
]
METADATA_CANDIDATES = [
    ROOT / "outputs" / "model_metadata.json",
    ROOT / "model_metadata.json",
    ROOT / "models" / "model_metadata.json",
]

RISK_ORDER = ["No Drought", "Moderate Drought", "Severe Drought"]
CATEGORICAL_FEATURES = [
    "Region", "Agro_Ecological_Zone", "Soil_Type", "Previous_Crop"
]
BASE_NUMERIC_FEATURES = [
    "Rainfall_mm", "Max_Temp_C", "Min_Temp_C", "Humidity_pct",
    "Evapotranspiration_mm", "Soil_Moisture_pct"
]
ALL_FEATURES = CATEGORICAL_FEATURES + BASE_NUMERIC_FEATURES + [
    "Mean_Temp_C", "Temperature_Range_C"
]

RECOMMENDATIONS = {
    "No Drought": {
        "crops": ["Teff", "Maize", "Wheat", "Barley", "Sorghum", "Common bean"],
        "actions": [
            "Use locally recommended planting dates and certified, suitable seed.",
            "Maintain soil fertility through locally appropriate organic and mineral inputs.",
            "Use contour farming, residue retention and other soil-conservation practices.",
            "Monitor rainfall and soil moisture during the growing season.",
            "Use integrated pest and disease management.",
        ],
    },
    "Moderate Drought": {
        "crops": ["Sorghum", "Pearl millet", "Early-maturing maize varieties", "Cowpea", "Chickpea"],
        "actions": [
            "Prefer locally tested, early-maturing or drought-tolerant varieties.",
            "Conserve soil moisture using mulch, residue cover and minimum soil disturbance where suitable.",
            "Harvest and store runoff safely using locally approved water-harvesting methods.",
            "Adjust planting decisions to verified onset-of-rain information.",
            "Prioritize limited supplemental irrigation for critical crop growth stages where water is available.",
            "Monitor crop condition and local drought advisories frequently.",
        ],
    },
    "Severe Drought": {
        "crops": ["Short-duration sorghum", "Pearl millet", "Cowpea"],
        "actions": [
            "Consult local agricultural extension staff before planting; avoid committing scarce seed and inputs without a rainfall outlook.",
            "Prioritize short-duration, locally proven drought-tolerant crops only where planting conditions remain viable.",
            "Protect remaining soil moisture with mulch and reduce avoidable soil disturbance.",
            "Prioritize available water for essential household and livestock needs and use irrigation only under a safe local water plan.",
            "Consider replanting or alternative livelihood decisions only with local extension guidance.",
            "Monitor food security, livestock condition and official early-warning information; seek support when needed.",
        ],
    },
}

# Theme
st.markdown("""
<style>
:root { --forest:#103b2d; --leaf:#1d7650; --mint:#e9f4ed; }
.block-container {padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1440px;}
[data-testid="stSidebar"] {background: #103b2d;}
[data-testid="stSidebar"] * {color: #f3fbf5 !important;}
.hero {
  background: linear-gradient(120deg,#103b2d 0%,#1d7650 100%);
  padding: 2rem 2.2rem; border-radius: 22px; color: white;
  box-shadow: 0 12px 32px rgba(16,59,45,.16); margin-bottom: 1.2rem;
}
.hero h1 {color:white; margin:0; font-size:2.35rem;}
.hero p {color:#d9eee2; margin:.55rem 0 0 0; font-size:1.05rem;}
.small-label {letter-spacing:.13em; text-transform:uppercase; font-size:.72rem; font-weight:700; color:#56b987;}
.metric-card {background:#f1f7f3; border:1px solid #dcebe1; padding:1rem 1.1rem; border-radius:15px;}
.info-note {background:#fff8e8; border-left:4px solid #d79b2b; padding:.9rem 1rem; border-radius:8px;}
</style>
""", unsafe_allow_html=True)

def first_existing(paths):
    return next((p for p in paths if p.exists()), None)

@st.cache_resource(show_spinner="Loading the trained drought-risk model...")
def load_model(model_path, model_mtime):
    return joblib.load(model_path)

@st.cache_data
def load_metadata(path, mtime):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

model_path = first_existing(MODEL_CANDIDATES)
metadata_path = first_existing(METADATA_CANDIDATES)
model = None
metadata = {}
load_error = None

if model_path:
    try:
        model = load_model(str(model_path), model_path.stat().st_mtime)
    except Exception as exc:
        load_error = str(exc)
if metadata_path:
    try:
        metadata = load_metadata(str(metadata_path), metadata_path.stat().st_mtime)
    except Exception:
        metadata = {}

with st.sidebar:
    st.markdown("## 🌾 Drought Intelligence")
    st.caption("ETHIOPIA / AGRICULTURAL RISK ANALYTICS")
    st.divider()
    page = st.radio(
        "NAVIGATION",
        ["Overview Dashboard", "Drought Prediction", "Crop Recommendation", "Model Performance", "About & Limitations"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Decision support • Not a replacement for local expert advice")
    if model is not None:
        st.success("Trained model loaded")
    else:
        st.warning("Model artifact not found")

st.markdown("""
<div class="hero">
  <div class="small-label">DROUGHT INTELLIGENCE / ETHIOPIA</div>
  <h1>🌍 Agricultural Drought Risk Platform</h1>
  <p>Machine-learning decision support for drought-risk classification and agricultural planning.</p>
</div>
""", unsafe_allow_html=True)

if not model:
    st.error("The trained model file is not available or could not be loaded.")
    st.markdown("""
    **Add your fitted model to the GitHub repository** in one of these locations:

    - `outputs/ethiopian_drought_risk_model.joblib` (recommended)
    - `ethiopian_drought_risk_model.joblib`
    - `models/ethiopian_drought_risk_model.joblib`

    Also add `outputs/model_metadata.json` if available. Generate both by running the final
    save-model cell of your training notebook/script. A Python training script alone is not
    the fitted model artifact.
    """)
    if load_error:
        st.code(load_error)
    st.stop()

def prepare_features(values):
    row = pd.DataFrame([values])
    row["Mean_Temp_C"] = (row["Max_Temp_C"] + row["Min_Temp_C"]) / 2
    row["Temperature_Range_C"] = row["Max_Temp_C"] - row["Min_Temp_C"]
    return row[ALL_FEATURES]

def make_prediction(values):
    x = prepare_features(values)
    probabilities = model.predict_proba(x)[0]
    class_ids = list(getattr(model, "classes_", range(len(probabilities))))
    label_map = metadata.get("risk_labels", RISK_ORDER)
    labels = [label_map[int(i)] if int(i) < len(label_map) else str(i) for i in class_ids]
    best_index = int(np.argmax(probabilities))
    return labels[best_index], dict(zip(labels, probabilities.astype(float))), float(probabilities[best_index])

if page == "Overview Dashboard":
    st.markdown("### Overview Dashboard")
    st.write("A unified view of the fitted model, its evaluation results and the decision-support workflow.")
    metrics = metadata.get("metrics", [])
    best_name = metadata.get("best_model_name", "Trained model")
    best_row = next((m for m in metrics if m.get("Model") == best_name), None)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected model", best_name)
    c2.metric("Test accuracy", f"{best_row.get('Test_Accuracy', 0):.1%}" if best_row else "Not provided")
    c3.metric("Macro F1", f"{best_row.get('Test_Macro_F1', 0):.3f}" if best_row else "Not provided")
    c4.metric("Balanced accuracy", f"{best_row.get('Test_Balanced_Accuracy', 0):.3f}" if best_row else "Not provided")
    st.markdown("#### Platform workflow")
    a, b, c = st.columns(3)
    with a:
        st.markdown("**01 · Assess conditions**")
        st.write("Enter rainfall, temperature, humidity, evapotranspiration and soil moisture.")
    with b:
        st.markdown("**02 · Predict risk**")
        st.write("The saved machine-learning pipeline returns a drought-risk category and class probabilities.")
    with c:
        st.markdown("**03 · Support decisions**")
        st.write("Review provisional crop and management suggestions for local expert validation.")
    if metrics:
        mdf = pd.DataFrame(metrics)
        if {"Model", "Test_Macro_F1", "Test_Accuracy"}.issubset(mdf.columns):
            st.markdown("#### Model evaluation snapshot")
            plot_df = mdf.melt(
                id_vars="Model",
                value_vars=[x for x in ["Test_Accuracy", "Test_Balanced_Accuracy", "Test_Macro_F1"] if x in mdf.columns],
                var_name="Metric", value_name="Score"
            )
            fig = px.bar(plot_df, x="Model", y="Score", color="Metric", barmode="group", range_y=[0,1],
                         template="plotly_white", title="Held-out test performance")
            st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="info-note">Interpret model scores in light of the dataset labels and validation design. The supplied target categories have not been independently verified as observed drought events.</div>', unsafe_allow_html=True)

elif page == "Drought Prediction":
    st.markdown("### Drought Risk Prediction")
    st.write("Enter observed or scenario conditions. Use consistent units and current local measurements.")
    with st.form("prediction_form"):
        st.markdown("#### Location and farm context")
        c1, c2 = st.columns(2)
        with c1:
            region = st.selectbox("Region", ["Amhara", "Oromia", "Tigray", "Afar", "Somali", "Sidama", "South Ethiopia", "Central Ethiopia", "Benishangul-Gumuz", "Gambella", "Harari", "Dire Dawa", "Addis Ababa"])
            agro = st.selectbox("Agro-ecological zone", ["Dega", "Woina Dega", "Kolla", "Bereha", "Other / not specified"])
            soil = st.selectbox("Soil type", ["Cambisols", "Vertisols", "Nitisols", "Leptosols", "Luvisols", "Fluvisols", "Andosols", "Other / not specified"])
        with c2:
            crop = st.selectbox("Previous crop", ["Teff", "Maize", "Wheat", "Barley", "Sorghum", "Pulses", "Chickpea", "Other / not specified"])
            st.caption("The selected categories should match the training dataset's category vocabulary where possible.")
        st.markdown("#### Climate and soil measurements")
        n1, n2, n3 = st.columns(3)
        with n1:
            rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=3000.0, value=450.0, step=10.0)
            tmax = st.number_input("Maximum temperature (°C)", min_value=-10.0, max_value=60.0, value=30.0, step=0.5)
        with n2:
            tmin = st.number_input("Minimum temperature (°C)", min_value=-20.0, max_value=50.0, value=16.0, step=0.5)
            humidity = st.number_input("Relative humidity (%)", min_value=0.0, max_value=100.0, value=55.0, step=1.0)
        with n3:
            et = st.number_input("Evapotranspiration (mm)", min_value=0.0, max_value=30.0, value=5.0, step=0.1)
            moisture = st.number_input("Soil moisture (%)", min_value=0.0, max_value=100.0, value=25.0, step=1.0)
        submitted = st.form_submit_button("🌦️ Predict drought risk", type="primary", use_container_width=True)
    if submitted:
        if tmax < tmin:
            st.error("Maximum temperature must be greater than or equal to minimum temperature.")
        else:
            inputs = {
                "Region": region, "Agro_Ecological_Zone": agro, "Soil_Type": soil,
                "Previous_Crop": crop, "Rainfall_mm": rainfall, "Max_Temp_C": tmax,
                "Min_Temp_C": tmin, "Humidity_pct": humidity,
                "Evapotranspiration_mm": et, "Soil_Moisture_pct": moisture,
            }
            try:
                risk, probs, confidence = make_prediction(inputs)
                st.session_state["latest_prediction"] = {"risk": risk, "probs": probs, "confidence": confidence, "inputs": inputs}
                st.markdown("### Prediction result")
                color = {"No Drought":"#23845a", "Moderate Drought":"#d59a28", "Severe Drought":"#bd4b43"}.get(risk, "#1d7650")
                st.markdown(f'<div style="background:{color};padding:1.2rem 1.4rem;border-radius:16px;color:white"><div style="font-size:.8rem;letter-spacing:.1em">PREDICTED DROUGHT CATEGORY</div><div style="font-size:2rem;font-weight:800">{risk}</div><div>Model confidence (maximum class probability): {confidence:.1%}</div></div>', unsafe_allow_html=True)
                p1, p2, p3 = st.columns(3)
                for col, label in zip([p1,p2,p3], RISK_ORDER):
                    col.metric(label, f"{probs.get(label, 0):.1%}")
                prob_df = pd.DataFrame({"Risk category": list(probs.keys()), "Probability": list(probs.values())})
                fig = px.bar(prob_df, x="Risk category", y="Probability", color="Risk category", range_y=[0,1], template="plotly_white")
                st.plotly_chart(fig, use_container_width=True)
                if confidence < 0.60:
                    st.warning("Low-confidence prediction. Treat this result cautiously and seek local extension advice.")
                st.caption("Confidence is the model's maximum predicted class probability; it is not a guarantee of correctness.")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

elif page == "Crop Recommendation":
    st.markdown("### Crop Recommendation & Agricultural Actions")
    st.write("Recommendations are selected from the project's provisional rule table based on the predicted risk category.")
    latest = st.session_state.get("latest_prediction")
    if latest:
        selected_risk = latest["risk"]
        st.info(f"Latest prediction: **{selected_risk}**")
    else:
        selected_risk = st.selectbox("Select drought-risk category", RISK_ORDER, index=1)
    rec = RECOMMENDATIONS[selected_risk]
    left, right = st.columns([1,1])
    with left:
        st.markdown("#### Candidate crops")
        for item in rec["crops"]:
            st.markdown(f"- {item}")
    with right:
        st.markdown("#### Suggested agricultural actions")
        for i, item in enumerate(rec["actions"], 1):
            st.markdown(f"{i}. {item}")
    st.warning("These are provisional suggestions from the supplied project code, not recommendations learned by the ML model. Confirm crop suitability with local agricultural extension experts, considering altitude, agroecology, soil, planting calendar, seed availability and markets.")

elif page == "Model Performance":
    st.markdown("### Model Performance & Validation")
    metrics = metadata.get("metrics", [])
    if metrics:
        mdf = pd.DataFrame(metrics)
        st.dataframe(mdf, use_container_width=True, hide_index=True)
        cols = [c for c in ["CV_Macro_F1", "Test_Accuracy", "Test_Balanced_Accuracy", "Test_Macro_F1"] if c in mdf.columns]
        if cols:
            plot_df = mdf.melt(id_vars="Model", value_vars=cols, var_name="Metric", value_name="Score")
            fig = px.bar(plot_df, x="Model", y="Score", color="Metric", barmode="group", range_y=[0,1], template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No evaluation metrics were found in model_metadata.json. Add the metadata file created by the training script to display scores.")
    location_scores = metadata.get("location_holdout_macro_f1", {})
    if location_scores:
        st.markdown("#### Location holdout macro F1")
        st.dataframe(pd.DataFrame([{"Model": k, "Location holdout macro F1": v} for k,v in location_scores.items()]), use_container_width=True, hide_index=True)
    st.markdown("#### Interpretation")
    st.write("Macro F1 gives equal weight to each drought category. Balanced accuracy is the average recall across categories. Review the class-wise classification report and confusion matrix from the training run as well.")

elif page == "About & Limitations":
    st.markdown("### About this platform")
    st.write("This Streamlit application loads the fitted scikit-learn/XGBoost pipeline created by the project's training workflow.")
    st.markdown("#### Model information")
    st.write(f"**Selected model:** {metadata.get('best_model_name', 'Not recorded')}")
    st.write(f"**Risk categories:** {', '.join(metadata.get('risk_labels', RISK_ORDER))}")
    st.write(f"**Model file:** `{model_path.relative_to(ROOT) if model_path.is_relative_to(ROOT) else model_path.name}`")
    st.markdown("#### Important limitations")
    limitations = metadata.get("limitations", [
        "The model classifies the supplied dataset labels; independent drought-event validation is not provided.",
        "The dataset has no observation date, so future-year temporal validation is not possible.",
        "The recommendations are provisional rules and require local agronomic validation.",
        "This application is decision support, not an official drought early-warning service.",
    ])
    for item in limitations:
        st.markdown(f"- {item}")
    st.markdown("#### Responsible use")
    st.write("Do not use one model output as the sole basis for planting, irrigation, or livelihood decisions. Compare results with official weather forecasts, drought bulletins and local extension guidance.")

st.divider()
st.caption("Drought Intelligence • Ethiopia Agricultural Risk Analytics | Research prototype")
