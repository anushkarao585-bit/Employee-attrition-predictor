import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Employee Attrition Predictor", page_icon="👥", layout="wide")


@st.cache_resource
def load_assets():
    lr = joblib.load("lr_model.joblib")
    rf = joblib.load("rf_model.joblib")
    with open("meta.json") as f:
        meta = json.load(f)
    return lr, rf, meta


lr, rf, meta = load_assets()

st.title("👥 Employee Attrition Predictor")
st.caption("Logistic Regression + Random Forest. Enter an employee's details to estimate the chance they leave.")

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05,
                          help="Lower = flag more employees as at-risk (catches more leavers, more false alarms).")

inputs = {}
st.subheader("Employee details")

cat_names = list(meta["categorical"].keys())
num_names = list(meta["numeric"].keys())

cols = st.columns(3)
for i, name in enumerate(cat_names):
    info = meta["categorical"][name]
    with cols[i % 3]:
        inputs[name] = st.selectbox(name, info["options"], index=info["options"].index(info["default"]))

cols = st.columns(4)
for i, name in enumerate(num_names):
    info = meta["numeric"][name]
    with cols[i % 4]:
        inputs[name] = st.number_input(name, min_value=info["min"], max_value=info["max"],
                                       value=info["median"], step=1)

if st.button("Predict attrition risk", type="primary"):
    row = pd.DataFrame([inputs])[meta["features"]]
    p_lr = float(lr.predict_proba(row)[0, 1])
    p_rf = float(rf.predict_proba(row)[0, 1])
    p_avg = (p_lr + p_rf) / 2

    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Logistic Regression", f"{p_lr:.1%}")
    c2.metric("Random Forest", f"{p_rf:.1%}")
    c3.metric("Combined (average)", f"{p_avg:.1%}")
    st.progress(min(max(p_avg, 0.0), 1.0))

    if p_avg >= threshold:
        st.error(f"⚠️ High attrition risk ({p_avg:.1%} ≥ threshold {threshold:.0%})")
    else:
        st.success(f"✅ Low attrition risk ({p_avg:.1%} < threshold {threshold:.0%})")
