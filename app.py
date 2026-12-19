import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Employee Attrition Predictor", page_icon="👥", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background-color: #e8f5e9; color: #1b1b1b; }
    [data-testid="stSidebar"] { background-color: #d7eddb; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Fields shown up front. Edit this list to change what appears.
KEY_FIELDS = [
    "OverTime", "MonthlyIncome", "Age", "JobRole", "MaritalStatus", "BusinessTravel",
    "TotalWorkingYears", "YearsAtCompany", "StockOptionLevel",
    "JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance",
]


@st.cache_resource
def load_assets():
    lr = joblib.load("lr_model.joblib")
    rf = joblib.load("rf_model.joblib")
    with open("meta.json") as f:
        meta = json.load(f)
    return lr, rf, meta


lr, rf, meta = load_assets()
all_fields = meta["features"]
key_fields = [f for f in KEY_FIELDS if f in all_fields]
other_fields = [f for f in all_fields if f not in key_fields]


def render_field(name, container):
    if name in meta["categorical"]:
        info = meta["categorical"][name]
        return container.selectbox(name, info["options"],
                                   index=info["options"].index(info["default"]), key=name)
    info = meta["numeric"][name]
    return container.number_input(name, min_value=info["min"], max_value=info["max"],
                                  value=info["median"], step=1, key=name)


st.title("👥 Employee Attrition Predictor")
st.caption("Logistic Regression + Random Forest. Enter an employee's key details to estimate the chance they leave.")

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05,
                          help="Lower = flag more employees as at-risk (catches more leavers, more false alarms).")

inputs = {}

st.subheader("Key details")
cols = st.columns(3)
for i, name in enumerate(key_fields):
    inputs[name] = render_field(name, cols[i % 3])

with st.expander("More details (optional)"):
    cols = st.columns(3)
    for i, name in enumerate(other_fields):
        inputs[name] = render_field(name, cols[i % 3])

if st.button("Predict attrition risk", type="primary"):
    row = pd.DataFrame([inputs])[all_fields]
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
