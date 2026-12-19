import json

import altair as alt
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

RED, GREEN = "#e53935", "#43a047"


def clean(name):
    """'cat__JobRole_Sales Executive' -> 'JobRole: Sales Executive'"""
    return name.split("__", 1)[-1].replace("_", ": ", 1)


@st.cache_resource
def load_assets():
    lr = joblib.load("lr_model.joblib")
    rf = joblib.load("rf_model.joblib")
    with open("meta.json") as f:
        meta = json.load(f)
    names = [clean(n) for n in rf.named_steps["pre"].get_feature_names_out()]
    imp = (pd.Series(rf.named_steps["clf"].feature_importances_, index=names)
           .sort_values(ascending=False).head(10))
    imp = imp.rename_axis("Feature").reset_index(name="Importance")
    return lr, rf, meta, imp


lr, rf, meta, rf_imp = load_assets()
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


def chart_models(p_lr, p_rf, p_avg, threshold):
    df = pd.DataFrame({"Model": ["Logistic Regression", "Random Forest", "Combined"],
                       "Risk": [p_lr, p_rf, p_avg]})
    bars = alt.Chart(df).mark_bar().encode(
        x=alt.X("Model:N", sort=None, axis=alt.Axis(labelAngle=0, title=None)),
        y=alt.Y("Risk:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title="Probability of leaving")),
        color=alt.condition(alt.datum.Risk >= threshold, alt.value(RED), alt.value(GREEN)),
        tooltip=["Model", alt.Tooltip("Risk:Q", format=".1%")],
    )
    line = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(
        color="#555", strokeDash=[6, 4], size=2).encode(y="t:Q")
    return (bars + line).properties(height=320)


def chart_why(row):
    pre, clf = lr.named_steps["pre"], lr.named_steps["clf"]
    Xt = pre.transform(row)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    effect = Xt[0] * clf.coef_[0]
    df = pd.DataFrame({"Factor": [clean(n) for n in pre.get_feature_names_out()], "Effect": effect})
    df = df.reindex(df["Effect"].abs().sort_values(ascending=False).index).head(8)
    return alt.Chart(df).mark_bar().encode(
        x=alt.X("Effect:Q", axis=alt.Axis(title="← lowers risk      raises risk →")),
        y=alt.Y("Factor:N", sort=None, axis=alt.Axis(title=None)),
        color=alt.condition(alt.datum.Effect > 0, alt.value(RED), alt.value(GREEN)),
        tooltip=["Factor", alt.Tooltip("Effect:Q", format=".2f")],
    ).properties(height=320)


def chart_overall():
    return alt.Chart(rf_imp).mark_bar(color=GREEN).encode(
        x=alt.X("Importance:Q", axis=alt.Axis(title="Importance")),
        y=alt.Y("Feature:N", sort="-x", axis=alt.Axis(title=None)),
        tooltip=["Feature", alt.Tooltip("Importance:Q", format=".3f")],
    ).properties(height=320)


st.title("👥 Employee Attrition Predictor")
st.caption("Logistic Regression + Random Forest. Enter an employee's key details to estimate the chance they leave.")
st.info(
    "🎓 **Educational project.** This app was built for learning and demonstration. "
    "It is trained on the IBM HR Analytics sample dataset, which is fictional, "
    "so its predictions should not be used for real hiring, firing or HR decisions."
)

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05,
                          help="Lower = flag more employees as at-risk (catches more leavers, more false alarms).")

inputs = {}

st.subheader("Key details")
cols = st.columns(3)
for i, name in enumerate(key_fields):
    inputs[name] = render_field(name, cols[i % 3])

with st.expander("More details (optional, typical values are used if you leave these alone)"):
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

    if p_avg >= threshold:
        st.error(f"⚠️ High attrition risk ({p_avg:.1%} ≥ threshold {threshold:.0%})")
    else:
        st.success(f"✅ Low attrition risk ({p_avg:.1%} < threshold {threshold:.0%})")

    tab1, tab2, tab3 = st.tabs(["📊 Risk by model", "🔍 Why this prediction", "🌲 Overall drivers"])
    with tab1:
        st.altair_chart(chart_models(p_lr, p_rf, p_avg, threshold))
        st.caption("Red bars are at or above your threshold. The dashed line is the threshold.")
    with tab2:
        st.altair_chart(chart_why(row))
        st.caption("Logistic Regression's view: how much each factor moves this employee's risk "
                   "compared with an average employee. Red raises risk, green lowers it.")
    with tab3:
        st.altair_chart(chart_overall())
        st.caption("Top 10 factors the Random Forest relies on across all employees.")

st.divider()
st.caption(
    "Educational project · Built with Python, scikit-learn and Streamlit · "
    "Models: Logistic Regression and Random Forest · "
    "Dataset: IBM HR Analytics Employee Attrition (sample data) · "
    "Predictions are statistical estimates, not facts about any individual."
)
