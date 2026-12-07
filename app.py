import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# AI disclosure: ChatGPT assisted with application
# boilerplate, interface design, and deployment guidance.

st.set_page_config(
    page_title="FDA Cosmetic Safety Analytics",
    page_icon="📊",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load(
        Path(__file__).parent / "rash_model.joblib"
    )

@st.cache_data
def load_data():
    return pd.read_csv(
        Path(__file__).parent / "stakeholder_data.csv"
    )

model = load_model()
df = load_data()

st.title("FDA Cosmetic Safety Analytics")
st.subheader("Product Categories & Rash Reporting Patterns")
st.caption("Kennedy Wrice | DATA 500 | December 2026")

st.markdown(
    "An interactive decision-support tool for cosmetic "
    "product safety and consumer-insights teams."
)

st.divider()

category = st.selectbox(
    "Select a cosmetic product category",
    sorted(df["product_category"].unique())
)

# Prepare the selected category for the trained model
features = pd.DataFrame(
    0, index=[0], columns=model.feature_names_in_
)
features.loc[0, f"product_category_{category}"] = 1

prediction = model.predict(features)[0]
score = model.predict_proba(features)[0, 1]

selected = df[df["product_category"] == category]
total = len(selected)
rash_count = int(selected["rash_exact"].sum())
rash_rate = rash_count / total * 100

st.header("Category Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Reports", f"{total:,}")
col2.metric("Rash Reports", f"{rash_count:,}")
col3.metric("Historical Rash Share", f"{rash_rate:.2f}%")

st.divider()
st.header("Interactive Model Prediction")

if prediction == 1:
    st.warning("Model classification: Prioritize for review")
else:
    st.info("Model classification: Not flagged for review")

st.metric("Balanced Model Score", f"{score:.2%}")

st.write(
    f"The model uses the selected category, {category}, "
    "to classify whether a report is likely to mention rash."
)

st.progress(float(score))

st.header("Historical Category Comparison")

summary = (
    df.groupby("product_category")["rash_exact"]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
)

st.bar_chart(summary)

st.caption(
    "Chart: Percentage of adverse-event reports mentioning "
    "rash within each product category."
)

st.divider()

st.header("Model Performance")

a, b, c = st.columns(3)
a.metric("ROC-AUC", "0.9353")
b.metric("Recall", "98.19%")
c.metric("Precision", "13.59%")

st.info(
    "This application supports report prioritization, "
    "not diagnosis or consumer risk prediction. "
    "Model scores are not calibrated consumer risk "
    "probabilities. Human review remains necessary."
)

st.caption(
    "Source: FDA cosmetic adverse-event reporting data, "
    "October 5, 2026 snapshot."
)

st.caption(
    "AI disclosure: ChatGPT assisted with application "
    "boilerplate, interface design, and deployment guidance."
)
