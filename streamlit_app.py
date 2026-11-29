"""Streamlit interface for the Wine Classification API."""

import os

import requests
import streamlit as st
from sklearn.datasets import load_wine


API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
wine = load_wine()

st.set_page_config(page_title="Wine Classifier", page_icon="🍷")
st.title("Wine Classifier")
st.write("Enter the 13 measurements, then ask the deployed model to predict the wine class.")

with st.form("wine_features"):
    values = []
    columns = st.columns(2)
    for index, name in enumerate(wine.feature_names):
        default = float(wine.data[0, index])
        with columns[index % 2]:
            values.append(st.number_input(name.replace("_", " ").title(), value=default, format="%.4f"))
    submitted = st.form_submit_button("Predict")

if submitted:
    try:
        response = requests.post(f"{API_URL}/predict", json={"features": values}, timeout=10)
        response.raise_for_status()
        result = response.json()
        st.success(f"Predicted class: {result['class_name']} (class {result['predicted_class']})")
        if "input_data_id" in result:
            st.info(
                f"Saved input row #{result['input_data_id']}. "
                "The batch pipeline will add its database prediction on the next run."
            )
        else:
            st.warning(
                "This API version did not confirm saving the input. Restart or rebuild the API, "
                "then try again."
            )
    except requests.RequestException as exc:
        st.error(f"Could not reach the prediction API at {API_URL}: {exc}")
