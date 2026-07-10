"""
Real Estate Price Predictor — Streamlit Frontend
Calls the FastAPI backend's /api/v1/predict endpoint.
Run: streamlit run frontend/app.py
"""
import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Real Estate Price Predictor", page_icon="🏠", layout="centered")

st.title("🏠 Real Estate Price Predictor")
st.caption("Data-science capstone project — predicts residential property prices "
           "from property features using a trained XGBoost model.")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        area = st.number_input("Area (sq ft)", min_value=200, max_value=10000, value=1200, step=50)
        bedrooms = st.slider("Bedrooms", 1, 6, 3)
        bathrooms = st.slider("Bathrooms", 1, 6, 2)
        age = st.slider("Property age (years)", 0, 50, 5)
    with col2:
        floor = st.slider("Floor", 0, 30, 2)
        location = st.selectbox(
            "Location",
            ["Gachibowli", "Kondapur", "Madhapur", "Hitech City",
             "Kukatpally", "Miyapur", "LB Nagar", "Secunderabad"],
        )
        property_type = st.selectbox("Property type", ["Apartment", "Independent House", "Villa"])
        facing = st.selectbox("Facing", ["East", "West", "North", "South"])
        amenities = st.slider("Amenities score (1-10)", 1, 10, 5)

    submitted = st.form_submit_button("Predict Price")

if submitted:
    payload = {
        "area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
        "age_years": age, "floor": floor, "location": location,
        "property_type": property_type, "facing": facing, "amenities_score": amenities,
    }
    try:
        resp = requests.post(f"{API_URL}/api/v1/predict", json=payload, timeout=10)
        resp.raise_for_status()
        result = resp.json()

        st.success("Prediction complete")
        st.metric("Estimated Price", f"₹{result['predicted_price_inr']:,.0f}")
        ci = result["confidence_interval"]
        st.caption(f"Estimated range: ₹{ci['lower_bound']:,.0f} — ₹{ci['upper_bound']:,.0f}")
        st.json(result)

    except requests.exceptions.ConnectionError:
        st.error(f"Could not reach the API at {API_URL}. Is the backend running? "
                  f"(uvicorn backend.main:app --port 8000)")
    except Exception as e:
        st.error(f"Request failed: {e}")

st.divider()
st.caption("Model: XGBoost Regressor · Trained on a synthetic Hyderabad-area housing dataset "
           "(3,000 records) · See docs/model_metrics.json for evaluation metrics.")
