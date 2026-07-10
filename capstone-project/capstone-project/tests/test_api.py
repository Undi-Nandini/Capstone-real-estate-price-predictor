"""
Test suite for the Real Estate Price Predictor API.
Run: pytest tests/ -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)
client.__enter__()  # triggers FastAPI lifespan startup (loads the model)

VALID_PAYLOAD = {
    "area_sqft": 1500, "bedrooms": 3, "bathrooms": 2, "age_years": 5,
    "floor": 3, "location": "Gachibowli", "property_type": "Apartment",
    "facing": "East", "amenities_score": 7,
}


def test_health_check():
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_valid_input():
    resp = client.post("/api/v1/predict", json=VALID_PAYLOAD)
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_price_inr"] > 0
    assert "prediction_id" in body
    assert body["confidence_interval"]["lower_bound"] < body["predicted_price_inr"]
    assert body["confidence_interval"]["upper_bound"] > body["predicted_price_inr"]


def test_predict_negative_area_rejected():
    bad_payload = {**VALID_PAYLOAD, "area_sqft": -100}
    resp = client.post("/api/v1/predict", json=bad_payload)
    assert resp.status_code == 422  # pydantic validation error


def test_predict_missing_field_rejected():
    incomplete = {"area_sqft": 1000}
    resp = client.post("/api/v1/predict", json=incomplete)
    assert resp.status_code == 422


def test_predict_zero_bedrooms_rejected():
    bad_payload = {**VALID_PAYLOAD, "bedrooms": 0}
    resp = client.post("/api/v1/predict", json=bad_payload)
    assert resp.status_code == 422


@pytest.mark.parametrize("location", [
    "Gachibowli", "Kondapur", "Madhapur", "Hitech City",
    "Kukatpally", "Miyapur", "LB Nagar", "Secunderabad",
])
def test_predict_all_known_locations(location):
    payload = {**VALID_PAYLOAD, "location": location}
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200


def test_predict_unknown_location_handled_gracefully():
    # OneHotEncoder(handle_unknown="ignore") should not crash on unseen category
    payload = {**VALID_PAYLOAD, "location": "SomeNewSuburb"}
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200


def test_metrics_endpoint_exposes_prometheus_format():
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert b"predictions_total" in resp.content
