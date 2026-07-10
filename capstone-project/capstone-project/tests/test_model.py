"""
Tests for the trained ML pipeline artifact.
Run: pytest tests/ -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import joblib
import pandas as pd
import pytest

MODEL_PATH = Path(__file__).parent.parent / "backend" / "model.pkl"


@pytest.fixture(scope="module")
def model():
    assert MODEL_PATH.exists(), "model.pkl missing — run ml_pipeline/train.py first"
    return joblib.load(MODEL_PATH)


def test_model_loads(model):
    assert model is not None


def test_model_predicts_positive_price(model):
    sample = pd.DataFrame([{
        "area_sqft": 1200, "bedrooms": 2, "bathrooms": 2, "age_years": 3,
        "floor": 2, "amenities_score": 6, "location": "Kondapur",
        "property_type": "Apartment", "facing": "East",
    }])
    pred = model.predict(sample)[0]
    assert pred > 0


def test_larger_area_generally_predicts_higher_price(model):
    small = pd.DataFrame([{
        "area_sqft": 800, "bedrooms": 2, "bathrooms": 1, "age_years": 5,
        "floor": 1, "amenities_score": 5, "location": "Kukatpally",
        "property_type": "Apartment", "facing": "East",
    }])
    large = pd.DataFrame([{
        "area_sqft": 2400, "bedrooms": 2, "bathrooms": 1, "age_years": 5,
        "floor": 1, "amenities_score": 5, "location": "Kukatpally",
        "property_type": "Apartment", "facing": "East",
    }])
    assert model.predict(large)[0] > model.predict(small)[0]
