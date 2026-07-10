"""
Generates a synthetic but realistic Indian real-estate dataset for the
capstone project. A synthetic dataset is used (clearly documented as such)
because no proprietary/scraped dataset was available. Prices are built from
a real underlying formula plus noise, so the ML models learn genuine,
explainable relationships (not random numbers).
"""
import numpy as np
import pandas as pd

np.random.seed(42)

N = 3000

locations = ["Gachibowli", "Kondapur", "Madhapur", "Hitech City",
             "Kukatpally", "Miyapur", "LB Nagar", "Secunderabad"]
location_premium = {  # relative desirability multiplier
    "Gachibowli": 1.35, "Hitech City": 1.30, "Madhapur": 1.25,
    "Kondapur": 1.15, "Kukatpally": 1.00, "Miyapur": 0.95,
    "Secunderabad": 0.90, "LB Nagar": 0.85,
}
property_types = ["Apartment", "Independent House", "Villa"]
type_premium = {"Apartment": 1.0, "Independent House": 1.1, "Villa": 1.4}
facings = ["East", "West", "North", "South"]

area = np.random.normal(1400, 500, N).clip(400, 4500)
bedrooms = np.random.choice([1, 2, 3, 4, 5], N, p=[0.1, 0.35, 0.35, 0.15, 0.05])
bathrooms = np.clip(bedrooms - np.random.choice([0, 1], N, p=[0.6, 0.4]), 1, None)
age = np.random.randint(0, 30, N)
floor = np.random.randint(0, 20, N)
location = np.random.choice(locations, N)
property_type = np.random.choice(property_types, N, p=[0.6, 0.25, 0.15])
facing = np.random.choice(facings, N)
amenities_score = np.random.randint(1, 11, N)  # 1-10 scale

base_price_per_sqft = 4500  # INR

price = (
    area * base_price_per_sqft
    * np.array([location_premium[l] for l in location])
    * np.array([type_premium[t] for t in property_type])
    * (1 - age * 0.006)                # depreciation with age
    * (1 + amenities_score * 0.015)    # amenities add value
    * (1 + (bedrooms >= 3) * 0.05)     # bedroom premium
)
price = price * np.random.normal(1.0, 0.08, N)  # market noise
price = price.clip(500000, None).round(-3)

df = pd.DataFrame({
    "area_sqft": area.round(0),
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "age_years": age,
    "floor": floor,
    "location": location,
    "property_type": property_type,
    "facing": facing,
    "amenities_score": amenities_score,
    "price_inr": price,
})

df.to_csv("/home/claude/capstone-project/data/house_prices.csv", index=False)
print(f"Generated {len(df)} rows -> data/house_prices.csv")
print(df.head())
print(df.describe())
