"""
Feature Engineering for EC Price Prediction.

This module takes raw transaction data from Postgres
and creates features for the ML model.

Features created:
- price_per_sqm: price divided by area
- property_age: years since lease commencement
- floor_mid: midpoint of floor range
- district (numeric)
- market_segment encoded (CCR=1, RCR=2, OCR=3)
- tenure_years: lease duration
- type_of_sale encoded (1=New, 2=Sub, 3=Resale)
- contract_year, contract_month
"""
import re
import pandas as pd
import numpy as np
from sqlalchemy import text
from src.data.database import get_engine


def load_ec_data():
    """Load EC transaction data from Postgres into a DataFrame."""
    engine = get_engine()
    query = """
        SELECT
            t.id,
            p.project_name,
            p.street,
            p.market_segment,
            p.x_coord,
            p.y_coord,
            t.property_type,
            t.district,
            t.tenure,
            t.type_of_sale,
            t.no_of_units,
            t.price,
            t.nett_price,
            t.area,
            t.type_of_area,
            t.floor_range,
            t.contract_date,
            t.contract_date_parsed
        FROM transactions t
        JOIN projects p ON t.project_id = p.id
        WHERE t.property_type = 'Executive Condominium'
    """
    df = pd.read_sql(query, engine)
    return df


def parse_tenure_years(tenure_str):
    """
    Extract lease duration from tenure string.
    Examples:
        '99 yrs lease commencing from 2015' -> 99
        'Freehold' -> 999
    """
    if not tenure_str:
        return None
    if "freehold" in str(tenure_str).lower():
        return 999
    match = re.search(r"(\d+)\s*yrs", str(tenure_str))
    if match:
        return int(match.group(1))
    return None


def parse_lease_start_year(tenure_str):

    if not tenure_str:
        return None
    match = re.search(r"commencing from\s*(\d{4})", str(tenure_str))
    if match:
        return int(match.group(1))
    return None


def parse_floor_midpoint(floor_range_str):
    if not floor_range_str or floor_range_str == "-":
        return None

    # Handle basement floors
    if floor_range_str.startswith("B"):
        return -3

    match = re.search(r"(\d+)-(\d+)", str(floor_range_str))
    if match:
        low = int(match.group(1))
        high = int(match.group(2))
        return (low + high) / 2
    return None


def encode_market_segment(segment):
    mapping = {"CCR": 1, "RCR": 2, "OCR": 3}
    return mapping.get(segment, 0)


def create_features(df):
    df = df.copy()

    # Price per sqm
    df["price_per_sqm"] = df["price"].astype(float) / df["area"].astype(float)

    # Tenure features
    df["tenure_years"] = df["tenure"].apply(parse_tenure_years)
    df["lease_start_year"] = df["tenure"].apply(parse_lease_start_year)

    # Contract date features
    df["contract_date_parsed"] = pd.to_datetime(df["contract_date_parsed"])
    df["contract_year"] = df["contract_date_parsed"].dt.year
    df["contract_month"] = df["contract_date_parsed"].dt.month

    # Property age at time of transaction
    df["property_age"] = df["contract_year"] - df["lease_start_year"]
    # Some ages might be negative if sold before completion; set to 0
    df["property_age"] = df["property_age"].clip(lower=0)

    # Floor midpoint
    df["floor_mid"] = df["floor_range"].apply(parse_floor_midpoint)

    # Market segment encoding
    df["market_segment_code"] = df["market_segment"].apply(encode_market_segment)

    # District as numeric
    df["district_num"] = pd.to_numeric(df["district"], errors="coerce")

    # Type of sale as numeric
    df["type_of_sale_num"] = pd.to_numeric(df["type_of_sale"], errors="coerce")

    # Area as float
    df["area"] = df["area"].astype(float)
    df["price"] = df["price"].astype(float)

    feature_cols = [
        "price", "area", "price_per_sqm", "property_age",
        "floor_mid", "market_segment_code", "district_num",
        "type_of_sale_num", "tenure_years", "contract_year"
    ]
    df = df.dropna(subset=feature_cols)

    return df


def get_ml_features():
    df = load_ec_data()
    df = create_features(df)
    return df


# Feature columns for the ML model
FEATURE_COLUMNS = [
    "area",
    "floor_mid",
    "district_num",
    "market_segment_code",
    "type_of_sale_num",
    "tenure_years",
    "property_age",
    "contract_year",
]

TARGET_COLUMN = "price"


if __name__ == "__main__":
    df = get_ml_features()
    print(f"Total EC records: {len(df)}")
    print(f"\nFeature columns: {FEATURE_COLUMNS}")
    print(f"\nSample data:")
    print(df[FEATURE_COLUMNS + [TARGET_COLUMN]].head(10))
    print(f"\nBasic stats:")
    print(df[FEATURE_COLUMNS + [TARGET_COLUMN]].describe())
