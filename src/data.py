"""Load and clean the raw shipment extract.

The raw file is a sculpture-shipping ledger: 6,500 rows, 20 columns, with real
defects (negative costs, 21% missing transport mode, extreme weight outliers).
Nothing here silently drops rows - every exclusion is counted and reported by
quality.py so the numbers reconcile.
"""
import pandas as pd
import numpy as np
from .config import RAW

RENAME = {
    "Customer Id": "customer_id", "Artist Name": "artist_name",
    "Artist Reputation": "artist_reputation", "Height": "height", "Width": "width",
    "Weight": "weight", "Material": "material", "Price Of Sculpture": "item_value",
    "Base Shipping Price": "base_price", "International": "international",
    "Express Shipment": "express_shipment", "Installation Included": "installation",
    "Transport": "transport", "Fragile": "fragile",
    "Customer Information": "customer_information", "Remote Location": "remote_location",
    "Scheduled Date": "scheduled_date", "Delivery Date": "delivery_date",
    "Customer Location": "customer_location", "Cost": "cost",
}
YESNO = ["international", "express_shipment", "installation", "fragile", "remote_location"]


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW)
    df = df.rename(columns=RENAME)

    # Dates are US-format two-digit years.
    for c in ("scheduled_date", "delivery_date"):
        df[c] = pd.to_datetime(df[c], format="%m/%d/%y", errors="coerce")

    # Yes/No -> boolean, preserving NaN as NaN rather than coercing to False.
    for c in YESNO:
        df[c] = df[c].map({"Yes": True, "No": False})

    # Split the free-text location into state, which is the only usable part.
    df["state"] = df["customer_location"].str.extract(r",\s*([A-Z]{2})\s")[0]
    return df


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Fields the business actually reasons about, not modelling features."""
    df = df.copy()
    # Positive lead time = delivered early. Negative = late.
    df["lead_days"] = (df["scheduled_date"] - df["delivery_date"]).dt.days
    df["sla_breach"] = df["lead_days"] < 0
    df["markup"] = np.where(df["base_price"] > 0, df["cost"] / df["base_price"], np.nan)
    df["is_billable"] = df["cost"] > 0
    return df


def load() -> pd.DataFrame:
    return add_derived(load_raw())
