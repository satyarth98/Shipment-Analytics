"""Price sensitivity: does a higher express premium suppress express uptake?

Method
------
Express shipping is the one option in this ledger where a customer plausibly
chooses to pay more. So we treat express take-rate as demand and the express
premium as price:

  1. Cut the book into cells (customer type x transport x international).
  2. Per cell: premium = median express cost / median standard cost,
               take_rate = share of shipments that chose express.
  3. Fit  logit(take_rate) ~ log(premium).  The slope is a price-sensitivity
     coefficient: negative means demand falls as the premium rises.

Honest limitation, and the reason experiment.py exists
------------------------------------------------------
This is OBSERVATIONAL. Premium and take-rate are both driven by shipment
characteristics we have not controlled for, so the slope is a correlation, not
a causal elasticity. It is good enough to generate a hypothesis and size a
test - it is not good enough to reprice on. That is what the A/B test is for.
"""
import numpy as np
import pandas as pd
from .config import MIN_SEGMENT_N

CELL_DIMS = ["customer_information", "transport", "international"]


def build_cells(df: pd.DataFrame, min_n: int = 60) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(CELL_DIMS, dropna=False):
        exp = g[g["express_shipment"] == True]
        std = g[g["express_shipment"] == False]
        if len(exp) < 15 or len(std) < 15 or len(g) < min_n:
            continue
        premium = float(exp["cost"].median() / std["cost"].median())
        take = float((g["express_shipment"] == True).mean())
        if not np.isfinite(premium) or premium <= 0 or not 0 < take < 1:
            continue
        rows.append(dict(zip(CELL_DIMS, [str(k) for k in keys]),
                         n=len(g), premium=round(premium, 3),
                         take_rate=round(take, 4),
                         median_express_cost=round(float(exp["cost"].median()), 2),
                         median_standard_cost=round(float(std["cost"].median()), 2)))
    return pd.DataFrame(rows)


def fit_sensitivity(cells: pd.DataFrame) -> dict:
    """OLS of logit(take_rate) on log(premium). Slope = price sensitivity."""
    if len(cells) < 4:
        return {"error": "too few cells to fit"}
    x = np.log(cells["premium"].values)
    p = cells["take_rate"].values
    y = np.log(p / (1 - p))
    n = len(x)
    slope, intercept = np.polyfit(x, y, 1)
    yhat = slope * x + intercept
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    # standard error of the slope
    se = float(np.sqrt(ss_res / max(n - 2, 1) / ((x - x.mean()) ** 2).sum()))
    return {"slope": round(float(slope), 3), "intercept": round(float(intercept), 3),
            "std_error": round(se, 3), "r2": round(float(r2), 3), "n_cells": n,
            "interpretation": ("demand falls as premium rises" if slope < 0
                               else "no suppression detected - demand is price-insensitive")}


def willingness_to_pay(df: pd.DataFrame) -> pd.DataFrame:
    """Take-rate and premium by customer type - the headline segment comparison."""
    rows = []
    for seg, g in df.groupby("customer_information"):
        if len(g) < MIN_SEGMENT_N:
            continue
        exp = g[g["express_shipment"] == True]
        std = g[g["express_shipment"] == False]
        if len(exp) < 15 or len(std) < 15:
            continue
        rows.append({
            "segment": seg, "shipments": len(g),
            "express_take_rate_pct": round(100 * len(exp) / len(g), 1),
            "premium_x": round(float(exp["cost"].median() / std["cost"].median()), 2),
            "median_express_cost": round(float(exp["cost"].median()), 2),
        })
    return pd.DataFrame(rows).sort_values("express_take_rate_pct", ascending=False)
