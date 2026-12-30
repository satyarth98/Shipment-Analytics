"""What drives realised shipping price, and where is margin leaking?

Two questions, deliberately separated:
  1. drivers()  - which attributes move price, and by how much (a model)
  2. markup_by_segment() - what we actually realise per segment (a fact)

The model explains; the segment table decides. Analysts get asked for both.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from .config import SEGMENT_COLS, MIN_SEGMENT_N, RANDOM_SEED

NUMERIC = ["artist_reputation", "height", "width", "weight", "item_value", "base_price"]
CATEGORICAL = ["material", "transport", "customer_information"]
BOOLEAN = ["international", "express_shipment", "installation", "fragile"]


def build_matrix(df: pd.DataFrame):
    X = pd.get_dummies(
        df[NUMERIC + CATEGORICAL + BOOLEAN].copy(),
        columns=CATEGORICAL, dummy_na=False, drop_first=True,
    )
    for c in BOOLEAN:
        X[c] = X[c].astype(float)
    X = X.fillna(X.median(numeric_only=True))
    y = np.log1p(df["cost"])            # cost spans 4 orders of magnitude
    return X, y


def drivers(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fit a price model and rank what actually moves the price."""
    X, y = build_matrix(df)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=RANDOM_SEED)
    m = GradientBoostingRegressor(random_state=RANDOM_SEED, n_estimators=300, max_depth=3)
    m.fit(Xtr, ytr)
    pred = m.predict(Xte)
    metrics = {
        "r2": round(float(r2_score(yte, pred)), 3),
        "mae_log": round(float(mean_absolute_error(yte, pred)), 3),
        "n_train": len(Xtr), "n_test": len(Xte),
    }
    imp = (pd.DataFrame({"driver": X.columns, "importance": m.feature_importances_})
             .sort_values("importance", ascending=False)
             .assign(importance=lambda d: d["importance"].round(4))
             .reset_index(drop=True))
    return imp, metrics


def markup_by_segment(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Realised markup per segment. Small segments are suppressed, not reported."""
    g = df.groupby(col, dropna=False).agg(
        shipments=("markup", "size"),
        median_markup=("markup", "median"),
        median_cost=("cost", "median"),
        median_base=("base_price", "median"),
        sla_breach_rate=("sla_breach", "mean"),
    ).reset_index()
    g = g[g["shipments"] >= MIN_SEGMENT_N].copy()
    g["median_markup"] = g["median_markup"].round(2)
    g["sla_breach_rate"] = (100 * g["sla_breach_rate"]).round(1)
    g["vs_overall_pct"] = (100 * (g["median_markup"] / df["markup"].median() - 1)).round(1)
    return g.sort_values("median_markup")


def leakage_table(df: pd.DataFrame) -> pd.DataFrame:
    """Every segment across every dimension, ranked by underpricing."""
    frames = []
    for col in SEGMENT_COLS:
        if col not in df.columns:
            continue
        t = markup_by_segment(df, col)
        t.insert(0, "dimension", col)
        t = t.rename(columns={col: "segment"})
        t["segment"] = t["segment"].astype(str)
        frames.append(t)
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values("vs_overall_pct")
