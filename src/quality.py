"""Data quality profiling, validation and reconciliation.

Analyst JDs ask for "profiling, sampling, reconciliation" (Amex Credit Risk
Analyst) and "ensure data integrity by validating sources, cleaning datasets"
(Slikk). This module is that step, made explicit and auditable rather than
buried in a notebook cell.

Design rule: nothing is dropped silently. Every exclusion is a named rule with
a row count, and the counts must reconcile back to the raw total.
"""
import pandas as pd
import numpy as np
from .config import MAX_NULL_RATE, OUTLIER_QUANTILE, MIN_VALID_COST


def profile(df: pd.DataFrame) -> pd.DataFrame:
    """Column-level profile: type, completeness, cardinality, range."""
    rows = []
    for c in df.columns:
        s = df[c]
        r = {"column": c, "dtype": str(s.dtype), "nulls": int(s.isna().sum()),
             "null_pct": round(100 * s.isna().mean(), 1), "distinct": int(s.nunique())}
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            r["min"], r["median"], r["max"] = (
                round(float(s.min()), 2) if s.notna().any() else None,
                round(float(s.median()), 2) if s.notna().any() else None,
                round(float(s.max()), 2) if s.notna().any() else None,
            )
        rows.append(r)
    out = pd.DataFrame(rows)
    out["flag"] = np.where(out["null_pct"] / 100 > MAX_NULL_RATE, "HIGH_NULLS", "")
    return out


# --- validation rules: each returns a boolean mask of FAILING rows ---
RULES = {
    "negative_cost":       lambda d: d["cost"] <= MIN_VALID_COST,
    "nonpositive_base":    lambda d: d["base_price"] <= 0,
    "missing_transport":   lambda d: d["transport"].isna(),
    "missing_material":    lambda d: d["material"].isna(),
    "missing_dimensions":  lambda d: d[["height", "width", "weight"]].isna().any(axis=1),
    "impossible_markup":   lambda d: d["markup"] > d["markup"].quantile(OUTLIER_QUANTILE),
    "extreme_weight":      lambda d: d["weight"] > d["weight"].quantile(OUTLIER_QUANTILE),
    "unparsed_dates":      lambda d: d[["scheduled_date", "delivery_date"]].isna().any(axis=1),
}


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Run every rule and report how many rows each one catches."""
    rows = []
    for name, fn in RULES.items():
        mask = fn(df).fillna(False)
        rows.append({"rule": name, "failing_rows": int(mask.sum()),
                     "pct_of_total": round(100 * mask.mean(), 1)})
    return pd.DataFrame(rows).sort_values("failing_rows", ascending=False)


def build_analysis_set(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the exclusions needed for pricing analysis, with a reconciliation trail.

    Only two rules are hard exclusions: a shipment must be billable (positive
    cost) and must have a positive base price, because markup is undefined
    otherwise. Missing categoricals are kept and bucketed as "Unknown" - a 21%
    missing rate on transport is a fact about the business, not rows to delete.
    """
    recon = [{"step": "raw_rows", "rows": len(df), "removed": 0}]
    work = df.copy()

    for rule in ("negative_cost", "nonpositive_base"):
        before = len(work)
        work = work[~RULES[rule](work).fillna(False)]
        recon.append({"step": f"drop_{rule}", "rows": len(work), "removed": before - len(work)})

    # Winsorise the markup tail rather than dropping it - those are real
    # shipments, just extreme. Capping keeps the row and protects the medians.
    cap = work["markup"].quantile(OUTLIER_QUANTILE)
    n_capped = int((work["markup"] > cap).sum())
    work["markup_raw"] = work["markup"]
    work["markup"] = work["markup"].clip(upper=cap)
    recon.append({"step": f"winsorise_markup_at_p{int(OUTLIER_QUANTILE*100)}",
                  "rows": len(work), "removed": 0, "note": f"{n_capped} values capped at {cap:.1f}x"})

    # Explicit Unknown bucket so segment analysis can report on missingness.
    for c in ("transport", "material"):
        work[c] = work[c].fillna("Unknown")
    work["remote_location"] = work["remote_location"].astype("object").where(
        work["remote_location"].notna(), "Unknown")

    recon.append({"step": "analysis_set", "rows": len(work), "removed": 0})
    return work, pd.DataFrame(recon)


def reconciles(recon: pd.DataFrame) -> bool:
    """Raw rows minus everything removed must equal the final row count."""
    raw = int(recon.iloc[0]["rows"])
    removed = int(recon["removed"].sum())
    final = int(recon.iloc[-1]["rows"])
    return raw - removed == final
