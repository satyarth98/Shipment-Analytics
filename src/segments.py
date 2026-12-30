"""Root-cause segment analysis: where is money leaking, and why?

Answers the three questions an analyst actually gets asked:
  1. Which segments are underpriced relative to the book?   -> leakage
  2. What is that worth if we fixed it?                     -> opportunity
  3. Is underpricing explained by service cost, or is it
     genuinely mispriced?                                   -> sla_vs_price
"""
import numpy as np
import pandas as pd
from .config import MIN_SEGMENT_N
from .pricing import leakage_table


def opportunity(df: pd.DataFrame, target_percentile: float = 0.5) -> pd.DataFrame:
    """Revenue upside from repricing underperforming segments to the book median.

    Deliberately conservative: the target is the CURRENT overall median markup,
    not a stretch goal, and only segments already below it are counted. This is
    an upper bound on a no-regret repricing, not a forecast.
    """
    target = df["markup"].quantile(target_percentile)
    rows = []
    for col in ["material", "transport", "customer_information", "express_shipment"]:
        for seg, g in df.groupby(col, dropna=False):
            if len(g) < MIN_SEGMENT_N:
                continue
            cur = g["markup"].median()
            if cur >= target:
                continue
            uplift_x = target / cur
            cur_rev = float(g["cost"].sum())
            rows.append({
                "dimension": col, "segment": str(seg), "shipments": len(g),
                "current_markup": round(float(cur), 2),
                "target_markup": round(float(target), 2),
                "uplift_pct": round(100 * (uplift_x - 1), 1),
                "current_revenue": round(cur_rev, 0),
                "revenue_opportunity": round(cur_rev * (uplift_x - 1), 0),
            })
    out = pd.DataFrame(rows)
    # NOTE: dimensions overlap - a Working Class shipment sent by Waterways is
    # counted under both. The column is a per-segment size, NOT an additive
    # total. Read the largest single row as the headline, never the sum.
    return out.sort_values("revenue_opportunity", ascending=False) if len(out) else out


def sla_vs_price(df: pd.DataFrame, col: str = "material") -> pd.DataFrame:
    """Is a low-markup segment also a badly-served one?

    If a segment is underpriced AND breaches SLA more often, the problem is
    operational, not commercial - repricing it would be treating the symptom.
    """
    g = df.groupby(col, dropna=False).agg(
        shipments=("cost", "size"),
        median_markup=("markup", "median"),
        sla_breach_pct=("sla_breach", "mean"),
        median_lead_days=("lead_days", "median"),
    ).reset_index()
    g = g[g["shipments"] >= MIN_SEGMENT_N].copy()
    g["median_markup"] = g["median_markup"].round(2)
    g["sla_breach_pct"] = (100 * g["sla_breach_pct"]).round(1)
    med_m, med_s = g["median_markup"].median(), g["sla_breach_pct"].median()
    g["diagnosis"] = np.select(
        [(g["median_markup"] < med_m) & (g["sla_breach_pct"] > med_s),
         (g["median_markup"] < med_m) & (g["sla_breach_pct"] <= med_s),
         (g["median_markup"] >= med_m) & (g["sla_breach_pct"] > med_s)],
        ["operational - underpriced AND late",
         "commercial - underpriced, service is fine",
         "at risk - priced well but late"],
        default="healthy")
    return g.sort_values("median_markup")


def summary(df: pd.DataFrame) -> dict:
    opp = opportunity(df)
    top = opp.iloc[0] if len(opp) else None
    return {
        "shipments": len(df),
        "total_revenue": round(float(df["cost"].sum()), 0),
        "median_markup": round(float(df["markup"].median()), 2),
        "sla_breach_pct": round(100 * float(df["sla_breach"].mean()), 1),
        "segments_underpriced": int(len(opp)),
        # not additive across overlapping dimensions - see opportunity()
        "largest_dimension_opportunity": round(float(
            opp.groupby("dimension")["revenue_opportunity"].sum().max()), 0) if len(opp) else 0.0,
        "largest_single_opportunity": (f"{top['dimension']}={top['segment']} "
                                       f"({top['revenue_opportunity']:,.0f})") if top is not None else "none",
    }
