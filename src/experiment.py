"""A/B pricing experiment: does a +5% express premium raise revenue per shipment?

Why a simulated experiment
--------------------------
This is a historical ledger, so we cannot actually charge a different price.
What we CAN do - and what matters for the skill - is run the full experimental
machinery honestly:

  power analysis  -> randomised assignment -> A/A validity check
  -> two-sided tests on a primary and a guardrail metric -> a ship decision rule

The response model is an explicit, stated assumption (see simulate_outcomes).
Everything downstream of it is the same code you would run on live data. The
point of elasticity.py finding no price suppression is that it gives us a prior
worth testing, not a conclusion worth shipping.
"""
import numpy as np
import pandas as pd
from scipy import stats
from .config import ALPHA, POWER, MDE_RELATIVE, RANDOM_SEED, TARGET_MARGIN_UPLIFT


METRIC_CAP_Q = 0.95


def prepare_metric(df, col="revenue", q=METRIC_CAP_Q):
    """Winsorise the outcome metric before testing.

    Raw revenue here has mean 24,466 against a median of 382 - a handful of
    shipments dominate the sample mean, which inflates variance so badly that
    an A/A split of the SAME population reads as a 66% "effect". Capping the
    tail is standard practice on revenue metrics for exactly this reason: it
    trades a little bias for a large variance reduction, and it is what makes
    a mean-based test valid at all.

    The cap is computed once on the pooled data so it cannot differ by arm.
    """
    out = df.copy()
    cap = out[col].quantile(q)
    out[col + "_raw"] = out[col]
    out[col] = out[col].clip(upper=cap)
    return out, float(cap)


def required_sample_size(baseline_std: float, baseline_mean: float,
                         mde_rel: float = MDE_RELATIVE,
                         alpha: float = ALPHA, power: float = POWER) -> int:
    """Per-arm n for a two-sided two-sample test of means."""
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    delta = mde_rel * baseline_mean
    if delta <= 0:
        return -1
    return int(np.ceil(2 * ((z_a + z_b) ** 2) * (baseline_std ** 2) / (delta ** 2)))


def required_sample_size_proportion(p: float, mde_abs: float,
                                    alpha: float = ALPHA, power: float = POWER) -> int:
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    return int(np.ceil(2 * ((z_a + z_b) ** 2) * p * (1 - p) / (mde_abs ** 2)))


STRATA = ["express_shipment", "customer_information"]


def assign_arms(df: pd.DataFrame, seed: int = RANDOM_SEED,
                stratify: bool = True) -> pd.DataFrame:
    """50/50 split, stratified on the covariates that drive the outcome.

    Simple randomisation on 5,841 rows left a 3.2pp imbalance in express
    take-rate between arms (p=0.009) - large enough to be mistaken for a
    treatment effect on the guardrail metric. Stratifying on express_shipment
    and customer type forces balance within each block, which is standard
    practice whenever a known covariate dominates the outcome.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    if not stratify:
        out["arm"] = np.where(rng.random(len(out)) < 0.5, "control", "treatment")
        return out

    out["arm"] = "control"
    for _, idx in out.groupby(STRATA, dropna=False).groups.items():
        idx = np.array(list(idx))
        rng.shuffle(idx)
        half = len(idx) // 2
        out.loc[idx[:half], "arm"] = "treatment"
        # odd row in a block goes to a random arm so blocks stay unbiased
        if len(idx) % 2:
            out.loc[idx[-1], "arm"] = "treatment" if rng.random() < 0.5 else "control"
    return out


def balance_check(df: pd.DataFrame) -> pd.DataFrame:
    """Pre-treatment covariate balance. Any p < 0.05 means the split is suspect."""
    rows = []
    c, t = df[df["arm"] == "control"], df[df["arm"] == "treatment"]
    for col in ["cost", "base_price", "item_value", "weight"]:
        cv, tv = c[col].dropna(), t[col].dropna()
        _, pv = stats.ttest_ind(tv, cv, equal_var=False)
        rows.append({"covariate": col, "control": round(float(cv.mean()), 2),
                     "treatment": round(float(tv.mean()), 2), "p_value": round(float(pv), 4)})
    for col in ["express_shipment", "international", "fragile"]:
        pc, pt = float(c[col].mean()), float(t[col].mean())
        pool = float(df[col].mean()); n_c, n_t = len(c), len(t)
        se = np.sqrt(pool * (1 - pool) * (1 / n_c + 1 / n_t))
        z = (pt - pc) / se if se > 0 else 0.0
        rows.append({"covariate": col, "control": round(100 * pc, 2),
                     "treatment": round(100 * pt, 2),
                     "p_value": round(float(2 * (1 - stats.norm.cdf(abs(z)))), 4)})
    out = pd.DataFrame(rows)
    out["balanced"] = out["p_value"] >= 0.05
    return out


def mde_given_n(std: float, mean: float, n_per_arm: int,
                alpha: float = ALPHA, power: float = POWER) -> float:
    """The honest question: what is the smallest effect this sample CAN detect?"""
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    delta = (z_a + z_b) * std * np.sqrt(2.0 / n_per_arm)
    return float(100 * delta / mean)


def simulate_outcomes(df: pd.DataFrame, uplift: float = TARGET_MARGIN_UPLIFT,
                      true_take_rate_drop: float = 0.0,
                      seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Apply the intervention under a stated response assumption.

    ASSUMPTION (the one number a reviewer should challenge):
      treatment raises the express price by `uplift`, and suppresses express
      take-rate by `true_take_rate_drop` in absolute percentage points.
      Default 0.0 encodes the observational finding from elasticity.py -
      that demand does not respond to price. Vary it to stress-test.
    """
    rng = np.random.default_rng(seed + 1)
    out = df.copy()
    is_t = out["arm"] == "treatment"
    was_express = out["express_shipment"] == True

    # Some express customers defect to standard under the higher price.
    defect = is_t & was_express & (rng.random(len(out)) < true_take_rate_drop)
    out["chose_express"] = was_express & ~defect

    # Revenue rules:
    #   still express + treatment -> pays the uplifted price
    #   still express + control   -> pays the current price
    #   defected to standard      -> pays cost / 1.17, the observed express
    #                                premium being given up (the cost of pushing
    #                                the customer down-tier)
    #   never express             -> unchanged
    OBSERVED_EXPRESS_PREMIUM = 1.17
    out["revenue"] = np.where(
        out["chose_express"],
        out["cost"] * np.where(is_t, 1 + uplift, 1.0),
        np.where(defect, out["cost"] / OBSERVED_EXPRESS_PREMIUM, out["cost"]),
    )
    return out


def analyse(df: pd.DataFrame, alpha: float = ALPHA) -> dict:
    """Primary metric: revenue per shipment. Guardrail: express take-rate."""
    c = df[df["arm"] == "control"]
    t = df[df["arm"] == "treatment"]

    # Primary - Welch t-test (does not assume equal variance)
    tstat, pval = stats.ttest_ind(t["revenue"], c["revenue"], equal_var=False)
    lift = float(t["revenue"].mean() / c["revenue"].mean() - 1)
    se = np.sqrt(t["revenue"].var(ddof=1) / len(t) + c["revenue"].var(ddof=1) / len(c))
    diff = float(t["revenue"].mean() - c["revenue"].mean())
    z = stats.norm.ppf(1 - alpha / 2)

    # Guardrail - two-proportion z-test on express take-rate
    xc, xt = int(c["chose_express"].sum()), int(t["chose_express"].sum())
    nc, nt = len(c), len(t)
    pc, pt = xc / nc, xt / nt
    pooled = (xc + xt) / (nc + nt)
    se_p = np.sqrt(pooled * (1 - pooled) * (1 / nc + 1 / nt))
    z_p = (pt - pc) / se_p if se_p > 0 else 0.0
    p_guard = 2 * (1 - stats.norm.cdf(abs(z_p)))

    return {
        "n_control": nc, "n_treatment": nt,
        "control_revenue_mean": round(float(c["revenue"].mean()), 2),
        "treatment_revenue_mean": round(float(t["revenue"].mean()), 2),
        "relative_lift_pct": round(100 * lift, 2),
        "abs_diff": round(diff, 2),
        "ci95_low": round(diff - z * se, 2), "ci95_high": round(diff + z * se, 2),
        "t_stat": round(float(tstat), 3), "p_value": round(float(pval), 5),
        "significant": bool(pval < alpha),
        "guardrail_take_rate_control_pct": round(100 * pc, 2),
        "guardrail_take_rate_treatment_pct": round(100 * pt, 2),
        "guardrail_p_value": round(float(p_guard), 5),
        "guardrail_breached": bool(p_guard < alpha and pt < pc),
    }


def aa_test(df: pd.DataFrame, seed: int = 999, alpha: float = ALPHA) -> dict:
    """Validity check: split control against itself. A significant result here
    means the pipeline is broken, not that the price change worked."""
    rng = np.random.default_rng(seed)
    c = df[df["arm"] == "control"].copy()
    c["arm"] = np.where(rng.random(len(c)) < 0.5, "control", "treatment")
    res = analyse(c, alpha)
    return {"aa_p_value": res["p_value"], "aa_significant": res["significant"],
            "aa_lift_pct": res["relative_lift_pct"],
            "verdict": "FAIL - pipeline bias detected" if res["significant"] else "PASS - no bias"}


def decide(result: dict, aa: dict) -> str:
    if aa["aa_significant"]:
        return "DO NOT SHIP - A/A test failed, results are not trustworthy"
    if not result["significant"]:
        return "DO NOT SHIP - no significant revenue difference detected"
    if result["guardrail_breached"]:
        return "DO NOT SHIP - guardrail breached, express take-rate fell significantly"
    if result["relative_lift_pct"] <= 0:
        return "DO NOT SHIP - significant, but the effect is negative"
    return f"SHIP - +{result['relative_lift_pct']}% revenue per shipment, guardrail intact"
