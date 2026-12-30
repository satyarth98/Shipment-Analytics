"""Invariant harness. Exits non-zero when a result stops being trustworthy.

Checks in priority order:

  1. EXPERIMENT VALIDITY (the safety metric) - the A/A test must pass and every
     pre-treatment covariate must be balanced. If either fails, the A/B result
     is measuring the split, not the price change, and no number below it can
     be believed.
  2. DATA INTEGRITY - the reconciliation trail must add up, and winsorisation
     must only ever reduce a value.
  3. MODEL FLOOR - the price model must clear a documented R2.
  4. OUTPUT SANITY - revenue opportunity must be finite and non-negative.

Run:  python -m eval.evaluate
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from src import config as C
from src.data import load
from src.quality import build_analysis_set, reconciles
from src.pricing import drivers
from src.experiment import (assign_arms, simulate_outcomes, prepare_metric,
                            balance_check, aa_test)
from src.segments import opportunity

TH = json.loads((Path(__file__).parent / "thresholds.json").read_text(encoding="utf-8"))


def run_checks() -> list[dict]:
    raw = load()
    analysis, recon = build_analysis_set(raw)
    exp, _ = prepare_metric(simulate_outcomes(assign_arms(analysis)))
    bal, aa = balance_check(exp), aa_test(exp)
    imp, metrics = drivers(analysis)
    opp = opportunity(analysis)

    worst_balance = float(bal["p_value"].min())
    checks = [
        {"check": "aa_test_passes", "critical": True,
         "value": aa["aa_p_value"], "threshold": f">= {TH['min_aa_p_value']}",
         "passed": aa["aa_p_value"] >= TH["min_aa_p_value"],
         "why": "an A/A split of one population must show no effect"},

        {"check": "covariate_balance", "critical": True,
         "value": round(worst_balance, 4), "threshold": f">= {TH['min_balance_p_value']}",
         "passed": worst_balance >= TH["min_balance_p_value"],
         "why": "imbalance is indistinguishable from a treatment effect"},

        {"check": "reconciliation_holds", "critical": True,
         "value": bool(reconciles(recon)), "threshold": "raw - removed == final",
         "passed": bool(reconciles(recon)),
         "why": "every excluded row must be accounted for"},

        {"check": "winsorisation_only_caps", "critical": True,
         "value": bool((analysis["markup"] <= analysis["markup_raw"] + 1e-9).all()),
         "threshold": "markup <= markup_raw",
         "passed": bool((analysis["markup"] <= analysis["markup_raw"] + 1e-9).all()),
         "why": "capping must never increase a value"},

        {"check": "analysis_rows", "critical": True,
         "value": len(analysis), "threshold": f">= {TH['min_analysis_rows']}",
         "passed": len(analysis) >= TH["min_analysis_rows"],
         "why": "silent row loss upstream would invalidate every segment result"},

        {"check": "price_model_r2", "critical": True,
         "value": metrics["r2"], "threshold": f">= {TH['min_price_model_r2']}",
         "passed": metrics["r2"] >= TH["min_price_model_r2"],
         "why": "driver rankings are meaningless from a model that does not fit"},

        {"check": "opportunity_finite_nonneg", "critical": True,
         "value": (round(float(opp["revenue_opportunity"].sum()), 0) if len(opp) else 0.0),
         "threshold": ">= 0 and finite",
         "passed": bool(len(opp) == 0 or (np.isfinite(opp["revenue_opportunity"]).all()
                                          and (opp["revenue_opportunity"] >= 0).all())),
         "why": "a negative or infinite upside means the markup maths broke"},

        {"check": "cost_positive_in_analysis_set", "critical": False,
         "value": int((analysis["cost"] <= 0).sum()), "threshold": "== 0",
         "passed": bool((analysis["cost"] > 0).all()),
         "why": "informational - negative costs should already be excluded"},
    ]
    return checks


def main() -> int:
    checks = run_checks()
    width = 78
    print("=" * width)
    print("SHIPMENT PRICING ANALYTICS - INVARIANT CHECKS")
    print("=" * width)
    print(f"{'CHECK':<30} {'VALUE':>14} {'THRESHOLD':>22}  {'':<6}")
    print("-" * width)
    for c in checks:
        status = "PASS" if c["passed"] else ("FAIL" if c["critical"] else "warn")
        print(f"{c['check']:<30} {str(c['value']):>14} {c['threshold']:>22}  {status:<6}")
        if not c["passed"]:
            print(f"{'':<30} -> {c['why']}")
    print("-" * width)

    failed = [c for c in checks if c["critical"] and not c["passed"]]
    if failed:
        print(f"RESULT: {len(failed)} CRITICAL FAILURE(S) - results are not trustworthy")
        return 1
    print("RESULT: all critical invariants hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
