"""End-to-end run. Produces every artifact the dashboard and README rely on.

    python -m src.pipeline
"""
import json
import pandas as pd
from . import config as C
from .data import load
from .quality import profile, validate, build_analysis_set, reconciles
from .pricing import drivers, leakage_table
from .elasticity import build_cells, fit_sensitivity, willingness_to_pay
from .experiment import (assign_arms, simulate_outcomes, prepare_metric, balance_check,
                         analyse, aa_test, decide, mde_given_n, required_sample_size)
from .segments import opportunity, sla_vs_price, summary


def run(verbose: bool = True) -> dict:
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    C.REPORTS.mkdir(parents=True, exist_ok=True)
    say = print if verbose else (lambda *a, **k: None)

    # 1 - load and quality-gate
    raw = load()
    prof, rules = profile(raw), validate(raw)
    analysis, recon = build_analysis_set(raw)
    say(f"[1/5] quality      raw={len(raw)} -> analysis={len(analysis)}  reconciles={reconciles(recon)}")

    # 2 - price drivers
    imp, model_metrics = drivers(analysis)
    say(f"[2/5] price model  R2={model_metrics['r2']}  top driver={imp.iloc[0]['driver']}")

    # 3 - elasticity
    cells = build_cells(analysis)
    sens = fit_sensitivity(cells)
    wtp = willingness_to_pay(analysis)
    say(f"[3/5] elasticity   slope={sens.get('slope')} +/- {sens.get('std_error')}  ->  {sens.get('interpretation')}")

    # 4 - experiment
    exp = simulate_outcomes(assign_arms(analysis))
    exp, cap = prepare_metric(exp)
    bal, aa = balance_check(exp), aa_test(exp)
    res = analyse(exp)
    n_arm = min(res["n_control"], res["n_treatment"])
    mde = mde_given_n(exp["revenue"].std(), exp["revenue"].mean(), n_arm)
    decision = decide(res, aa)
    say(f"[4/5] experiment   A/A={aa['verdict'].split(' -')[0]}  balanced={bool(bal['balanced'].all())}  MDE={mde:.1f}%")

    # 5 - segments
    opp, diag, summ = opportunity(analysis), sla_vs_price(analysis), summary(analysis)
    say(f"[5/5] segments     {summ['segments_underpriced']} underpriced  |  largest: {summ['largest_single_opportunity']}")

    # persist
    analysis.to_csv(C.PROCESSED / "analysis_set.csv", index=False)
    for name, frame in [("quality_profile", prof), ("quality_rules", rules),
                        ("reconciliation", recon), ("price_drivers", imp),
                        ("leakage", leakage_table(analysis)), ("elasticity_cells", cells),
                        ("willingness_to_pay", wtp), ("balance_check", bal),
                        ("opportunity", opp), ("sla_diagnosis", diag)]:
        frame.to_csv(C.PROCESSED / f"{name}.csv", index=False)

    results = {
        "quality": {"raw_rows": len(raw), "analysis_rows": len(analysis),
                    "reconciles": bool(reconciles(recon))},
        "price_model": model_metrics,
        "elasticity": sens,
        "experiment": {**res, "metric_cap": round(cap, 0), "mde_pct": round(mde, 1),
                       "n_needed_for_3pct": required_sample_size(exp["revenue"].std(),
                                                                 exp["revenue"].mean()),
                       "aa": aa, "balanced": bool(bal["balanced"].all()), "decision": decision},
        "segments": summ,
    }
    (C.REPORTS / "results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    say(f"\nartifacts -> {C.PROCESSED}  and  {C.REPORTS / 'results.json'}")
    say(f"DECISION: {decision}")
    return results


if __name__ == "__main__":
    run()
