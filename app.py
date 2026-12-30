"""Pricing analytics console.  streamlit run app.py"""
import json
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from src import config as C
from src.data import load
from src.quality import profile, validate, build_analysis_set, reconciles
from src.pricing import leakage_table, drivers
from src.elasticity import build_cells, fit_sensitivity, willingness_to_pay
from src.experiment import (assign_arms, simulate_outcomes, prepare_metric,
                            balance_check, analyse, aa_test, decide, mde_given_n)
from src.segments import opportunity, sla_vs_price, summary

st.set_page_config(page_title="Shipment Pricing Analytics", page_icon="SP", layout="wide")


@st.cache_data
def get_data():
    raw = load()
    analysis, recon = build_analysis_set(raw)
    return raw, analysis, recon


raw, analysis, recon = get_data()

st.title("Shipment Pricing Analytics")
st.caption("Data quality -> price drivers -> elasticity -> A/B pricing experiment -> segment opportunity")

s = summary(analysis)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Billable shipments", f"{s['shipments']:,}", f"-{len(raw)-len(analysis)} excluded")
k2.metric("Median markup", f"{s['median_markup']}x")
k3.metric("SLA breach rate", f"{s['sla_breach_pct']}%")
k4.metric("Underpriced segments", s["segments_underpriced"])

tabs = st.tabs(["Data quality", "Price drivers", "Elasticity", "A/B experiment", "Segment opportunity"])

with tabs[0]:
    st.subheader("Validation rules")
    st.caption("Nothing is dropped silently - every exclusion is a named rule with a row count.")
    st.dataframe(validate(raw), use_container_width=True, hide_index=True)
    st.subheader("Reconciliation")
    st.dataframe(recon, use_container_width=True, hide_index=True)
    if reconciles(recon):
        st.success("Reconciles: raw - removed == final")
    else:
        st.error("Does not reconcile - rows were lost silently")
    with st.expander("Full column profile"):
        st.dataframe(profile(raw), use_container_width=True, hide_index=True)

with tabs[1]:
    imp, met = drivers(analysis)
    st.subheader(f"What moves price  (model R2 = {met['r2']})")
    top = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(top["driver"], top["importance"], color="#4c78a8")
    ax.set_xlabel("importance"); fig.tight_layout()
    st.pyplot(fig)
    st.dataframe(imp.head(12), use_container_width=True, hide_index=True)

with tabs[2]:
    st.subheader("Willingness to pay by customer type")
    st.dataframe(willingness_to_pay(analysis), use_container_width=True, hide_index=True)
    cells = build_cells(analysis)
    sens = fit_sensitivity(cells)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.metric("Price-sensitivity slope", f"{sens.get('slope')}", f"+/- {sens.get('std_error')}")
        st.caption(f"R2 = {sens.get('r2')} across {sens.get('n_cells')} cells")
        st.info(sens.get("interpretation", ""))
        st.warning("Observational, not causal - confounded by shipment mix. "
                   "This sizes a hypothesis; the A/B tab tests it.")
    with c2:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        ax.scatter(cells["premium"], 100 * cells["take_rate"], s=cells["n"] / 8, alpha=.7, color="#e45756")
        ax.set_xlabel("express premium (x standard)"); ax.set_ylabel("express take-rate %")
        fig.tight_layout(); st.pyplot(fig)
    st.dataframe(cells, use_container_width=True, hide_index=True)

with tabs[3]:
    st.subheader("A/B test: +5% express premium")
    colA, colB = st.columns([1, 2])
    with colA:
        uplift = st.slider("Price uplift", 0.0, 0.30, 0.05, 0.01)
        drop = st.slider("Assumed take-rate drop (abs)", 0.0, 0.30, 0.0, 0.01,
                         help="0.0 encodes the observational finding of no price suppression")
        strat = st.checkbox("Stratified randomisation", value=True)
    exp = simulate_outcomes(assign_arms(analysis, stratify=strat), uplift=uplift,
                            true_take_rate_drop=drop)
    exp, cap = prepare_metric(exp)
    bal, aa = balance_check(exp), aa_test(exp)
    res = analyse(exp)
    n_arm = min(res["n_control"], res["n_treatment"])
    mde = mde_given_n(exp["revenue"].std(), exp["revenue"].mean(), n_arm)
    with colB:
        m1, m2, m3 = st.columns(3)
        m1.metric("Revenue lift", f"{res['relative_lift_pct']}%",
                  f"p = {res['p_value']}")
        m2.metric("Detectable at this n", f"{mde:.1f}%")
        m3.metric("A/A validity", "PASS" if not aa["aa_significant"] else "FAIL",
                  f"p = {aa['aa_p_value']}")
        st.caption(f"95% CI on the difference: [{res['ci95_low']}, {res['ci95_high']}]  "
                   f"| metric winsorised at {cap:,.0f}")
    verdict = decide(res, aa)
    if verdict.startswith("SHIP"):
        st.success(verdict)
    else:
        st.error(verdict)
    st.subheader("Pre-treatment covariate balance")
    st.dataframe(bal, use_container_width=True, hide_index=True)
    if not bal["balanced"].all():
        st.error("Imbalanced covariates - the split is confounded, results are not usable.")

with tabs[4]:
    st.subheader("Revenue opportunity from repricing to the book median")
    opp = opportunity(analysis)
    st.dataframe(opp, use_container_width=True, hide_index=True)
    st.caption("Dimensions overlap - read the largest single row, not the sum.")
    st.subheader("Is it a pricing problem or a service problem?")
    st.dataframe(sla_vs_price(analysis), use_container_width=True, hide_index=True)
