# Shipment Pricing Analytics

Pricing and margin analysis on a 6,500-shipment sculpture-freight ledger.
Answers four commercial questions end to end:

1. **Can we trust the data?** — profiling, validation rules, and a reconciliation trail
2. **What drives price?** — a driver model over shipment attributes
3. **Are customers price-sensitive?** — express take-rate vs. express premium
4. **Should we reprice?** — a randomised A/B pricing experiment with a ship/no-ship rule

---

## Headline findings

| Finding | Number |
|---|---|
| Shipments excluded as non-billable (negative cost) | **659 (10.1%)** |
| Missing transport mode in source | **21.4%** |
| Price driver dominance — item value | **0.82 of total importance** |
| Express take-rate: Wealthy vs Working Class | **62.1% vs 22.6%** — at a *lower* premium |
| Price-sensitivity slope | **+1.11 ± 1.53 (R² 0.06)** — no suppression detected |
| Most underpriced segment | **Wood, 23% below book markup** |
| Largest single repricing opportunity | **Working Class, ~3.85M** |
| SLA breach rate | **38.7%** |

---

## Three design decisions worth defending in an interview

### 1. The A/A test failed first — and that was the point

Revenue here has a mean of 24,466 against a median of 382. Running the experiment
on raw revenue, an **A/A split of the same population showed a "-66% effect"
(p = 0.038)** — the metric was so heavy-tailed that a handful of shipments
decided which arm won.

The fix is standard practice on revenue metrics: **winsorise at p95 before
testing**, with the cap computed once on pooled data so it cannot differ by arm.
A/A then passes at p = 0.26. Trading a little bias for a large variance
reduction is what makes a mean-based test valid at all here.

### 2. Stratified randomisation, because simple randomisation broke the guardrail

Simple 50/50 assignment left a **3.2pp imbalance in express take-rate
(p = 0.0087)** — large enough to read as a treatment effect on the guardrail
metric when the simulation had applied *zero* take-rate change. Assignment is
now blocked on `express_shipment × customer_information`, and a **covariate
balance table** gates every result. `eval/evaluate.py` fails the build if any
covariate drifts below p = 0.05.

### 3. Observational elasticity sizes the hypothesis; it does not justify the price change

The express-premium analysis finds no price suppression — but premium and
take-rate are both driven by shipment mix we have not controlled for. That
makes it a **correlation good enough to size a test and nothing more**, which is
exactly why `experiment.py` exists. The simulated response model is stated as an
explicit assumption in one place and is the single number a reviewer should
challenge.

---

## Evaluation

Invariants, in priority order. The harness exits non-zero on any critical failure,
so it can gate CI.

| Check | Threshold | Catches |
|---|---|---|
| `aa_test_passes` | p ≥ 0.05 | A metric too noisy to test on |
| `covariate_balance` | all p ≥ 0.05 | A split confounded with the treatment |
| `reconciliation_holds` | raw − removed == final | Silent row loss |
| `winsorisation_only_caps` | markup ≤ markup_raw | Capping logic inverted |
| `analysis_rows` | ≥ 5,000 | Upstream data loss |
| `price_model_r2` | ≥ 0.70 | Driver rankings from a model that doesn't fit |
| `opportunity_finite_nonneg` | ≥ 0, finite | Broken markup arithmetic |

```bash
python -m eval.evaluate
```

**Proof it catches something** — turning stratification off:

```
STRATIFIED (production)     worst covariate p = 0.3298  -> BALANCED   -> exit 0
SIMPLE RANDOM (broken)      worst covariate p = 0.0087  -> IMBALANCED -> exit 1
```

---

## The experiment result, stated honestly

A +5% express premium produces a **+1.1% revenue lift, p = 0.85 — not
significant**. With 2,920 shipments per arm the **minimum detectable effect is
15.8%**, and a 5% uplift on the ~33% of shipments that choose express can only
move total revenue ~1.6%.

So the correct read is not "the price change doesn't work" — it is **"this
sample cannot answer the question."** Detecting a 3% effect would need ~80,604
shipments per arm — computed on the same winsorised metric the test itself
uses, not on raw revenue (which would demand ~2.8M and is not a usable number
at all). The options are a longer test window, a larger price change, or a
variance-reduction technique such as CUPED.

Reporting an underpowered null as a null is the mistake this section exists to avoid.

---

## Setup

```bash
pip install -r requirements.txt
```

## Running

**Start here — [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb)** walks the
whole analysis with charts and renders directly on GitHub. It imports from
`src/` rather than re-implementing anything, so there is one source of truth and
no copy-paste drift. Regenerate it with `python build_notebook.py`.

```bash
python -m src.pipeline
```

```bash
python -m eval.evaluate
```

```bash
streamlit run app.py
```

---

## Layout

```
notebooks/analysis.ipynb   the narrative walkthrough, charts included
build_notebook.py          regenerates that notebook from src/
src/config.py       paths, thresholds, and every business assumption in one place
src/data.py         load, rename, parse dates, derive markup / lead time / SLA
src/quality.py      profiling, 8 validation rules, reconciliation trail
src/pricing.py      price driver model + realised markup by segment
src/elasticity.py   express take-rate vs premium, logit price-sensitivity fit
src/experiment.py   power, stratified assignment, A/A, balance, tests, decision rule
src/segments.py     revenue opportunity + pricing-vs-service root-cause diagnosis
src/pipeline.py     runs all five stages, writes artifacts
eval/evaluate.py    invariant harness, non-zero exit on critical failure
eval/thresholds.json documented floors as data, not magic numbers
app.py              five-tab Streamlit console
```

---

## Extending this

1. **CUPED variance reduction** — use pre-period spend as a covariate to cut the
   MDE; the single highest-value fix given the power finding above
2. **Sequential testing** — allow early stopping with alpha spending instead of a fixed horizon
3. **Per-segment elasticity** — fit separate sensitivity curves for Wealthy vs Working Class
   rather than one pooled slope
4. **Cost-to-serve model** — the SLA diagnosis flags Wood as "underpriced AND late";
   splitting genuine service cost from mispricing needs a cost model this ledger lacks

---

## Data note

Source: the shipment ledger from
[entbappy/Shipment-Price-Prediction-ML-Project](https://github.com/entbappy/Shipment-Price-Prediction-ML-Project),
which frames the problem as price *prediction*. This project reframes it as a
pricing *decision* problem — elasticity, experimentation, and segment margin —
and adds the quality, experiment, and evaluation layers.
