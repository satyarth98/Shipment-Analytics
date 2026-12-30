"""Generates notebooks/analysis.ipynb.

The notebook imports from src/ rather than re-implementing anything, so there
is exactly one source of truth for the analysis. This script only assembles it.

    python build_notebook.py
"""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
C = []


def md(t):
    C.append(nbf.v4.new_markdown_cell(t.strip()))


def code(t):
    C.append(nbf.v4.new_code_cell(t.strip()))


# ------------------------------------------------------------------- header
md("""
# Shipment Pricing Analytics

Where is margin leaking, can repricing recover it, and could an experiment ever
prove the fix?

This notebook is a **narrative over `src/`** — every function it calls lives in
the package, so there is one implementation and no copy-paste drift. Run
`python -m src.pipeline` for the headless version that writes
`reports/results.json`.

| Section | Question |
|---|---|
| 1 | Can we trust the data? |
| 2 | What actually drives shipping cost? |
| 3 | Which segments are underpriced? |
| 4 | Is the experiment even valid? |
| 5 | Could it detect the effect we care about? |
""")

code("""
import sys, warnings
sys.path.insert(0, "..")
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from src import config as C
from src import data, quality, pricing, segments, experiment as exp

plt.rcParams.update({
    "figure.figsize": (9, 4.2), "figure.dpi": 110,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": .25, "grid.linestyle": ":",
    "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold",
})
INK, ACC, WARN = "#12161c", "#1f4e79", "#b3541e"
print("modules loaded")
""")

# ------------------------------------------------------------------- 1 quality
md("""
---
## 1 &nbsp;Can we trust the data?

Nothing else matters until this is answered. The rule here is that rows are
never dropped silently — every exclusion is counted and has to reconcile.
""")

code("""
raw = data.load()
analysis, excluded = quality.build_analysis_set(raw)

print(f"raw rows        {len(raw):>6,}")
print(f"excluded        {len(excluded):>6,}  ({100*len(excluded)/len(raw):.1f}%)")
print(f"analysis set    {len(analysis):>6,}")
print(f"reconciles      {len(raw) == len(analysis) + len(excluded)}")
""")

md("""
The 659 excluded rows have **negative realised cost**. A shipment that costs
negative money is not an outlier, it is a recording error — keeping it would
corrupt both the price model and the revenue metric.

**The check I did not run:** whether those 659 are missing at random. If they
cluster in one material or transport mode, the leakage estimate below is biased.
That is the sharpest available criticism of this analysis.
""")

code("""
miss = (100 * raw.isna().mean()).round(1)
miss = miss[miss > 0].sort_values()

fig, ax = plt.subplots(figsize=(9, 3.4))
bars = ax.barh(miss.index, miss.values, color=ACC, height=.62)
bars[-1].set_color(WARN)
for y, v in enumerate(miss.values):
    ax.text(v + .3, y, f"{v}%", va="center", fontsize=8.5)
ax.set_xlabel("% missing in the raw file")
ax.set_title("Missingness sits only in descriptive fields, never transactional ones")
ax.set_xlim(0, miss.max() * 1.18)
plt.tight_layout(); plt.show()
""")

md("""
**The pattern is the finding.** Missingness touches how it shipped, what it is
made of, how big it is — and never touches item value, base price, cost or the
service flags, which are 0% missing.

That is what you would expect if the transactional fields come out of a billing
system while the descriptive ones are typed in by hand. Missing values were
encoded as an explicit `Unknown` category rather than imputed: inventing a
transport mode for 21.4% of the book would be asserting something we do not know.
""")

# ------------------------------------------------------------------ 2 pricing
md("""
---
## 2 &nbsp;What actually drives shipping cost?

A gradient-boosted model on `log(cost)`. Its job is **not** prediction — it is a
measuring instrument. What matters is the residual: where does realised cost sit
above or below what the drivers say it should be?
""")

code("""
imp, metrics = pricing.drivers(analysis)
print(f"R2 {metrics['r2']:.2f}   MAE (log) {metrics['mae_log']:.3f}   "
      f"train {metrics['n_train']:,} / test {metrics['n_test']:,}")

top = imp.head(8).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 3.6))
bars = ax.barh(top["driver"], top["importance"], color=ACC, height=.6)
bars[-1].set_color(WARN)
for y, v in enumerate(top["importance"]):
    ax.text(v + .012, y, f"{v:.3f}", va="center", fontsize=8.5)
ax.set_xlabel("share of total split gain")
ax.set_title("One feature holds 82% of the model")
ax.set_xlim(0, top["importance"].max() * 1.18)
plt.tight_layout(); plt.show()
""")

md("""
`item_value` alone is **82%** of the model. That reads oddly until you remember
that most of the cost of moving valuable goods is insurance and specialist
handling — both priced off value, not mass.

**Weight gets 1.0%, and that is not evidence weight does not matter.** Two
things are happening. Weight and item value are correlated, and boosting gives
split credit to whichever correlated feature it reaches first, so tree
importance understates the loser. And the weight column runs from a median of
3,110 to a maximum of 118 million — almost certainly a unit inconsistency in the
source. Permutation importance or SHAP would attribute this more fairly.

`R2 = 0.96` is on the log scale, and pricing is largely mechanical. This is not
a prediction achievement.
""")

# ------------------------------------------------------------------ 3 leakage
md("""
---
## 3 &nbsp;Which segments are underpriced?

The unit of comparison is **markup** — realised cost over quoted base price —
not raw cost.

Comparing raw cost across materials would tell you bronze shipments cost more
than clay ones. True, and useless: bronze items are worth more. Dividing by base
price asks the question a pricing analyst actually cares about — *for a given
quote, how much do we collect?*
""")

code("""
leak = pricing.leakage_table(analysis)
book = analysis["markup"].median()
show = leak.head(6).iloc[::-1]
lbl = show["dimension"] + " · " + show["segment"].astype(str)

fig, ax = plt.subplots(figsize=(9, 3.6))
bars = ax.barh(lbl, show["median_markup"], color=ACC, height=.6)
bars[-1].set_color(WARN)
ax.axvline(book, color=INK, ls="--", lw=1.2)
ax.text(book, -.75, f"  book median {book:.2f}x", fontsize=8.5, color=INK)
for y, (m, d) in enumerate(zip(show["median_markup"], show["vs_overall_pct"])):
    ax.text(m + .12, y, f"{m:.2f}x   ({d:+.1f}%)", va="center", fontsize=8.5)
ax.set_xlabel("median markup (realised cost / base price)")
ax.set_title("Nine segments sit below the book markup")
ax.set_xlim(0, show["median_markup"].max() * 1.35)
plt.tight_layout(); plt.show()

opp = segments.opportunity(analysis)
print(f"segments underpriced        {len(leak[leak.vs_overall_pct < 0]):>12}")
print(f"largest single opportunity  Rs {opp['revenue_opportunity'].max():>12,.0f}")
""")

md("""
Medians throughout, because markup runs from 3.9x to 5,177x — a mean would be
meaningless.

**Rs 3.85M is an upper bound, not a recoverable amount.** It assumes volume is
unchanged when you raise price, which is exactly what the experiment was built
to test. Notice too that Wood breaches SLA at roughly the book average, so this
is not simply "cheap shipments are slow ones" — and observational data cannot
separate those explanations. Hence the experiment.
""")

# ------------------------------------------------------------------ 4 aa test
md("""
---
## 4 &nbsp;Is the experiment even valid?

Before running the real test, split the population in two and change **nothing**.
You should find no effect. If you find one, your procedure is broken — not the
world.
""")

code("""
armed = exp.assign_arms(analysis, stratify=True)
sim   = exp.simulate_outcomes(armed)

raw_rev = sim["revenue"]
print(f"raw revenue   mean {raw_rev.mean():>12,.0f}")
print(f"              median {raw_rev.median():>10,.0f}")
print(f"              ratio  {raw_rev.mean()/raw_rev.median():>10.1f}x")

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
axes[0].hist(raw_rev, bins=120, color=WARN)
axes[0].axvline(raw_rev.median(), color=INK, ls="--", lw=1.2)
axes[0].set_yscale("log"); axes[0].set_title("Raw revenue — the tail is the problem")
axes[0].set_xlabel("revenue per shipment"); axes[0].set_ylabel("count (log)")

cap = raw_rev.quantile(exp.METRIC_CAP_Q)
axes[1].hist(raw_rev.clip(upper=cap), bins=60, color=ACC)
axes[1].axvline(cap, color=INK, ls="--", lw=1.2)
axes[1].text(cap, axes[1].get_ylim()[1]*.85, f"  p95 cap\\n  {cap:,.0f}", fontsize=8)
axes[1].set_title("After 95th-percentile winsorisation")
axes[1].set_xlabel("revenue per shipment")
plt.tight_layout(); plt.show()
""")

code("""
capped, cap_value = exp.prepare_metric(sim)   # returns (frame, cap)

# A single A/A run is one draw. Repeat it across seeds on both metrics: a
# trustworthy metric should almost never call a null split significant.
SEEDS = range(1, 41)
rows = []
for s in SEEDS:
    r = exp.aa_test(sim, seed=s)       # raw revenue
    w = exp.aa_test(capped, seed=s)    # winsorised
    rows.append({"seed": s,
                 "raw_lift": r["aa_lift_pct"], "raw_p": r["aa_p_value"],
                 "cap_lift": w["aa_lift_pct"], "cap_p": w["aa_p_value"]})
aa = pd.DataFrame(rows)
aa_cap = exp.aa_test(capped)   # the canonical run the decision rule reads

print(f"{'':20}{'false positives':>17}{'|lift| median':>15}{'|lift| worst':>14}")
for name, p, l in [("raw metric", "raw_p", "raw_lift"),
                   ("winsorised", "cap_p", "cap_lift")]:
    fp = (aa[p] < .05).mean()
    print(f"{name:20}{fp:>16.0%}{aa[l].abs().median():>14.1f}%{aa[l].abs().max():>13.1f}%")
print(f"\\nnominal false-positive rate at alpha=0.05 should be ~5%   (n={len(SEEDS)} seeds)")
""")

code("""
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.scatter(aa["seed"], aa["raw_lift"], s=26, color=WARN, label="raw revenue", zorder=3)
ax.scatter(aa["seed"], aa["cap_lift"], s=26, color=ACC, label="winsorised", zorder=3)
ax.axhline(0, color=INK, lw=1)
ax.set_xlabel("A/A seed"); ax.set_ylabel("apparent lift, %")
ax.set_title("Same population split in half, nothing changed - the raw metric still swings wildly")
ax.legend(frameon=False, loc="upper right")
plt.tight_layout(); plt.show()

worst = aa.loc[aa["raw_p"].idxmin()]
print(f"worst raw seed: {worst.seed:.0f} -> {worst.raw_lift:+.1f}% at p={worst.raw_p:.3f}")
print(f"same seed, winsorised: {worst.cap_lift:+.1f}% at p={worst.cap_p:.3f}")
""")

md("""
**This is the point of the whole section.** Nothing was changed between the two
arms — any non-zero result is noise by construction. Yet on the raw metric the
apparent "effect" swings by tens of percent from one seed to the next, and it
crosses the significance line far more often than the 5% a correct test should.

**Why.** Mean revenue is roughly 64x the median, so a handful of enormous
shipments dominate the sample mean. Variance that large means two *random*
halves of the same population differ wildly by luck alone — and a t-test reads
that luck as a real effect.

A metric whose validity check depends on which seed you happened to use is not a
usable metric. Winsorising collapses that spread and brings the false-positive
rate back toward nominal.

**Why winsorising rather than the alternatives.** Trimming deletes rows and
changes the population under test. A log transform fixes variance but makes the
effect multiplicative on a log scale, which no finance team can read. A median
has no additive interpretation — you cannot multiply it by volume. Winsorising
keeps every row and keeps the metric in rupees.

The cap is computed **once on pooled data** so it cannot differ by arm.
""")

code("""
bal = exp.balance_check(armed)
print(bal.to_string(index=False))
print(f"\\nall strata balanced: {bal['balanced'].all()}")
""")

md("""
Simple randomisation left express share **3.2 percentage points** apart between
arms at p=0.0087. Express drives revenue directly, so that imbalance would have
surfaced as a treatment effect.

Randomisation makes arms equal *in expectation*. Stratification makes them equal
*in the sample you actually have* — and 5,841 rows is not infinity.
""")

# ------------------------------------------------------------------- 5 power
md("""
---
## 5 &nbsp;Could the test detect the effect we care about?

This is the question almost nobody asks, and it is the one that decides whether
the experiment was worth running.
""")

code("""
res = exp.analyse(capped)
n_arm = int(min(res["n_control"], res["n_treatment"]))
mde   = exp.mde_given_n(capped["revenue"].std(), capped["revenue"].mean(), n_arm)
need  = exp.required_sample_size(capped["revenue"].std(), capped["revenue"].mean())

print(f"observed lift        {res['relative_lift_pct']:>8.2f}%")
print(f"95% CI               [{res['ci95_low']:,.0f}, {res['ci95_high']:,.0f}]")
print(f"p-value              {res['p_value']:>8.3f}")
print(f"significant          {res['significant']}")
print()
print(f"n per arm            {n_arm:>8,}")
print(f"MDE at this n        {mde:>8.1f}%   <- smallest effect detectable")
print(f"n needed for 3% MDE  {need:>8,}   per arm")
""")

code("""
ns  = np.logspace(2.5, 5.4, 220)
std, mean = capped["revenue"].std(), capped["revenue"].mean()
curve = [exp.mde_given_n(std, mean, int(n)) for n in ns]

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(ns, curve, color=ACC, lw=2)
ax.axhline(3, color=INK, ls="--", lw=1.1)
ax.text(ns[0], 3.3, "  3% — the effect the business cared about", fontsize=8.5)

ax.scatter([n_arm], [mde], color=WARN, zorder=5, s=45)
ax.annotate(f"what we had\\n{n_arm:,}/arm → MDE {mde:.1f}%",
            (n_arm, mde), textcoords="offset points", xytext=(14, 8),
            fontsize=8.5, color=WARN, weight="bold")

ax.scatter([need], [3], color=INK, zorder=5, s=45)
ax.annotate(f"what we needed\\n{need:,}/arm",
            (need, 3), textcoords="offset points", xytext=(-96, 22), fontsize=8.5)

ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("sample size per arm (log)"); ax.set_ylabel("minimum detectable effect, % (log)")
ax.set_title("The test could not have detected the effect it was built to find")
plt.tight_layout(); plt.show()
""")

md("""
### The result

The observed lift is **+1.08% at p=0.85**, and the confidence interval spans
roughly −245 to +298 rupees — it straddles zero comfortably. We cannot even
establish the *direction* of the effect.

But the null was guaranteed before a single row was assigned. With ~2,920 per
arm the smallest detectable effect was **15.8%**, and nobody expected a 5%
express premium to move revenue by 15.8%. Detecting 3% would take about
**80,600 per arm** — roughly 14x the entire dataset.

So the honest reporting is not *"no effect"* and certainly not *"a promising
+1.08% trend"*. It is **"this test could not answer the question."** The useful
output is the sample-size requirement, which tells the business that this
experiment is not viable at current volume and the design or the metric has to
change.

**What I would add next:** CUPED — use a pre-period revenue covariate to strip
out predictable variance. On a metric this noisy it could cut the required
sample materially, and variance is the binding constraint here.
""")

code("""
print(exp.decide(res, aa_cap))
""")

# ------------------------------------------------------------------- close
md("""
---
## What this analysis does and does not support

| Claim | Status |
|---|---|
| Rs 3.85M gap across 9 segments | Measured — but an **upper bound**, assumes volume holds |
| Price model R² 0.96 | Real, on log scale — an instrument, not a prediction result |
| A/A false-positive rate: raw metric vs winsorised | Measured across 40 seeds |
| Test underpowered, MDE 15.8% | Measured — the strongest claim here |
| "Demand is price-insensitive" | **Not supported.** Elasticity slope 1.111 with SE 1.528 — indistinguishable from zero |

The elasticity distinction matters. *"This analysis cannot detect price
sensitivity"* is what the data says. *"Demand is insensitive"* is a different and
unsupported claim.

Run `python -m src.pipeline` to regenerate every number, and
`python -m eval.evaluate` for the invariants, which exit non-zero on failure.
""")

nb["cells"] = C
nb.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata.language_info = {"name": "python", "version": "3.11"}

out = Path("notebooks")
out.mkdir(exist_ok=True)
path = out / "analysis.ipynb"
nbf.write(nb, str(path))
print(f"written -> {path}  ({len(C)} cells)")
