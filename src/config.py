"""Central configuration. Every tunable and business assumption lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw" / "shipment_data.csv"
PROCESSED = DATA / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# --- Data quality thresholds ---
MAX_NULL_RATE = 0.25          # columns above this get flagged, not silently imputed
OUTLIER_QUANTILE = 0.99       # winsorise the top 1% of skewed money/weight columns
MIN_VALID_COST = 0.0          # cost must be positive to be a billable shipment

# --- Pricing ---
# Markup = realised Cost / Base Shipping Price. Median is ~17x, tail runs to 380,000x,
# so every markup statistic is computed on winsorised data and reported as a median.
MARKUP_FLOOR = 1.0
TARGET_MARGIN_UPLIFT = 0.05   # the +5% price change we test in the experiment

# --- Experiment ---
ALPHA = 0.05                  # significance level
POWER = 0.80                  # target statistical power
MDE_RELATIVE = 0.03           # minimum detectable effect: 3% change in mean revenue
RANDOM_SEED = 42

# --- Segment analysis ---
SEGMENT_COLS = ["customer_information", "transport", "international",
                "express_shipment", "fragile", "remote_location", "material"]
MIN_SEGMENT_N = 100           # below this, a segment result is noise - suppress it
