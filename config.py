"""Central configuration: paths, model, detection thresholds.

All tunable thresholds live here (see CLAUDE.md). User-facing texts go in i18n.py.
"""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"
PRICES_CSV = DATA_DIR / "prices.csv"
DEMO_TRUTH_CSV = DATA_DIR / "demo_truth.csv"
BUSINESSES_CSV = DATA_DIR / "businesses.csv"
PRODUCTS_CSV = DATA_DIR / "products.csv"
EINVOICES_CSV = DATA_DIR / "einvoices.csv"
RECEIPTS_CSV = DATA_DIR / "receipts.csv"
OPEN_DATA_DIR = DATA_DIR / "open"
VAT_RATE = 0.12
ENV_FILE = BASE_DIR / ".env"


def load_env(path: Path = ENV_FILE) -> None:
    """Tiny .env loader (no extra deps). Existing environment variables win."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


load_env()

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "").strip()
MODEL = os.environ.get("CLAUDE_MODEL", "").strip() or "claude-sonnet-5-5"
AI_ENABLED = bool(ANTHROPIC_API_KEY)

# --- Detection thresholds -------------------------------------------------
WINDOW_DAYS = 30            # "price before discount" = min price of the previous 30 days
MIN_WINDOW_COVERAGE = 7     # need at least this many observed days in the window to judge
TOLERANCE = 0.01            # 1% slack for rounding when comparing prices
NO_SAVING_PCT = 0.02        # real saving below 2% => "discount" gives no real saving
PUMP_MIN_RAISE = 0.10       # price raised by >=10% before the promo => pump-and-dump candidate
PUMP_SALE_VS_BASE = 0.97    # sale price >= 97% of pre-pump base => the cut just undoes the raise
PUMP_MARKET_GAP = 0.05      # raise not explained by market: seller rose >=5% more than market
ENDLESS_DAYS = 45           # promo running this many days => "endless sale"
ENDLESS_MAX_OLD_DAYS = 3    # ...while the crossed-out price was actually charged <= 3 days
LABEL_GAP = 0.03            # stated % differs from real % by >3 p.p. => mislabeled discount
MARKET_PREMIUM = 0.05       # crossed-out price >=5% above market median => inflated reference

EPISODE_MAX_GAP_DAYS = 14   # promo receipts further apart than this start a new episode
NEVER_CHARGED_DAYS = 90     # look back this far for the "old price" actually being charged
IMPOSSIBLE_MARKUP_FACTOR = 2.0  # old price margin over cost > 2x the normal margin
PUMP_PRE_DAYS = 14          # "price just before the sale" = median of the last 14 days
PUMP_BASE_FROM, PUMP_BASE_TO = 90, 30   # "own history" = median of days -90 .. -30

# Risk points per flag (sum, capped at 100)
FLAG_WEIGHTS = {
    "old_above_min30": 40,
    "old_never_charged": 30,
    "impossible_markup": 25,
    "pump": 40,
    "endless": 35,
    "label_gap": 40,          # base; plus min(LABEL_GAP_MAX_EXTRA, gap * LABEL_GAP_SCALE)
    "no_saving": 25,
    "above_fair_price": 25,   # model-based: old price above the predicted fair price
    "foreign_currency": 40,   # announcement / price tag in a foreign currency
    "restricted_goods": 50,   # discount or promotion on alcohol / tobacco
}

# Legal role of each flag. "violation": the flag itself breaks a cited rule. "evidence": supports a case
# (e.g. 187-22 3rd para, artificial raise) but is not a violation by itself; the inspector decides.
# Citations are (doc_slug, unit_id) in data/raw/laws/chunks.jsonl, so the text can be quoted verbatim.
FLAG_LEGAL = {
    "old_above_min30": ("violation", [("retail_rules_res75", "187-22")], "VM-75 187-22 (2nd para)"),
    "endless": ("violation", [("retail_rules_res75", "187-22")], "VM-75 187-22 (2nd para)"),
    "label_gap": ("violation", [("retail_rules_res75", "187-25")], "VM-75 187-25"),
    "foreign_currency": ("violation", [("advertising_law", "16")], "Advertising Law OʻRQ-776 art. 16"),
    "restricted_goods": ("violation", [("retail_rules_res75", "187-22"), ("retail_rules_res75", "60-3"),
                                       ("retail_rules_res75", "60-4")], "VM-75 187-22 (1st para), 60-3, 60-4"),
    "pump": ("evidence", [("retail_rules_res75", "187-22")], "VM-75 187-22 (3rd para)"),
    "old_never_charged": ("evidence", [("retail_rules_res75", "187-22")], "VM-75 187-22 (2nd, 3rd para)"),
    "impossible_markup": ("evidence", [], "purchase cost (e-invoices): supporting evidence"),
    "no_saving": ("evidence", [("retail_rules_res75", "187-22")], "VM-75 187-22 (3rd para)"),
    "above_fair_price": ("evidence", [], "model estimate: supporting evidence"),
}
# insufficient history -> the seller must show its 30-day price record (187-23) on request
RECORDS_REQUEST_BASIS = [("retail_rules_res75", "187-23")]
RESTRICTED_CATEGORIES = {"alkogol": "alcohol", "tamaki": "tobacco", "алкоголь": "alcohol", "табак": "tobacco"}
NATIONAL_CURRENCY = "UZS"
ANNOUNCE_MATCH_DAYS = 3     # an announcement belongs to a promotion if its period overlaps (± this many days)

# --- Local models (train.py) ------------------------------------------------
FAIR_PRICE_X_DEFAULT = 0.25   # above_fair_price threshold if models/meta.json has none (tuned on TRAIN)
MODEL_MIN_P = 0.5             # model probability counts towards the final risk only from here
# Flags that depend on (noisy) price history. If ONLY these fired and the model is clearly negative
# (p < MODEL_CLEAR_P, tuned on TRAIN and stored in models/meta.json), they count MODEL_DAMP of their points.
SOFT_FLAGS = {"old_above_min30", "no_saving", "above_fair_price"}
SOFT_MAX_EXCESS = 0.05        # old_above_min30 is soft only if the old price is <= 5% above the 30-day min
MODEL_CLEAR_P = 0.10          # defaults; train.py tunes both on TRAIN and stores them in models/meta.json
MODEL_DAMP = 0.25
ANOMALY_BONUS = 5             # points added when IsolationForest marks a promotion as unusual
ANOMALY_CONTAMINATION = 0.05
# model confidence levels for p (how sure the classifier is; the business trust score is TRUST_* below)
CONFIDENCE_LEVELS = [(0.8, "high"), (0.5, "medium"), (0.0, "low")]

# label_gap alone must reach "serious": 40 + min(15, gap * 50), gap as a fraction (0.25 = 25 p.p.).
# The base alone is the "serious" cut-off, so even a gap just over LABEL_GAP (3 p.p.) gives > 41.5.
LABEL_GAP_SCALE = 50
LABEL_GAP_MAX_EXTRA = 15

# Risk score (0-100) -> level
LEVELS = [
    (70, "critical"),
    (40, "serious"),
    (20, "warning"),
    (0, "ok"),
]


def risk_level(score: float) -> str:
    for threshold, name in LEVELS:
        if score >= threshold:
            return name
    return "ok"


# --- Business trust score (trust.py) -------------------------------------------
# trust = 100 * prod(1 - score / 100) over the business's promotions with signs of a violation (level != ok),
# score = the FINAL combined risk from engine.analyze (rules + model). One such promotion at risk s gives
# 100 - s; each further one takes its risk share of what is left. Promotions without signs change nothing.
TRUST_NEEDS_RULE_FLAG = True   # count a promotion only if at least one rule fired: a risk from the model alone
                               # has no evidence the business could see or answer (it is reported as model_only)
# the trust level is the risk level of (100 - trust), so one promotion's risk level and the trust level agree
TRUST_LEVELS = {"critical": "very_low", "serious": "low", "warning": "medium", "ok": "high"}
# Time decay: a violation's risk counts in full for TRUST_DECAY_FULL_DAYS after the promotion ended, then fades
# linearly to TRUST_DECAY_MIN_WEIGHT at TRUST_DECAY_END_DAYS and stays there. MIN_WEIGHT = 1.0 switches decay off.
TRUST_DECAY_FULL_DAYS = 30
TRUST_DECAY_END_DAYS = 180
TRUST_DECAY_MIN_WEIGHT = 0.25

# --- Alerts (alerts.py) ---------------------------------------------------------
ALERTS_JSON = DATA_DIR / "alerts.json"
BUSINESS_RESPONSE_DAYS = 10    # calendar days the business has to answer a sent promotion alert (the due day
                               # included); after that the Committee may escalate it without an answer
# Committee alert when a business's trust score (with decay) is below a threshold; most severe first
TRUST_THRESHOLDS = [(30, "serious_case"), (50, "inspection"), (70, "warning")]


def trust_level(trust: float | None) -> str:
    """'not_assessed' = no promotions in the data (e.g. manufacturers, wholesalers)."""
    if trust is None or trust != trust:  # None or NaN
        return "not_assessed"
    return TRUST_LEVELS[risk_level(100 - trust)]


# Agricultural products are exempt from the 30-day lowest-price rule.
AGRI_CATEGORIES = {"meva-sabzavot", "qishloq xo'jaligi", "фрукты и овощи", "agriculture"}

# --- Platform app (platform_app.py) ------------------------------------------------
import os as _os
# the app's data: a 60-shop demo world by default (py generate_platform_data.py --retailers 60 --seed 11
# --out data/platform_demo); set CHEGIRMA_PLATFORM_DATA=data/platform for the full 150-shop world (needs ~3 GB RAM)
PLATFORM_DATA_DIR = Path(_os.environ.get("CHEGIRMA_PLATFORM_DATA", DATA_DIR / "platform_demo"))
# company colour rating: confirmed violations per 100 promotions over the last 12 months
RATING_WINDOW_DAYS = 365
RATING_MIN_PROMOS = 5                       # fewer promotions -> "grey" (not enough data)
RATING_RATE_BANDS = [(2.0, "green"), (8.0, "yellow"), (float("inf"), "red")]     # rate per 100 promotions
RATING_COUNT_BANDS = [(5, "green"), (9, "yellow"), (float("inf"), "red")]      # draft rule by plain count
REPEAT_WINDOW_DAYS = 365                    # 2+ confirmed cases in this window = repeat offender
PRIORITY_BANDS = [(70, "high"), (40, "medium"), (0, "low")]                     # queue score -> priority
PREREGISTER_DAYS_AHEAD = 10                 # promotions are reported to the tax authority 10 days ahead
CASE_STATUSES = ("detected", "rejected", "warning_sent", "responded", "corrected", "escalated", "closed", "records_requested")
