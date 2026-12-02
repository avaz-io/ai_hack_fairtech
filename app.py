"""Step 7: web API (FastAPI) for the Committee, the businesses and customers.

  uvicorn app:app --reload          # demo data in data/ -> http://127.0.0.1:8000 (interactive API docs: /docs)
  python app.py [data_dir] [port]   # the same, e.g. python app.py data/test
  python test_app.py                # every endpoint through FastAPI's TestClient, with sample JSON

Loaded once at startup: the data, the local models (models/, optional), the analysis (engine.analyze), the trust
scores and the alerts (alerts.build refreshes <data_dir>/alerts.json and keeps every alert someone acted on). The
alerts file is re-read when it changes on disk (e.g. after python alerts.py send ...). Without data every /api call
answers 503 with what to run.

Demo login, NOT authentication: role "committee", or role "business" with its STIR, as headers (X-Role, X-Stir) or
query parameters (?role=committee, ?role=business&stir=917954603). Texts from i18n.py: ?lang=uz|ru|en (default uz).

Committee  GET  /api/overview                totals, flagged share, alerts by status, trust levels
           GET  /api/businesses              ranking by trust score
           GET  /api/business/{stir}         trust score, what lowered it, its promotions and alerts
           GET  /api/alerts                  filters status, level, business, kind (comma-separated values)
           POST /api/alerts/{id}/send | /close | /escalate      body {"note": "..."} for close / escalate
           GET  /api/promotions              filters level, business, category, q; riskiest (final score) first
           GET  /api/promotion/{id}          flags with evidence, scores, chart series
           GET  /api/chain/{mxik}            e-invoice chain manufacturer -> wholesaler -> retailer, markups
           GET  /api/models                  metrics from models/report.md (simulated data)
           GET  /api/export.csv              ?what=alerts (same filters as /api/alerts) | promotions; UTF-8 BOM;
                                             ?sep=, (default) | ; | tab
Business   GET  /api/me, GET /api/me/alerts, POST /api/me/alerts/{id}/respond      body {"text": "..."}
Customer   GET  /api/receipt/{receipt_id}    verdict for the discounts on a receipt (no login)
Page       GET  /api/ui                      the page's texts (i18n ui.*), demo logins, receipt examples (no login)
           GET  /                            static/index.html

Receipt ids: receipts.csv has one row per shop x product x day (daily totals), so a demo receipt id is
R-<seller STIR>-<yyyymmdd>-<MXIK> (e.g. R-917954603-20261013-99973006443474239) and every receipt for that product
on that day gets the same verdict. A customer sees only the signs that come from receipt prices: purchase costs
from e-invoices (tax documents) and the model's numbers stay with the Committee. A business sees its purchase-cost
signs but never the model-only ones (above_fair_price) or the model's probability.
Results are signs of a violation, never proof. Demo businesses are fictional.
"""
from __future__ import annotations

import html
import logging
import math
import re
import sys
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

import alerts as A
import config as C
import i18n
import ml
from engine import DAY, Market, analyze, build_chain, load

log = logging.getLogger("uvicorn.error")

DATA_FILES = (C.RECEIPTS_CSV.name, C.EINVOICES_CSV.name, C.PRODUCTS_CSV.name, C.BUSINESSES_CSV.name)
RISK_LEVELS = ("critical", "serious", "warning", "ok")
SIGNS = RISK_LEVELS[:3]
API_ACTION = {"send_to_business": "send", "respond": "respond", "close": "close", "escalate": "escalate"}
ALERT_ERROR_STATUS = {"unknown_id": 404, "bad_status": 409, "deadline_not_passed": 409, "committee_only": 409,
                      "empty_response": 422}
RECEIPT_ID = re.compile(r"R-(\d+)-(\d{8})-(\d+)", re.IGNORECASE)
# flags a customer may see: they come from receipt prices. impossible_markup / above_fair_price use purchase costs
# from e-invoices (tax documents) and the model, so their details are for the Committee only
PUBLIC_FLAGS = ("old_above_min30", "old_never_charged", "pump", "endless", "label_gap", "no_saving")
# model-only signs and numbers: the Committee's, never shown to the business (purchase-cost signs are)
MODEL_FLAGS = ("above_fair_price",)
MODEL_KEYS = ("model_p",)
META_KEYS = ("trained", "trained_on", "clf_config", "clear_p", "soft_max_excess", "fair_threshold")
TEXT_MAX = 4000


# ---------------------------------------------------------------- small helpers
class ApiError(Exception):
    """An error answer: HTTP status + the i18n text "api.error.<code>" in the request's language (+ extra fields)."""

    def __init__(self, status: int, code: str, extra: dict | None = None, **params):
        super().__init__(code)
        self.status, self.code, self.extra, self.params = status, code, extra or {}, params

    def message(self, lang: str = i18n.DEFAULT_LANG) -> str:
        return i18n.t(f"api.error.{self.code}", lang, **self.params)


def jsonable(v):
    """JSON-safe copy: numpy -> Python, NaN/NaT/NA -> None, dates -> ISO (a midnight Timestamp -> its date)."""
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set, np.ndarray, pd.Index, pd.Series)):
        return [jsonable(x) for x in v]
    if v is None or v is pd.NaT or v is pd.NA:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, np.datetime64):
        v = pd.Timestamp(v)
    if isinstance(v, pd.Timestamp):
        return v.date().isoformat() if v == v.normalize() else v.isoformat()
    if isinstance(v, (date, datetime)):
        return v.isoformat()
    return v


def _nan(v) -> bool:
    return v is None or v is pd.NA or v is pd.NaT or (isinstance(v, (float, np.floating)) and math.isnan(v))


def _int(v):
    return None if _nan(v) else int(round(float(v)))


def _num(v):
    """For CSV: whole floats as ints (200000.0 -> 200000), NaN -> empty."""
    if _nan(v):
        return None
    return int(v) if isinstance(v, (float, np.floating)) and float(v).is_integer() else v


def _s(v) -> str:
    return "" if _nan(v) else str(v)


def t(key: str, lang: str, **values) -> str:
    return i18n.t(key, lang, **values)


def rel(p: Path) -> str:
    """A path as shown to users: relative to the project when inside it."""
    try:
        return Path(p).resolve().relative_to(C.BASE_DIR).as_posix()
    except ValueError:
        return str(p)


def make_receipt_id(stir: str, day, mxik: str) -> str:
    return f"R-{stir}-{pd.Timestamp(day):%Y%m%d}-{mxik}"


def kinds_of(p: dict) -> list[str]:
    return [k for k in _s(p.get("flag_kinds")).split(",") if k]


def is_counted(p: dict) -> bool:
    """Lowers its business's trust score (as trust.counted_mask): signs of a violation and, by default, a rule fired."""
    return p["level"] != "ok" and (bool(kinds_of(p)) or not C.TRUST_NEEDS_RULE_FLAG)


def counts(values, order, label, name: str) -> list[dict]:
    """[{name: key, "label": ..., "count": n}] in a fixed order (keys outside it are appended)."""
    s = pd.Series(list(values), dtype=object).value_counts()
    keys = list(order) + [k for k in s.index if k not in order]
    return [{name: k, "label": label(k), "count": int(s.get(k, 0))} for k in keys]


def band_of(score) -> tuple[int, str] | None:
    """The Committee's trust threshold band (C.TRUST_THRESHOLDS) the score is in, most severe first."""
    if _nan(score):
        return None
    return next(((thr, name) for thr, name in C.TRUST_THRESHOLDS if score < thr), None)


def decay_text(lang: str) -> str:
    return t("trust.decay", lang, full=str(C.TRUST_DECAY_FULL_DAYS), end=str(C.TRUST_DECAY_END_DAYS),
             min_pct=f"{C.TRUST_DECAY_MIN_WEIGHT * 100:.0f}")


# ---------------------------------------------------------------- state (loaded once)
class State:
    """Everything the API serves. load() runs once (at startup); alerts are re-read when their file changes."""

    def __init__(self, data_dir=None, alerts_path=None):
        self.data_dir = Path(data_dir) if data_dir else C.DATA_DIR
        self.alerts_path = Path(alerts_path) if alerts_path else A.alerts_path(self.data_dir)
        self.report_path = ml.MODELS_DIR / "report.md"
        self.lock = threading.RLock()
        self.loaded, self.error = False, None
        self._doc, self._mtime = {"alerts": []}, None

    def load(self) -> None:
        with self.lock:
            if self.loaded:
                return
            self.loaded = True
            missing = [n for n in DATA_FILES if not (self.data_dir / n).is_file()]
            if missing:
                self.error = ApiError(503, "data_missing", dir=rel(self.data_dir), files=", ".join(missing))
            else:
                try:
                    self._load()
                except Exception as e:  # noqa: BLE001 - reported to every API caller as data_error
                    log.exception("Chegirma Detektor: loading %s failed", self.data_dir)
                    self.error = ApiError(503, "data_error", dir=rel(self.data_dir), error=f"{type(e).__name__}: {e}")
            if self.error:
                log.error("Chegirma Detektor: %s", self.error.message("en"))

    def _load(self) -> None:
        data = load(self.data_dir)
        self.models = ml.load_models()                      # None -> rules only
        res = analyze(data, models=self.models)
        doc, stats, tr = A.build(self.data_dir, self.alerts_path, data=data, res=res)
        self.data, self.res, self.tr = data, res, tr
        self.as_of = data["receipts"].date.max()
        self.chain = build_chain(data["receipts"], data["einvoices"], data["products"])
        self.market = Market(self.chain)
        b, einv = data["businesses"], data["einvoices"]
        self.biz = {r["stir"]: r for r in b.drop_duplicates("stir").to_dict("records")}
        self.products = {r["mxik"]: r for r in data["products"].drop_duplicates("mxik").to_dict("records")}
        self.trust = {r["stir"]: r for r in tr.to_dict("records")}
        self.promos = {r["promotion_id"]: r for r in res.to_dict("records")}
        self.pair_promos: dict[tuple, list[dict]] = {}
        for p in sorted(self.promos.values(), key=lambda x: x["start"]):
            self.pair_promos.setdefault((p["retailer_stir"], p["mxik"]), []).append(p)
        self.pairs = {k: g.reset_index(drop=True) for k, g in self.chain.groupby(["retailer_stir", "mxik"])}
        self.inv_pairs = {k: g.sort_values("date") for k, g in einv.groupby(["buyer_stir", "mxik"])}
        self.invoices = einv.set_index("invoice_id", drop=False)
        self.simulated = bool(len(b)) and bool(b.name.astype(str).str.endswith("(demo)").all())
        m = self.models or {}
        self.clear_p = C.MODEL_CLEAR_P if m.get("clear_p") is None else m["clear_p"]
        self.soft_max_excess = m.get("soft_max_excess")
        self.examples = self._receipt_examples()
        self._set_doc(doc)
        log.info("Chegirma Detektor: %s as of %s: %d businesses, %d promotions, %d alerts (%s); models: %s",
                 rel(self.data_dir), self.as_of.date(), len(b), len(res), len(doc["alerts"]),
                 ", ".join(f"{k} {v}" for k, v in stats.items()), "yes" if self.models else "no (rules only)")

    def _receipt_examples(self) -> list[str]:
        """Receipt ids to try: the organizers' example (or the riskiest promotion), an honest one, a plain day."""
        res, ex = self.res, []
        truth = self.data_dir / C.DEMO_TRUTH_CSV.name
        if len(res) and truth.is_file():
            tt = pd.read_csv(truth, dtype=str)
            keys = set(zip(tt.retailer_stir, tt.mxik, tt.scenario))
            ex += [make_receipt_id(e.retailer_stir, e.start, e.mxik) for e in res.itertuples()
                   if (e.retailer_stir, e.mxik, "organizers_example") in keys][:1]
        if len(res) and not ex:
            ex.append(make_receipt_id(res.retailer_stir.iloc[0], res.start.iloc[0], res.mxik.iloc[0]))
        ok = res[res.level == "ok"] if len(res) else res
        checked = ok[ok.checkable_30d & ~ok.agri_exempt] if len(ok) else ok    # one the 30-day rule applies to
        ok = checked if len(checked) else ok
        if len(ok):
            ex.append(make_receipt_id(ok.retailer_stir.iloc[0], ok.start.iloc[0], ok.mxik.iloc[0]))
        plain = self.chain[~self.chain.is_promo]
        if len(plain):
            ex.append(make_receipt_id(plain.retailer_stir.iloc[0], plain.date.iloc[0], plain.mxik.iloc[0]))
        return list(dict.fromkeys(ex))

    # ---- alerts: in memory, re-read when the file changes (e.g. python alerts.py send ...)
    def _stat(self):
        try:
            return self.alerts_path.stat().st_mtime_ns
        except OSError:
            return None

    def _set_doc(self, doc: dict | None = None) -> None:
        self._mtime = self._stat()
        self._doc = doc if doc is not None else A.load_alerts(self.alerts_path)

    def doc(self) -> dict:
        if self._stat() != self._mtime:
            with self.lock:
                self._set_doc()
        return self._doc

    def act(self, fn, *args) -> dict:
        """Run an alerts.py action (status checks there) on the file, then refresh the in-memory copy."""
        with self.lock:
            a = fn(*args, path=self.alerts_path)
            self._set_doc()
        return a

    def alert_by_promotion(self) -> dict[str, dict]:
        return {a["promotion_id"]: a for a in self.doc()["alerts"] if a["kind"] in ("promotion", "review")}

    def find_alert(self, alert_id: str) -> dict | None:
        return next((a for a in self.doc()["alerts"] if a["id"] == alert_id), None)


# ---------------------------------------------------------------- dependencies: state, language, demo login
def ctx(request: Request) -> State:
    st: State = request.app.state.ctx
    st.load()                  # no-op after startup; loads lazily if the lifespan did not run
    if st.error:               # a fresh exception each time (re-raising one instance keeps growing its traceback)
        e = st.error
        raise ApiError(e.status, e.code, e.extra, **e.params)
    return st


def lang_q(lang: str = Query(i18n.DEFAULT_LANG, description="uz | ru | en")) -> str:
    return lang if lang in i18n.LANGS else i18n.DEFAULT_LANG


@dataclass
class User:
    role: str
    stir: str | None = None


def login(st: State = Depends(ctx),
          role: str | None = Query(None, description="demo login: committee | business"),
          stir_q: str | None = Query(None, alias="stir", description="the business's STIR (role=business)"),
          x_role: str | None = Header(None), x_stir: str | None = Header(None)) -> User:
    """Demo login (no real authentication): the role and STIR the caller claims."""
    r, s = (role or x_role or "").strip().lower(), (stir_q or x_stir or "").strip()
    if not r:
        raise ApiError(401, "login_required")
    if r not in ("committee", "business"):
        raise ApiError(401, "unknown_role", role=r)
    if r == "committee":
        return User("committee")
    if not s:
        raise ApiError(401, "stir_required")
    if s not in st.biz:
        raise ApiError(401, "unknown_business", stir=s)
    return User("business", s)


def committee(u: User = Depends(login)) -> User:
    if u.role != "committee":
        raise ApiError(403, "committee_required")
    return u


def business(u: User = Depends(login)) -> User:
    if u.role != "business":
        raise ApiError(403, "business_required")
    return u


@dataclass
class AlertFilter:
    status: set | None = None
    level: set | None = None
    kind: set | None = None
    business: str | None = None

    def __call__(self, a: dict) -> bool:
        if self.status and a["status"] not in self.status:
            return False
        if self.kind and a["kind"] not in self.kind:
            return False
        if self.level and (a.get("level") or a.get("band")) not in self.level:
            return False
        if self.business:
            b = a["business"]
            return b["stir"] == self.business if self.business.isdigit() else self.business.lower() in b["name"].lower()
        return True

    def given(self) -> dict:
        return {k: sorted(v) if isinstance(v, set) else v for k, v in vars(self).items() if v}


def alert_filter(status: str | None = Query(None, description="new, sent_to_business, business_responded, closed, "
                                                                  "escalated (comma-separated)"),
                 level: str | None = Query(None, description="risk level (critical, serious, warning) or trust band "
                                                                "(serious_case, inspection, warning)"),
                 business: str | None = Query(None, description="STIR, or part of the business name"),
                 kind: str | None = Query(None, description="promotion, review, trust")) -> AlertFilter:
    def split(v):
        return {x.strip() for x in v.split(",") if x.strip()} if v else None
    return AlertFilter(split(status), split(level), split(kind), (business or "").strip() or None)


def visible_to(stir: str):
    """What a business sees: its own promotion alerts once the Committee has sent them."""
    return lambda a: a["kind"] == "promotion" and a["business"]["stir"] == stir and a["status"] != "new"


# ---------------------------------------------------------------- views
def node(st: State, stir: str, lang: str) -> dict:
    b = st.biz.get(stir) or {}
    role = _s(b.get("role"))
    return {"stir": stir, "name": _s(b.get("name")), "role": role,
            "role_label": t(f"role.{role}", lang) if role in i18n.BUSINESS_ROLES else "", "region": _s(b.get("region"))}


def business_view(st: State, stir: str, lang: str, for_business: bool = False) -> dict:
    r = st.trust.get(stir, {})
    level = r.get("trust_level") or "not_assessed"
    v = {**node(st, stir, lang), "trust_score": _int(r.get("trust_score")),
         "trust_no_decay": _int(r.get("trust_no_decay")), "trust_level": level,
         "trust_level_label": t(f"trust.{level}", lang), "promotions": int(r.get("promotions", 0)),
         "violations": int(r.get("counted", 0)), **{lv: int(r.get(lv, 0)) for lv in SIGNS},
         "worst_score": int(r.get("worst_score", 0))}
    if not for_business:       # model-only suspicions and the Committee's thresholds stay with the Committee
        band = band_of(v["trust_score"])
        v.update(model_only=int(r.get("model_only", 0)), band=band[1] if band else None,
                 band_text=t(f"threshold.{band[1]}", lang, score=v["trust_score"], threshold=band[0]) if band else None)
    return v


def trust_explanation(st: State, stir: str, lang: str, for_business: bool = False) -> dict:
    row = dict(st.trust.get(stir, {}))
    if for_business:
        row["model_only"] = 0
    head, detail = i18n.explain_trust(row, lang)
    return {"headline": head, "detail": detail, "method": t("trust.method", lang), "decay": decay_text(lang)}


def alert_ref(a: dict | None, lang: str) -> dict | None:
    if a is None:
        return None
    return {"id": a["id"], "kind": a["kind"], "status": a["status"],
            "status_label": t(f"alert.status.{a['status']}", lang)}


def lowered_by(st: State, stir: str, lang: str, visible=None) -> list[dict]:
    """What lowered the trust score (trust.counted_promotions), largest effect first; visible = a business's filter."""
    by_pid = st.alert_by_promotion()
    out = []
    for x in st.trust.get(stir, {}).get("counted_promotions", []):
        a = by_pid.get(x["promotion_id"])
        if a is not None and visible is not None and not visible(a):
            a = None
        kinds = [k for k in x["flag_kinds"].split(",") if k and (visible is None or k not in MODEL_FLAGS)]
        out.append({**x, "flag_kinds": kinds, "flag_titles": [t(f"flag.{k}.title", lang) for k in kinds],
                    "level_label": i18n.level_text(x["level"], lang), "alert": alert_ref(a, lang)})
    return out


def flag_view(f: dict, lang: str, public: bool = False) -> dict:
    title, detail = i18n.explain_flag(f, lang)
    if not public:
        return {**f, "title": title, "detail": detail}
    if f["kind"] == "pump":                 # without the purchase-cost change (e-invoices)
        detail = t("flag.pump.detail_public", lang, **f.get("numbers", {}))
    return {"kind": f["kind"], "title": title, "detail": detail}


def alert_view(st: State, a: dict, lang: str, by: str = "committee") -> dict:
    """An alert with its texts in lang, response deadline and the actions allowed now (for by's buttons)."""
    hidden = ("committee_note", "audience", "key", *MODEL_KEYS) if by == "business" else ()
    v = {k: x for k, x in a.items() if k not in hidden}
    v["kind_label"] = t(f"alert.kind.{a['kind']}", lang)
    v["status_label"] = t(f"alert.status.{a['status']}", lang)
    if a.get("level"):
        v["level_label"] = i18n.level_text(a["level"], lang)
    if a.get("flags") is not None:
        v["flags"] = [flag_view(f, lang) for f in a["flags"] if by != "business" or f["kind"] not in MODEL_FLAGS]
    if a["kind"] == "trust":
        v["message"] = t(f"threshold.{a['band']}", lang, score=a["trust_score"], threshold=a["threshold"])
        v["trust_level_label"] = t(f"trust.{a['trust_level']}", lang)
    elif a["kind"] == "review":
        p = a.get("model_p")
        v["message"] = t("alert.review", lang, p="-" if p is None else f"{p:.0%}")
    due = A.response_due(a) if a["status"] == "sent_to_business" else None
    passed = A.deadline_passed(a)
    v["response_due"] = due.isoformat() if due else a.get("response_due")
    v["deadline_passed"] = passed
    v["deadline_text"] = (t("alert.deadline_passed" if passed else "alert.response_due", lang, due=due.isoformat())
                          if due else None)
    v["actions"] = [{"action": API_ACTION[x], "label": t(f"alert.action.{API_ACTION[x]}", lang)}
                    for x in A.allowed_actions(a, by=by)]
    if by == "business":      # the Committee's own notes are not shown to the business
        v["history"] = [{k: x for k, x in h.items() if not (k == "text" and h.get("by") == "committee")}
                        for h in a.get("history", [])]
    return v


def promo_summary(p: dict, lang: str, by_pid: dict) -> dict:
    kinds = kinds_of(p)
    counted = is_counted(p)
    return {k: p[k] for k in ("promotion_id", "retailer_stir", "retailer_name", "mxik", "product_name", "category",
                              "start", "end", "days", "old_price", "sale_price", "label", "stated_pct",
                              "real_pct_vs_old", "min30", "real_pct_vs_min30", "rule_score", "model_p", "confidence",
                              "unusual", "score", "level")} | {
        "level_label": i18n.level_text(p["level"], lang), "flag_kinds": kinds,
        "flag_titles": [t(f"flag.{k}.title", lang) for k in kinds], "counted": counted,
        "model_only": p["level"] != "ok" and not counted, "alert": alert_ref(by_pid.get(p["promotion_id"]), lang)}


def damped(st: State, p: dict) -> bool:
    """The model reduced the rule points (ml.combine): only soft flags fired and the model is clearly negative."""
    mp = p.get("model_p")
    return (not _nan(mp) and bool(p["flags"]) and mp < st.clear_p
            and all(ml.is_soft(f, st.soft_max_excess) for f in p["flags"]))


def min30_date(st: State, p: dict):
    """Day of the lowest price in the 30 days before the promotion (as in engine.analyze)."""
    g, start = st.pairs[(p["retailer_stir"], p["mxik"])], pd.Timestamp(p["start"])
    w = g[(g.date < start) & (g.date >= start - C.WINDOW_DAYS * DAY)]
    return w.loc[w.price_paid.idxmin(), "date"] if len(w) else None


def evidence(st: State, p: dict, lang: str) -> dict:
    """The receipt days and e-invoices the flags point to, with their numbers."""
    r, m = p["retailer_stir"], p["mxik"]
    days = sorted({d for f in p["flags"] for d in f["evidence"]["receipt_dates"]})
    ids = list(dict.fromkeys(i for f in p["flags"] for i in f["evidence"]["einvoice_ids"]))
    g = st.pairs[(r, m)].set_index("date")
    receipts = []
    for d in days:
        if pd.Timestamp(d) in g.index:
            x = g.loc[pd.Timestamp(d)]
            receipts.append({"date": d, "receipt_id": make_receipt_id(r, d, m), "price_paid": x.price_paid,
                             "old_price_shown": x.old_price_shown, "discount_label": x.discount_label,
                             "receipts_count": x.receipts_count, "quantity": x.quantity})
    invoices = []
    for i in ids:
        if i in st.invoices.index:
            x = st.invoices.loc[i]
            invoices.append({"invoice_id": i, "date": x.date, "seller": node(st, x.seller_stir, lang),
                             "buyer": node(st, x.buyer_stir, lang), "quantity": x.quantity,
                             "unit_price": x.unit_price, "vat_rate": x.vat_rate, "total_with_vat": x.total_with_vat})
    return {"receipts": receipts, "einvoices": invoices}


def chart(st: State, p: dict, lang: str) -> dict:
    """Daily series around a promotion for an SVG chart: values aligned with dates, null = no value that day."""
    r, m = p["retailer_stir"], p["mxik"]
    start, end = pd.Timestamp(p["start"]), pd.Timestamp(p["end"])
    first, last = st.market.dates[0], st.market.dates[-1]
    dates = pd.date_range(max(first, start - C.NEVER_CHARGED_DAYS * DAY), min(last, end + C.WINDOW_DAYS * DAY))
    g = st.pairs[(r, m)].set_index("date")
    own = g.price_paid.reindex(dates)
    old = g.old_price_shown.where(g.is_promo).reindex(dates)
    i0 = st.market.idx(dates[0])
    market = pd.Series(st.market.others(m, r)[i0:i0 + len(dates)], index=dates)
    inv = st.inv_pairs.get((r, m))
    cost = (inv.groupby("date").unit_price.last().reindex(dates, method="ffill") if inv is not None
            else pd.Series(np.nan, index=dates))
    # lowest price paid in the 30 days before each day; on promotion days frozen at its value at the promotion start
    min30 = g.price_paid.reindex(pd.date_range(first, last)).rolling(C.WINDOW_DAYS, min_periods=1).min().shift(1)
    for e in st.pair_promos.get((r, m), []):
        min30.loc[pd.Timestamp(e["start"]):pd.Timestamp(e["end"])] = e["min30"]
    min30 = min30.reindex(dates)

    def series(key: str, s: pd.Series) -> dict:
        return {"key": key, "label": t(f"series.{key}", lang),
                "values": [None if _nan(v) else int(round(float(v))) for v in s]}

    return {"dates": [d.date().isoformat() for d in dates], "currency": "so'm",
            "promotion": {k: p[k] for k in ("start", "end", "old_price", "sale_price", "min30")},
            "series": [series("own_price", own), series("old_price", old), series("market_median", market),
                       series("purchase_cost", cost), series("min30", min30)],
            "notes": {"min30": t("series.min30.note", lang)}}


def promotion_detail(st: State, p: dict, lang: str) -> dict:
    by_pid = st.alert_by_promotion()
    mp, conf = p["model_p"], p["confidence"]
    notes = []
    if p["agri_exempt"]:
        notes.append(t("agri_exempt", lang))
    elif not p["checkable_30d"]:
        notes.append(t("insufficient_history", lang, days=p["coverage_days"]))
    if damped(st, p):
        notes.append(t("damped", lang))
    return promo_summary(p, lang, by_pid) | {
        "sale_days": p["sale_days"], "coverage_days": p["coverage_days"], "checkable_30d": p["checkable_30d"],
        "agri_exempt": p["agri_exempt"], "fair_price": p["fair_price"],
        "flags": [flag_view(f, lang) for f in p["flags"]],
        "rule_score": p["rule_score"], "rule_level": p["rule_level"],
        "rule_level_label": i18n.level_text(p["rule_level"], lang),
        "model": {"available": not _nan(mp), "p": mp, "confidence": conf,
                  "confidence_label": t(f"confidence.{conf}", lang) if isinstance(conf, str) else None,
                  "text": i18n.model_confidence_text(None if _nan(mp) else mp, conf if isinstance(conf, str) else None,
                                                     lang),
                  "unusual": bool(p["unusual"]), "unusual_text": t("unusual", lang) if p["unusual"] else None,
                  "anomaly_score": p["anomaly_score"]},
        "final_score": p["score"], "risk_text": t("risk_score", lang, score=p["score"]), "notes": notes,
        "receipt_example": make_receipt_id(p["retailer_stir"], p["start"], p["mxik"]),
        "evidence": evidence(st, p, lang), "chart": chart(st, p, lang),
        "legal_basis": t("legal_basis", lang), "disclaimer": t("disclaimer", lang)}


def chain_view(st: State, mxik: str, lang: str) -> dict:
    """Who sold the product to whom (e-invoices), at what prices and markups, down to the shops' own prices."""
    einv = st.data["einvoices"]
    inv = einv[einv.mxik == mxik].sort_values(["date", "invoice_id"])
    prod = st.products.get(mxik)
    if prod is None and inv.empty:
        raise ApiError(404, "unknown_product", mxik=mxik)
    # every sale vs the seller's own latest purchase price of this product on or before that day
    buys = (inv[["date", "buyer_stir", "unit_price"]]
            .rename(columns={"date": "cost_date", "buyer_stir": "seller_stir", "unit_price": "seller_cost"}))
    x = pd.merge_asof(inv, buys, left_on="date", right_on="cost_date", by="seller_stir", direction="backward")
    x["markup_pct"] = (x.unit_price / x.seller_cost - 1) * 100
    links = []
    for (s, b), g in x.groupby(["seller_stir", "buyer_stir"], sort=False):
        mk = g.markup_pct.dropna()
        links.append({"seller": node(st, s, lang), "buyer": node(st, b, lang), "invoices": len(g),
                      "quantity": int(g.quantity.sum()), "first_date": g.date.min(), "last_date": g.date.max(),
                      "unit_price": {"median": float(g.unit_price.median()), "min": g.unit_price.min(),
                                     "max": g.unit_price.max(), "last": g.unit_price.iloc[-1]},
                      "seller_markup_pct": round(float(mk.median()), 1) if len(mk) else None,
                      "last_invoices": g.invoice_id.tail(3).tolist()})
    order = {r: i for i, r in enumerate(i18n.BUSINESS_ROLES)}
    links.sort(key=lambda link: (order.get(link["seller"]["role"], 9), link["seller"]["name"], link["buyer"]["name"]))
    retail = []
    for r, g in st.chain[st.chain.mxik == mxik].groupby("retailer_stir"):
        reg, mk = g[~g.is_promo], g.loc[~g.is_promo, "markup"].dropna()
        cost = g.cost.dropna()
        retail.append({"retailer": node(st, r, lang), "receipt_days": len(g), "promo_days": int(g.is_promo.sum()),
                       "regular_price": float(reg.price_paid.median()) if len(reg) else None,
                       "last_price": g.price_paid.iloc[-1], "purchase_cost": cost.iloc[-1] if len(cost) else None,
                       "markup_pct": round((float(mk.median()) - 1) * 100, 1) if len(mk) else None,
                       "promotions": [{"promotion_id": e["promotion_id"], "start": e["start"], "end": e["end"],
                                       "label": e["label"], "old_price": e["old_price"], "sale_price": e["sale_price"],
                                       "score": e["score"], "level": e["level"],
                                       "level_label": i18n.level_text(e["level"], lang)}
                                      for e in st.pair_promos.get((r, mxik), [])]})
    # paths manufacturer -> wholesaler -> retailer: each step's selling price and its markup on its own purchases
    link_of = {(lk["seller"]["stir"], lk["buyer"]["stir"]): lk for lk in links}
    sellers: dict[str, list[str]] = {}
    for s, b in link_of:
        sellers.setdefault(b, []).append(s)
    paths = []
    for rv in retail:
        r = rv["retailer"]["stir"]
        for w in sellers.get(r, []):
            for top in sellers.get(w, []) or [None]:
                steps = [] if top is None else [{**node(st, top, lang), "price": link_of[top, w]["unit_price"]["median"],
                                                 "markup_pct": None}]
                steps += [{**node(st, w, lang), "price": link_of[w, r]["unit_price"]["median"],
                           "markup_pct": link_of[w, r]["seller_markup_pct"]},
                          {**node(st, r, lang), "price": rv["regular_price"], "markup_pct": rv["markup_pct"]}]
                paths.append({"steps": steps})
    stirs = dict.fromkeys([*x.seller_stir, *x.buyer_stir, *(rv["retailer"]["stir"] for rv in retail)])
    levels = [{"role": role, "role_label": t(f"role.{role}", lang),
               "businesses": [node(st, s, lang) for s in stirs if _s((st.biz.get(s) or {}).get("role")) == role]}
              for role in i18n.BUSINESS_ROLES]
    prod = prod or {}
    return {"mxik": mxik, "product": _s(prod.get("name")), "category": _s(prod.get("category")),
            "unit": _s(prod.get("unit")), "vat_rate": C.VAT_RATE,
            "note": t("chain.note", lang, vat=f"{C.VAT_RATE * 100:.0f}"),
            "levels": [lv for lv in levels if lv["businesses"]], "links": links, "retail": retail, "paths": paths}


def receipt_line(st: State, row, lang: str) -> dict:
    """Verdict for one product on a receipt (a day row of the engine's chain)."""
    r, m, day = row.retailer_stir, row.mxik, row.date
    prod = st.products.get(m) or {}
    line = {"mxik": m, "product": _s(prod.get("name")), "unit": _s(prod.get("unit")), "price_paid": row.price_paid}
    if not row.is_promo:
        return {**line, "verdict": "no_discount", "verdict_label": t("receipt.verdict.no_discount", lang)}
    old, paid = float(row.old_price_shown), float(row.price_paid)
    label = _s(row.discount_label).strip() or f"-{(old - paid) / old * 100:.0f}%"
    stated = t("receipt.stated", lang, old_price=old, price_paid=paid, label=label)
    p = next((e for e in st.pair_promos.get((r, m), [])
              if pd.Timestamp(e["start"]) <= day <= pd.Timestamp(e["end"])), None)
    if p is None:              # cannot happen: every promo day belongs to one engine episode
        return {**line, "old_price_shown": old, "discount_label": label, "stated_text": stated, "headline": stated,
                "verdict": "ok", "verdict_label": t("receipt.verdict.ok", lang), "flags": []}
    counted = is_counted(p)
    out = {**line, "old_price_shown": old, "discount_amount": old - paid, "discount_label": label,
           "promotion": {"promotion_id": p["promotion_id"], "start": p["start"], "end": p["end"], "days": p["days"]},
           "stated_text": stated}
    min30 = p["min30"]
    if p["agri_exempt"]:
        out["note"] = t("agri_exempt", lang)
    elif not p["checkable_30d"] or _nan(min30):
        out["note"] = t("insufficient_history", lang, days=p["coverage_days"])
    else:
        real = (min30 - paid) / min30 * 100
        real_s = f"-{real:.0f}%" if round(real) > 0 else "0%"
        d30 = jsonable(min30_date(st, p))
        out.update(min30=min30, min30_date=d30, real_pct=round(real, 1),
                   headline=t("receipt.headline", lang, stated=label, real=real_s),
                   real_text=t("receipt.real", lang, min30=min30, min30_date=d30, real=real_s))
    out.setdefault("headline", out["stated_text"])
    verdict = p["level"] if counted else "ok"
    flags = [f for f in p["flags"] if f["kind"] in PUBLIC_FLAGS] if counted else []
    out.update(verdict=verdict, verdict_label=verdict_label(verdict, lang),
               flags=[flag_view(f, lang, public=True) for f in flags],
               restricted_note=t("receipt.restricted_signs", lang) if counted and len(flags) < len(p["flags"]) else None)
    return out


def verdict_label(v: str, lang: str) -> str:
    if v in SIGNS:
        return t("receipt.verdict.signs", lang, level=i18n.level_text(v, lang))
    return t(f"receipt.verdict.{v}", lang)


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _plain(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("**", "").replace("`", "")).strip()


def _value(s: str):
    s = _plain(s)
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+\.\d+", s):
        return float(s)
    return s


def md_tables(md: str) -> list[dict]:
    """Every markdown table with the heading it is under: [{"heading": ..., "rows": [{column: value}]}]."""
    tables, heading, block = [], "", []

    def flush():
        if len(block) >= 3 and set(block[1].replace("|", "").strip()) <= set("-: "):
            cols = [re.sub(r"[^a-z0-9]+", "_", _plain(c).lower()).strip("_") or "method" for c in _cells(block[0])]
            tables.append({"heading": heading, "rows": [dict(zip(cols, map(_value, _cells(b)))) for b in block[2:]]})
        block.clear()

    for line in [*md.splitlines(), ""]:
        s = line.strip()
        if s.startswith("|"):
            block.append(s)
            continue
        flush()
        if s.startswith("#"):
            heading = s.lstrip("#").strip()
    return tables


def method_key(name: str) -> str | None:
    n = name.lower()
    for prefix, key in (("rules only", "rules"), ("rules +", "rules_fair"), ("rules (incl", "rules_fair"),
                        ("model only", "model"), ("combined, simple", "combined_max"), ("combined", "combined")):
        if n.startswith(prefix):
            return key
    return None


def models_view(st: State, lang: str) -> dict:
    if not st.report_path.is_file():
        raise ApiError(404, "no_models")
    md = st.report_path.read_text(encoding="utf-8")
    tables = md_tables(md)
    test = [x for x in tables if "rules vs model vs combined" in x["heading"].lower()]
    demo = [x for x in tables if "demo set" in x["heading"].lower()]
    picked = list(zip(("test", "test_clean"), test)) + ([("demo", demo[0])] if demo else [])

    def row(x: dict) -> dict:
        name = str(x.get("method", ""))
        key = method_key(name)
        return {"method": key or name, "name": name, "label": t(f"models.method.{key}", lang) if key else name,
                "used": key == "combined", **{k: v for k, v in x.items() if k != "method"}}

    generated = re.search(r"Generated by .*? on (\d{4}-\d{2}-\d{2})", md)
    return {"note": t("models.simulated", lang), "disclaimer": t("disclaimer", lang), "source": rel(st.report_path),
            "generated": generated[1] if generated else None, "models_loaded": st.models is not None,
            "meta": {k: (st.models or {}).get(k) for k in META_KEYS},
            "comparison": [{"set": k, "label": t(f"models.set.{k}", lang), "heading": x["heading"],
                            "rows": [row(r) for r in x["rows"]]} for k, x in picked]}


ALERT_CSV = ["id", "kind", "kind_label", "status", "status_label", "business_stir", "business_name", "promotion_id",
             "product", "mxik", "start", "end", "old_price", "sale_price", "label", "level", "level_label",
             "rule_score", "model_p", "final_score", "trust_score", "flags", "flag_titles", "message", "response_due",
             "deadline_passed", "business_response", "committee_note", "created_at", "updated_at"]
PROMO_CSV = ["promotion_id", "retailer_stir", "retailer_name", "mxik", "product_name", "category", "start", "end",
             "days", "old_price", "sale_price", "label", "stated_pct", "real_pct_vs_old", "min30", "real_pct_vs_min30",
             "rule_score", "model_p", "confidence", "unusual", "score", "level", "level_label", "counted", "model_only",
             "flags", "flag_titles", "alert_id", "alert_status"]


def alert_csv_row(st: State, a: dict, lang: str) -> dict:
    v, p = alert_view(st, a, lang), a.get("promotion") or {}
    flags = v.get("flags", [])
    return {**{k: a.get(k) for k in ("id", "kind", "status", "promotion_id", "product", "mxik", "rule_score",
                                     "model_p", "final_score", "trust_score", "business_response", "committee_note",
                                     "created_at", "updated_at")},
            **{k: p.get(k) for k in ("start", "end", "old_price", "sale_price", "label")},
            **{k: v.get(k) for k in ("kind_label", "status_label", "level_label", "message", "response_due",
                                     "deadline_passed")},
            "business_stir": a["business"]["stir"], "business_name": a["business"]["name"],
            "level": a.get("level") or a.get("band"), "flags": "; ".join(f["kind"] for f in flags),
            "flag_titles": "; ".join(f["title"] for f in flags)}


def promo_csv_row(p: dict, lang: str, by_pid: dict) -> dict:
    v = promo_summary(p, lang, by_pid)
    return {**v, "flags": "; ".join(v["flag_kinds"]), "flag_titles": "; ".join(v["flag_titles"]),
            "alert_id": (v["alert"] or {}).get("id"), "alert_status": (v["alert"] or {}).get("status")}


def csv_response(rows: list[dict], columns: list[str], filename: str, sep: str = ",") -> Response:
    """UTF-8 with BOM (Excel then reads Cyrillic and o' correctly), CRLF line ends; sep ";" for Excel in uz/ru."""
    df = pd.DataFrame([{k: _num(r.get(k)) for k in columns} for r in rows], columns=columns, dtype=object)
    body = "﻿" + df.to_csv(index=False, sep=sep, lineterminator="\r\n")
    return Response(body.encode("utf-8"), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


# ---------------------------------------------------------------- routes
router = APIRouter()


class NoteIn(BaseModel):
    note: str = Field("", max_length=TEXT_MAX)


class ResponseIn(BaseModel):
    text: str = Field("", max_length=TEXT_MAX)


@router.get("/api/overview", tags=["committee"])
def overview(u: User = Depends(committee), st: State = Depends(ctx), lang: str = Depends(lang_q)):
    """Totals, flagged share, alerts by status and kind, trust levels."""
    res, rec, alerts = st.res, st.data["receipts"], st.doc()["alerts"]
    n = len(res)
    signs = (res.level != "ok") if n else pd.Series(dtype=bool)
    rule = (res.flag_kinds != "") if n else pd.Series(dtype=bool)
    sent = [a for a in alerts if a["status"] == "sent_to_business"]
    return jsonable({
        "as_of": st.as_of, "period": {"from": rec.date.min(), "to": rec.date.max()},
        "data": {"dir": rel(st.data_dir), "simulated": st.simulated,
                 "note": t("data.simulated", lang) if st.simulated else None},
        "totals": {"businesses": len(st.biz), "products": len(st.products), "receipt_days": len(rec),
                   "receipts": int(rec.receipts_count.sum()), "einvoices": len(st.data["einvoices"]),
                   "promotions": n, "flagged": int(signs.sum()), "with_rule_evidence": int((signs & rule).sum()),
                   "model_only": int((signs & ~rule).sum())},
        "flagged_share": round(float(signs.mean()), 3) if n else None,
        "levels": counts(res.level if n else [], RISK_LEVELS, lambda k: i18n.level_text(k, lang), "level"),
        "businesses_by_role": counts(st.data["businesses"].role, i18n.BUSINESS_ROLES,
                                     lambda k: t(f"role.{k}", lang), "role"),
        "trust_levels": counts(st.tr.trust_level, i18n.TRUST_LEVELS, lambda k: t(f"trust.{k}", lang), "level"),
        "alerts": {"total": len(alerts),
                   "by_status": counts((a["status"] for a in alerts), A.STATUSES,
                                       lambda k: t(f"alert.status.{k}", lang), "status"),
                   "by_kind": counts((a["kind"] for a in alerts), A.KINDS, lambda k: t(f"alert.kind.{k}", lang),
                                     "kind"),
                   "awaiting_response": len(sent), "deadline_passed": sum(A.deadline_passed(a) for a in sent)},
        "models": {"loaded": st.models is not None, **{k: (st.models or {}).get(k) for k in META_KEYS}},
        "disclaimer": t("disclaimer", lang)})


@router.get("/api/businesses", tags=["committee"])
def businesses(u: User = Depends(committee), st: State = Depends(ctx), lang: str = Depends(lang_q)):
    """All businesses, lowest trust first (not assessed = no promotions in the data, at the end)."""
    per: dict[str, list[int]] = {}
    for a in st.doc()["alerts"]:
        c = per.setdefault(a["business"]["stir"], [0, 0])
        c[0] += 1
        c[1] += a["status"] not in ("closed", "escalated")
    out, rank = [], 0
    for stir, score in zip(st.tr.stir, st.tr.trust_score):
        rank += not _nan(score)
        v = business_view(st, stir, lang)
        out.append({"rank": None if _nan(score) else rank, **v, "alerts": per.get(stir, [0, 0])[0],
                    "open_alerts": per.get(stir, [0, 0])[1]})
    return jsonable({"as_of": st.as_of, "count": len(out), "method": t("trust.method", lang),
                     "decay": decay_text(lang), "businesses": out})


@router.get("/api/business/{stir}", tags=["committee"])
def business_detail(stir: str, u: User = Depends(committee), st: State = Depends(ctx), lang: str = Depends(lang_q)):
    """Trust score, what lowered it, all promotions and alerts of one business."""
    if stir not in st.trust:
        raise ApiError(404, "unknown_business", stir=stir)
    by_pid = st.alert_by_promotion()
    promos = sorted((p for p in st.promos.values() if p["retailer_stir"] == stir),
                    key=lambda p: (-p["score"], str(p["start"])))
    return jsonable({"business": business_view(st, stir, lang), "explanation": trust_explanation(st, stir, lang),
                     "lowered_by": lowered_by(st, stir, lang),
                     "promotions": [promo_summary(p, lang, by_pid) for p in promos],
                     "alerts": [alert_view(st, a, lang) for a in st.doc()["alerts"] if a["business"]["stir"] == stir],
                     "disclaimer": t("disclaimer", lang)})


@router.get("/api/alerts", tags=["committee"])
def alerts_list(f: AlertFilter = Depends(alert_filter), u: User = Depends(committee), st: State = Depends(ctx),
                lang: str = Depends(lang_q)):
    """Alerts (file order: promotion, review, trust; by id), with filters."""
    doc = st.doc()
    items = [a for a in doc["alerts"] if f(a)]
    return jsonable({"as_of": doc.get("as_of"), "total": len(doc["alerts"]), "count": len(items),
                     "filters": f.given(), "alerts": [alert_view(st, a, lang) for a in items]})


@router.post("/api/alerts/{alert_id}/send", tags=["committee"])
def alert_send(alert_id: str, u: User = Depends(committee), st: State = Depends(ctx), lang: str = Depends(lang_q)):
    """new -> sent_to_business: the business sees the alert and has C.BUSINESS_RESPONSE_DAYS days to answer."""
    return jsonable(alert_view(st, st.act(A.send_to_business, alert_id), lang))


@router.post("/api/alerts/{alert_id}/close", tags=["committee"])
def alert_close(alert_id: str, body: NoteIn | None = None, u: User = Depends(committee), st: State = Depends(ctx),
                lang: str = Depends(lang_q)):
    """Close: a promotion alert after the business responded; a review or trust alert while new."""
    return jsonable(alert_view(st, st.act(A.close, alert_id, (body or NoteIn()).note), lang))


@router.post("/api/alerts/{alert_id}/escalate", tags=["committee"])
def alert_escalate(alert_id: str, body: NoteIn | None = None, u: User = Depends(committee), st: State = Depends(ctx),
                   lang: str = Depends(lang_q)):
    """Escalate: as close, plus a promotion alert left unanswered past its response deadline."""
    return jsonable(alert_view(st, st.act(A.escalate, alert_id, (body or NoteIn()).note), lang))


@router.get("/api/promotions", tags=["committee"])
def promotions(level: str | None = Query(None, description="critical, serious, warning, ok (comma-separated)"),
               business: str | None = Query(None, description="STIR, or part of the business name"),
               category: str | None = Query(None, description="product category (exact)"),
               q: str | None = Query(None, description="text in the product, business, MXIK or promotion id"),
               u: User = Depends(committee), st: State = Depends(ctx), lang: str = Depends(lang_q)):
    """All promotions, riskiest (final score) first, with filters."""
    levels = {x.strip() for x in (level or "").split(",") if x.strip()}
    b, cat, text = (business or "").strip(), (category or "").strip(), (q or "").strip().lower()

    def keep(p: dict) -> bool:
        if levels and p["level"] not in levels:
            return False
        if b and not (p["retailer_stir"] == b if b.isdigit() else b.lower() in _s(p["retailer_name"]).lower()):
            return False
        if cat and _s(p["category"]) != cat:
            return False
        return not text or any(text in _s(p[k]).lower()
                               for k in ("product_name", "retailer_name", "mxik", "promotion_id"))

    by_pid = st.alert_by_promotion()
    items = sorted((p for p in st.promos.values() if keep(p)), key=lambda p: (-p["score"], str(p["start"])))
    return jsonable({"total": len(st.promos), "count": len(items),
                     "filters": {k: v for k, v in (("level", sorted(levels)), ("business", b), ("category", cat),
                                                   ("q", text)) if v},
                     "categories": sorted({_s(p["category"]) for p in st.promos.values()} - {""}),
                     "promotions": [promo_summary(p, lang, by_pid) for p in items]})


@router.get("/api/promotion/{promotion_id}", tags=["committee"])
def promotion(promotion_id: str, u: User = Depends(committee), st: State = Depends(ctx), lang: str = Depends(lang_q)):
    """Flags with evidence, rule score, model p / confidence / unusual, final score, chart series."""
    p = st.promos.get(promotion_id)
    if p is None:
        raise ApiError(404, "unknown_promotion", id=promotion_id)
    return jsonable(promotion_detail(st, p, lang))


@router.get("/api/chain/{mxik}", tags=["committee"])
def chain(mxik: str, u: User = Depends(committee), st: State = Depends(ctx), lang: str = Depends(lang_q)):
    """E-invoice chain manufacturer -> wholesaler -> retailer with prices and markups, then the shops' prices."""
    return jsonable(chain_view(st, mxik, lang))


@router.get("/api/models", tags=["committee"])
def models(u: User = Depends(committee), st: State = Depends(ctx), lang: str = Depends(lang_q)):
    """Rules vs model vs combined, from models/report.md (measured on simulated data)."""
    return jsonable(models_view(st, lang))


@router.get("/api/export.csv", tags=["committee"])
def export_csv(what: str = Query("alerts", pattern="^(alerts|promotions)$"), f: AlertFilter = Depends(alert_filter),
               sep: str = Query(",", pattern="^(,|;|tab)$", description=", (default) | ; (Excel in uz/ru) | tab"),
               u: User = Depends(committee), st: State = Depends(ctx), lang: str = Depends(lang_q)):
    """alerts (with the /api/alerts filters) or promotions (all, riskiest first), as CSV in UTF-8 with BOM."""
    name, sep = f"{what}_{st.as_of:%Y-%m-%d}.csv", "\t" if sep == "tab" else sep
    if what == "alerts":
        return csv_response([alert_csv_row(st, a, lang) for a in st.doc()["alerts"] if f(a)], ALERT_CSV, name, sep)
    by_pid = st.alert_by_promotion()
    return csv_response([promo_csv_row(p, lang, by_pid) for p in st.promos.values()], PROMO_CSV, name, sep)


@router.get("/api/me", tags=["business"])
def me(u: User = Depends(business), st: State = Depends(ctx), lang: str = Depends(lang_q)):
    """The business's own trust score and what lowered it, and its alerts by status."""
    mine = [a for a in st.doc()["alerts"] if visible_to(u.stir)(a)]
    sent = [a for a in mine if a["status"] == "sent_to_business"]
    return jsonable({"business": business_view(st, u.stir, lang, for_business=True),
                     "explanation": trust_explanation(st, u.stir, lang, for_business=True),
                     "lowered_by": lowered_by(st, u.stir, lang, visible=visible_to(u.stir)),
                     "alerts": {"total": len(mine),
                                "by_status": counts((a["status"] for a in mine), A.STATUSES[1:],
                                                    lambda k: t(f"alert.status.{k}", lang), "status"),
                                "awaiting_response": len(sent),
                                "deadline_passed": sum(A.deadline_passed(a) for a in sent)},
                     "disclaimer": t("disclaimer", lang)})


@router.get("/api/me/alerts", tags=["business"])
def me_alerts(u: User = Depends(business), st: State = Depends(ctx), lang: str = Depends(lang_q)):
    """Alerts the Committee sent to this business (never review or trust alerts, never ones still new)."""
    mine = [alert_view(st, a, lang, by="business") for a in st.doc()["alerts"] if visible_to(u.stir)(a)]
    return jsonable({"count": len(mine), "alerts": mine})


@router.post("/api/me/alerts/{alert_id}/respond", tags=["business"])
def me_respond(alert_id: str, body: ResponseIn, u: User = Depends(business), st: State = Depends(ctx),
               lang: str = Depends(lang_q)):
    """The business answers an alert sent to it (sent_to_business -> business_responded)."""
    a = st.find_alert(alert_id)
    if a is None or not visible_to(u.stir)(a):
        raise A.AlertError("unknown_id", id=alert_id)       # another business's alerts do not exist for this one
    return jsonable(alert_view(st, st.act(A.respond, alert_id, body.text), lang, by="business"))


@router.get("/api/receipt/{receipt_id}", tags=["customer"])
def receipt(receipt_id: str, st: State = Depends(ctx), lang: str = Depends(lang_q)):
    """Verdict for the discounts on a receipt: stated vs real discount (30-day rule), signs, what to do."""
    m, row = RECEIPT_ID.fullmatch(receipt_id.strip()), None
    if m:
        try:
            day = pd.Timestamp(datetime.strptime(m[2], "%Y%m%d"))
        except ValueError:
            day = None
        g = st.pairs.get((m[1], m[3]))
        if g is not None and day is not None:
            hit = g[g.date == day]
            row = next(hit.itertuples(), None)
    if row is None:
        raise ApiError(404, "unknown_receipt", extra={"examples": st.examples}, id=receipt_id,
                       example=st.examples[0] if st.examples else "-")
    line = receipt_line(st, row, lang)
    signs = line["verdict"] in SIGNS
    return jsonable({"receipt_id": make_receipt_id(row.retailer_stir, row.date, row.mxik), "date": row.date,
                     "seller": {k: v for k, v in node(st, row.retailer_stir, lang).items()
                                if k in ("stir", "name", "region")},
                     "lines": [line], "verdict": line["verdict"], "verdict_label": line["verdict_label"],
                     "advice": [t(f"receipt.advice.{k}", lang) for k in i18n.RECEIPT_ADVICE] if signs else [],
                     "disclaimer": t("disclaimer", lang) if signs else None,
                     "about": t("data.simulated", lang) if st.simulated else None})


UI_TEXT_PREFIXES = ("ui.", "level.", "alert.status.", "data.simulated", "disclaimer")


@router.get("/api/ui", tags=["page"])
def ui(request: Request, lang: str = Depends(lang_q)):
    """What static/index.html needs before a login: its texts, demo logins, receipt examples, demo-data flag."""
    st: State = request.app.state.ctx
    st.load()
    out = {"lang": lang, "langs": list(i18n.LANGS),       # templates: the page fills in {n}, {from}...
           "texts": {k: v.get(lang) or v["en"] for k, v in i18n.TEXTS.items() if k.startswith(UI_TEXT_PREFIXES)}}
    if st.error:
        return jsonable(out | {"error": st.error.code, "message": st.error.message(lang)})
    roles = {r: i for i, r in enumerate(i18n.BUSINESS_ROLES)}
    biz = sorted(st.biz, key=lambda s: (roles.get(_s(st.biz[s].get("role")), 9), _s(st.biz[s].get("name"))))
    return jsonable(out | {"simulated": st.simulated, "as_of": st.as_of, "receipt_examples": st.examples,
                           "logins": [{"role": "committee"}] + [{**(n := node(st, s, lang)), "role": "business",
                                                                    "business_role": n["role"]} for s in biz]})


@router.get("/", include_in_schema=False)
def home(request: Request, lang: str = Depends(lang_q)):
    index = request.app.state.static_dir / "index.html"
    if index.is_file():
        return FileResponse(index, media_type="text/html; charset=utf-8")
    return HTMLResponse(f'<!DOCTYPE html><html lang="{lang}"><meta charset="utf-8"><title>Chegirma Detektor</title>'
                        f'<body style="font-family:sans-serif;margin:2rem"><h1>Chegirma Detektor</h1>'
                        f'<p>{html.escape(t("home.no_frontend", lang))}</p><p><a href="/docs">/docs</a></p></body>'
                        f'</html>')


# ---------------------------------------------------------------- errors (texts in the request's language)
def _req_lang(request: Request) -> str:
    lang = request.query_params.get("lang", i18n.DEFAULT_LANG)
    return lang if lang in i18n.LANGS else i18n.DEFAULT_LANG


async def on_api_error(request: Request, exc: ApiError):
    return JSONResponse(jsonable({"error": exc.code, "message": exc.message(_req_lang(request)), **exc.extra}),
                        status_code=exc.status)


async def on_alert_error(request: Request, exc: A.AlertError):
    return JSONResponse({"error": exc.code, "message": exc.message(_req_lang(request))},
                        status_code=ALERT_ERROR_STATUS.get(exc.code, 409))


async def on_validation_error(request: Request, exc: RequestValidationError):
    raw = exc.errors()

    def field(loc) -> str:              # ("query", "what") -> what; ("body", 1) (invalid JSON at char 1) -> body
        names = [str(x) for x in loc[1:] if isinstance(x, str)]
        return ".".join(names) or (str(loc[0]) if loc else "-")

    fields = ", ".join(dict.fromkeys(field(e.get("loc", ())) for e in raw)) or "-"
    errs = [{"loc": [str(x) for x in e.get("loc", ())], "msg": str(e.get("msg", "")), "type": str(e.get("type", ""))}
            for e in raw]
    return JSONResponse({"error": "bad_request", "message": t("api.error.bad_request", _req_lang(request),
                                                              fields=fields), "details": errs}, status_code=422)


async def on_http_error(request: Request, exc: StarletteHTTPException):
    lang = _req_lang(request)
    if exc.status_code == 404:
        body = {"error": "not_found", "message": t("api.error.not_found", lang, path=request.url.path)}
    elif exc.status_code == 405:
        body = {"error": "method_not_allowed", "message": t("api.error.method_not_allowed", lang,
                                                            method=request.method)}
    else:
        body = {"error": f"http_{exc.status_code}", "message": str(exc.detail)}
    return JSONResponse(body, status_code=exc.status_code, headers=getattr(exc, "headers", None))


# ---------------------------------------------------------------- app
def create_app(data_dir=None, alerts_path=None, static_dir=None) -> FastAPI:
    """data_dir: default data/; alerts_path: default <data_dir>/alerts.json; static_dir: default static/."""
    st = State(data_dir, alerts_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        st.load()              # once, at startup (an error is kept and answered with 503 on every /api call)
        yield

    application = FastAPI(title="Chegirma Detektor API", version="7",
                          description="Signs of fake discounts (AI-12). Demo login: X-Role / X-Stir headers or "
                                      "?role=&stir=. Texts: ?lang=uz|ru|en. Simulated demo data.",
                          lifespan=lifespan)
    application.state.ctx = st
    application.state.static_dir = Path(static_dir) if static_dir else C.STATIC_DIR
    application.add_exception_handler(ApiError, on_api_error)
    application.add_exception_handler(A.AlertError, on_alert_error)
    application.add_exception_handler(RequestValidationError, on_validation_error)
    application.add_exception_handler(StarletteHTTPException, on_http_error)
    application.include_router(router)
    return application


app = create_app()


def main() -> None:
    import uvicorn
    args = sys.argv[1:]
    uvicorn.run(create_app(args[0] if args else None), host="127.0.0.1", port=int(args[1]) if len(args) > 1 else 8000)


if __name__ == "__main__":
    main()
