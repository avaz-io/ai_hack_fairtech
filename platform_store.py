"""Platform state: analysed cases, inspector workflow, notifications, analytics, consumer reports, business tools.

All data is SIMULATED (fictional "(demo)" businesses). The workflow history of older cases is SIMULATED too
(marked "simulated history") so that ratings, correction times and repeat offences can be shown; every action
taken in the app is real and stored in <data>/state/state.json.

Workflow (VM-75 + Law on Informatization art. 7-1: an AI conclusion alone never decides):
  detected -> (inspector) approve -> warning_sent (deadline) -> responded -> corrected | escalated -> closed
           -> (inspector) reject  -> rejected            (approve / reject are saved as training labels)
           -> (insufficient data) records_requested (187-23) -> closed
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import secrets
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

LABELS_CSV = C.DATA_DIR / "labels" / "inspector_decisions.csv"
INSPECTORS = [  # fictional staff (demo); regions they cover
    {"id": "insp1", "name": "Inspektor 1 (demo)", "regions": ["Toshkent shahri", "Andijon viloyati", "Namangan viloyati"]},
    {"id": "insp2", "name": "Inspektor 2 (demo)", "regions": ["Samarqand viloyati", "Buxoro viloyati", "Qashqadaryo viloyati"]},
    {"id": "insp3", "name": "Inspektor 3 (demo)", "regions": ["Farg'ona viloyati", "Xorazm viloyati"]},
]
SUPERVISOR = {"id": "sup1", "name": "Nazoratchi (demo)"}
CONSUMERS = [{"id": "cons1", "name": "Iste'molchi 1 (demo)"}, {"id": "cons2", "name": "Iste'molchi 2 (demo)"}]
ALIASES = {"date": ["date", "sana", "дата", "day"], "mxik": ["mxik", "ikpu", "product_id", "код", "kod"],
           "product": ["product", "name", "nomi", "mahsulot", "товар", "наименование"],
           "price": ["price", "narx", "цена", "sale_price"], "old_price": ["old_price", "eski_narx", "старая_цена", "old"]}


def _money(x) -> float | None:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = re.sub(r"[^\d.,]", "", str(x)).replace(",", "")
    return float(s) if s else None


def _iso(x) -> str | None:
    if x is None or (isinstance(x, float) and np.isnan(x)) or x is pd.NaT:
        return None
    return pd.Timestamp(x).date().isoformat()


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else round(float(o), 4)
    if isinstance(o, (pd.Timestamp, date)):
        return o.isoformat()[:10]
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ---------------------------------------------------------------- analysis (cached)
def analyse(d: Path) -> pd.DataFrame:
    """engine rules + manipulation model for every promotion; cached in <d>/cache/analysis.pkl."""
    import manip
    from engine import analyze, load, table_path
    cache = d / "cache" / "analysis.pkl"
    srcs = [table_path(d, C.RECEIPTS_CSV.name), d / "promotions.csv", manip.MODEL_DIR / "manip_lgbm.txt",
            Path(__file__).resolve().parent / "engine.py"]
    sig = "|".join(f"{p.name}:{p.stat().st_mtime_ns}" for p in srcs if p and p.exists())
    if cache.exists():
        obj = pd.read_pickle(cache)
        if obj.attrs.get("sig") == sig:
            return obj
    data = load(d)
    res, chain = analyze(data, models=None, return_chain=True)
    m = manip.load()
    if m is not None and len(res):
        pr = manip.predict(m, manip.features(res, data, chain=chain))
        res = pd.concat([res.reset_index(drop=True), pr.reset_index(drop=True)], axis=1)
        res.attrs["threshold"] = m["threshold"]
    else:
        res["manip_p"], res["manip_reasons"] = np.nan, [[] for _ in range(len(res))]
        res.attrs["threshold"] = 1.0
    keep = ["promotion_id", "retailer_stir", "retailer_name", "mxik", "product_name", "category", "start", "end", "days",
            "old_price", "sale_price", "label", "stated_pct", "real_pct_vs_old", "min30", "real_pct_vs_min30",
            "coverage_days", "flag_kinds", "flags", "rule_score", "legal_status", "legal_basis", "announcements",
            "manip_p", "manip_reasons"]
    res = res[keep].copy()
    res.attrs["sig"] = sig
    cache.parent.mkdir(parents=True, exist_ok=True)
    res.to_pickle(cache)
    return res


class Store:
    def __init__(self, data_dir: Path | str | None = None):
        self.d = Path(data_dir) if data_dir else C.PLATFORM_DATA_DIR
        self.state_dir = self.d / "state"
        self.lock = threading.RLock()
        self.tokens: dict[str, dict] = {}
        self.codes: dict[str, dict] = {}
        self.loaded = False

    # ------------------------------------------------------------ loading
    def load(self) -> None:
        with self.lock:
            if self.loaded:
                return
            t = time.time()
            self.res = analyse(self.d)
            self.threshold = float(self.res.attrs.get("threshold", 1.0))
            self.biz = pd.read_csv(self.d / "businesses.csv", dtype={"stir": str})
            self.products = pd.read_csv(self.d / "products.csv", dtype={"mxik": str})
            self.promos = pd.read_csv(self.d / "promotions.csv", dtype={"retailer_stir": str, "mxik": str, "promo_id": str})
            meta = json.loads((self.d / "meta.json").read_text(encoding="utf-8"))
            self.today = date.fromisoformat(meta["end"]) + timedelta(days=1)
            self.region = dict(zip(self.biz.stir, self.biz.region))
            self.bname = dict(zip(self.biz.stir, self.biz.name))
            self.pname = dict(zip(self.products.mxik, self.products.name))
            self.cases = self._build_cases()
            self.state = self._load_state()
            self._auto_escalate()
            self._backfill_business_notifications()
            self.loaded = True
            self.load_seconds = round(time.time() - t, 1)

    def _build_cases(self) -> dict[str, dict]:
        r = self.res
        is_case = r.legal_status.isin(["violation", "suspected", "insufficient_data", "minor_deviation"]) | \
            (r.manip_p.fillna(0) >= self.threshold)
        out = {}
        for x in r[is_case].itertuples(index=False):
            p = None if pd.isna(x.manip_p) else float(x.manip_p)
            legal_v = x.legal_status == "violation"
            model_only = not legal_v and x.legal_status in ("no_violation_found", "minor_deviation") and (p or 0) >= self.threshold
            score = max(x.rule_score if legal_v else 0, 100 * (p or 0))
            if x.legal_status == "minor_deviation" and not model_only:
                score = min(score, 30)
            prio = next(n for th, n in C.PRIORITY_BANDS if score >= th)
            reg = self.region.get(x.retailer_stir, "")
            insp = next((i["id"] for i in INSPECTORS if reg in i["regions"]), INSPECTORS[0]["id"])
            out[x.promotion_id] = _jsonable({
                "id": x.promotion_id, "stir": x.retailer_stir, "business": x.retailer_name, "region": reg,
                "mxik": x.mxik, "product": x.product_name, "category": x.category, "start": x.start, "end": x.end,
                "days": x.days, "old_price": x.old_price, "sale_price": x.sale_price, "label": x.label,
                "stated_pct": x.stated_pct, "real_pct_vs_old": x.real_pct_vs_old, "min30": x.min30,
                "real_pct_vs_min30": x.real_pct_vs_min30, "coverage_days": x.coverage_days, "flags": x.flags,
                "flag_kinds": x.flag_kinds, "rule_score": x.rule_score, "legal_status": x.legal_status,
                "legal_basis": x.legal_basis, "announcements": x.announcements, "manip_p": p,
                "manip_reasons": x.manip_reasons, "model_only": bool(model_only), "score": int(round(score)),
                "priority": prio, "assignee": insp})
        return out

    # ------------------------------------------------------------ state
    def _path(self) -> Path:
        return self.state_dir / "state.json"

    def _load_state(self) -> dict:
        if self._path().exists():
            return json.loads(self._path().read_text(encoding="utf-8"))
        st = {"version": 1, "created": datetime.now().isoformat(timespec="seconds"), "workflow": {},
              "notifications": [], "reports": [], "preregistrations": [], "price_logs": [], "api_connections": {}}
        self.state = st
        self._seed_history(st)
        self._save(st)
        return st

    def _save(self, st: dict | None = None) -> None:
        st = st or self.state
        self.state_dir.mkdir(parents=True, exist_ok=True)
        tmp = self._path().with_suffix(".tmp")
        tmp.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._path())

    def reset(self) -> None:
        with self.lock:
            if self._path().exists():
                self._path().unlink()
            self.loaded = False
            self.load()

    def wf(self, cid: str) -> dict:
        return self.state["workflow"].setdefault(cid, {"status": "detected", "events": []})

    def _event(self, w: dict, at: str, by: str, action: str, note: str = "", simulated: bool = False) -> None:
        w["events"].append({"at": at, "by": by, "action": action, "note": note, **({"simulated": True} if simulated else {})})

    def _seed_history(self, st: dict) -> None:
        """SIMULATED history for older cases (so the year of analytics is not empty). Recent cases stay 'detected'."""
        today = self.today
        for cid, c in self.cases.items():
            end = date.fromisoformat(c["end"])
            age = (today - end).days
            if age < 30:
                continue
            rng = random.Random(int(hashlib.md5(cid.encode()).hexdigest()[:8], 16))
            w = {"status": "detected", "events": []}
            d0 = end + timedelta(days=rng.randint(1, 5))
            ins = next(i["name"] for i in INSPECTORS if i["id"] == c["assignee"])
            strong = c["legal_status"] == "violation" or (c["legal_status"] == "suspected" and (c["manip_p"] or 0) >= self.threshold) \
                or c["model_only"]
            if c["legal_status"] == "insufficient_data" and not strong:
                self._event(w, d0.isoformat(), ins, "request_records", "187-23", True)
                w["status"] = "records_requested"
                if age > 30:
                    self._event(w, (d0 + timedelta(days=rng.randint(3, 9))).isoformat(), ins, "close",
                                "records received", True)
                    w["status"] = "closed"
            elif not strong or rng.random() < 0.06:
                self._event(w, d0.isoformat(), ins, "reject",
                            "short price dip" if c["legal_status"] == "minor_deviation" else "explained by the seller", True)
                w["status"], w["decision"] = "rejected", "reject"
            else:
                self._event(w, d0.isoformat(), ins, "approve", "", True)
                w.update(status="warning_sent", decision="approve", warning_at=d0.isoformat(),
                         deadline=(d0 + timedelta(days=C.BUSINESS_RESPONSE_DAYS)).isoformat())
                u = rng.random()
                if age < 45:
                    pass
                elif u < 0.72:
                    rd = d0 + timedelta(days=rng.randint(2, 9))
                    self._event(w, rd.isoformat(), c["business"], "respond", "Narx yorlig'i tuzatildi.", True)
                    cd = rd + timedelta(days=rng.randint(1, 8))
                    self._event(w, cd.isoformat(), ins, "confirm_correction", "receipts checked", True)
                    w.update(status="corrected", responded_at=rd.isoformat(), corrected_at=cd.isoformat())
                elif u < 0.87:
                    dl = date.fromisoformat(w["deadline"]) + timedelta(days=1)
                    self._event(w, dl.isoformat(), "system", "escalate", "deadline passed", True)
                    self._event(w, (dl + timedelta(days=rng.randint(2, 10))).isoformat(), SUPERVISOR["name"], "close",
                                "referred for an administrative case", True)
                    w.update(status="closed", escalated_at=dl.isoformat(), outcome="referred")
                else:
                    rd = d0 + timedelta(days=rng.randint(2, 9))
                    self._event(w, rd.isoformat(), c["business"], "respond", "Biz bilan kelishmovchilik bor.", True)
                    w.update(status="responded", responded_at=rd.isoformat())
            if w["events"]:
                st["workflow"][cid] = w

    def _auto_escalate(self) -> None:
        changed = False
        for cid, w in self.state["workflow"].items():
            if w["status"] == "warning_sent" and w.get("deadline") and date.fromisoformat(w["deadline"]) < self.today:
                self._event(w, self.today.isoformat(), "system", "escalate", "deadline passed")
                w.update(status="escalated", escalated_at=self.today.isoformat())
                c = self.cases[cid]
                self.notify("committee", None, "escalated", {"business": c["business"], "product": c["product"]}, cid)
                changed = True
        if changed:
            self._save()

    # ------------------------------------------------------------ notifications (in-app + mock email/SMS outbox)
    def notify(self, audience: str, target: str | None, kind: str, values: dict, case_id: str | None = None,
               channels: tuple = ("app",), at: str | None = None) -> None:
        n = {"id": f"N{len(self.state['notifications']) + 1:06d}", "audience": audience, "target": target, "kind": kind,
             "values": values, "case_id": case_id, "at": at or datetime.now().isoformat(timespec="seconds"),
             "read": False, "channels": list(channels)}
        self.state["notifications"].append(n)

    def _backfill_business_notifications(self) -> None:
        """Every open warning / records request has a business notification (also for the simulated history)."""
        have = {(n["case_id"], n["kind"]) for n in self.state["notifications"] if n["audience"] == "business"}
        added = False
        for cid, w in self.state["workflow"].items():
            c = self.cases.get(cid)
            if not c:
                continue
            if w.get("decision") == "approve" and w["status"] in ("warning_sent", "escalated", "responded")                     and (cid, "warning") not in have:
                self.notify("business", c["stir"], "warning", {"product": c["product"], "deadline": w.get("deadline")},
                            cid, ("app", "email (mock)", "sms (mock)"), at=w.get("warning_at"))
                added = True
            if w["status"] == "records_requested" and (cid, "records_request") not in have:
                self.notify("business", c["stir"], "records_request", {"product": c["product"], "deadline": w.get("deadline")},
                            cid, ("app", "email (mock)"), at=w["events"][-1]["at"] if w.get("events") else None)
                added = True
        if added:
            self.state["notifications"].sort(key=lambda n: n["at"])
            self._save()

    def notifications_for(self, user: dict) -> list[dict]:
        role = user["role"]
        out = []
        for n in reversed(self.state["notifications"]):
            if n["audience"] == "committee" and role in ("inspector", "supervisor"):
                if role == "inspector" and n["target"] and n["target"] != user["id"]:
                    continue
                out.append(n)
            elif n["audience"] == "business" and role == "business" and n["target"] == user["stir"]:
                out.append(n)
            elif n["audience"] == "consumer" and role == "consumer" and n["target"] == user["id"]:
                out.append(n)
            elif n["audience"] == "supervisor" and role == "supervisor":
                out.append(n)
        return out[:200]

    # ------------------------------------------------------------ cases
    def case_view(self, cid: str, for_business: bool = False) -> dict:
        c = dict(self.cases[cid])
        w = self.state["workflow"].get(cid, {"status": "detected", "events": []})
        c.update(status=w["status"], workflow=w)
        if c["announcements"]:
            ids = set(str(c["announcements"]).split(","))
            c["announcement_items"] = _jsonable(self.promos[self.promos.promo_id.isin(ids)].to_dict("records"))
        if for_business:                      # the business sees rule evidence, never model-only signals
            c["flags"] = [f for f in c["flags"] if f["kind"] != "above_fair_price"]
            for k in ("manip_p", "manip_reasons", "score", "priority", "assignee", "model_only"):
                c.pop(k, None)
            c["workflow"] = {k: v for k, v in w.items() if k != "events"} | {
                "events": [e for e in w["events"] if e["action"] not in ("reject",)]}
        return c

    def list_cases(self, user: dict, status=None, priority=None, legal=None, q=None, mine=False, stir=None) -> list[dict]:
        out = []
        for cid, c in self.cases.items():
            w = self.state["workflow"].get(cid)
            st = w["status"] if w else "detected"
            if status and st not in status.split(","):
                continue
            if priority and c["priority"] not in priority.split(","):
                continue
            if legal and c["legal_status"] not in legal.split(","):
                continue
            if mine and user["role"] == "inspector" and c["assignee"] != user["id"]:
                continue
            if stir and c["stir"] != stir:
                continue
            if q and q.lower() not in (c["business"] + " " + c["product"] + " " + c["stir"]).lower():
                continue
            out.append({k: c[k] for k in ("id", "stir", "business", "region", "product", "start", "end", "old_price",
                                          "sale_price", "label", "legal_status", "legal_basis", "manip_p", "score",
                                          "priority", "assignee", "model_only", "flag_kinds")} | {"status": st})
        return sorted(out, key=lambda x: (x["status"] != "detected", -x["score"], x["start"]))

    def act(self, cid: str, user: dict, action: str, note: str = "", letter: str | None = None) -> dict:
        """Inspector / supervisor / business actions with the allowed transitions."""
        with self.lock:
            c, w = self.cases[cid], self.wf(cid)
            st, today, who = w["status"], self.today.isoformat(), user["name"]
            role = user["role"]
            allowed = {
                "approve": (("inspector", "supervisor"), {"detected", "records_requested"}),
                "reject": (("inspector", "supervisor"), {"detected", "records_requested", "responded"}),
                "request_records": (("inspector", "supervisor"), {"detected"}),
                "confirm_correction": (("inspector", "supervisor"), {"warning_sent", "responded", "escalated"}),
                "escalate": (("inspector", "supervisor"), {"warning_sent", "responded"}),
                "close": (("inspector", "supervisor"), {"responded", "escalated", "corrected", "records_requested"}),
                "refer": (("supervisor",), {"escalated"}),
                "respond": (("business",), {"warning_sent", "escalated", "records_requested", "responded"}),
            }
            if action not in allowed:
                raise ValueError("unknown_action")
            roles, states = allowed[action]
            if role not in roles:
                raise PermissionError("forbidden")
            if role == "business" and c["stir"] != user["stir"]:
                raise PermissionError("forbidden")
            if st not in states:
                raise ValueError("bad_status")
            if action in ("reject", "respond") and not note.strip():
                raise ValueError("note_required")
            self._event(w, today, who, action, note)
            if action == "approve":
                import legal_rag
                d = legal_rag.draft_letter({"business": c["business"], "product": c["product"], "start": c["start"],
                                            "legal_status": c["legal_status"], "flags": c["flags"],
                                            "deadline_days": C.BUSINESS_RESPONSE_DAYS}, user.get("lang", "uz"))
                w.update(status="warning_sent", decision="approve", warning_at=today, letter=letter or d["letter"],
                         citations=d["citations"], letter_source=d["source"],
                         deadline=(self.today + timedelta(days=C.BUSINESS_RESPONSE_DAYS)).isoformat())
                self.notify("business", c["stir"], "warning", {"product": c["product"], "deadline": w["deadline"]}, cid,
                            ("app", "email (mock)", "sms (mock)"))
                self._label(cid, "approve", who, note)
            elif action == "reject":
                w.update(status="rejected", decision="reject")
                self._label(cid, "reject", who, note)
            elif action == "request_records":
                w.update(status="records_requested", deadline=(self.today + timedelta(days=C.BUSINESS_RESPONSE_DAYS)).isoformat())
                self.notify("business", c["stir"], "records_request", {"product": c["product"], "deadline": w["deadline"]}, cid,
                            ("app", "email (mock)"))
            elif action == "respond":
                w.setdefault("responses", []).append({"at": today, "text": note})      # follow-up answers are kept
                w.update(status="responded", responded_at=today, response=note)
                self.notify("committee", c["assignee"], "business_responded", {"business": c["business"], "product": c["product"]}, cid)
            elif action == "confirm_correction":
                w.update(status="corrected", corrected_at=today)
                self.notify("business", c["stir"], "corrected", {"product": c["product"]}, cid)
            elif action == "escalate":
                w.update(status="escalated", escalated_at=today)
                self.notify("supervisor", None, "escalated", {"business": c["business"], "product": c["product"]}, cid)
            elif action in ("close", "refer"):
                w.update(status="closed", outcome="referred" if action == "refer" else w.get("outcome", "closed"))
            self._save()
            return self.case_view(cid)

    def _label(self, cid: str, decision: str, who: str, note: str) -> None:
        """Inspector decisions become training labels for the model (train_manip.py reads this file)."""
        LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
        row = pd.DataFrame([{"promotion_id": cid, "decision": decision, "inspector": who, "date": self.today.isoformat(),
                             "note": note.replace("\n", " ")}])
        row.to_csv(LABELS_CSV, mode="a", header=not LABELS_CSV.exists(), index=False, encoding="utf-8")

    # ------------------------------------------------------------ analytics
    def company_stats(self) -> pd.DataFrame:
        since = pd.Timestamp(self.today - timedelta(days=C.RATING_WINDOW_DAYS))
        promos = self.res[pd.to_datetime(self.res.start) >= since].groupby("retailer_stir").size()
        rows = []
        retail = self.biz[self.biz.role == "retailer"]
        by_stir: dict[str, list] = {}
        for cid, c in self.cases.items():
            by_stir.setdefault(c["stir"], []).append(cid)
        for b in retail.itertuples():
            confirmed, open_, corr_days, statuses = [], 0, [], {}
            for cid in by_stir.get(b.stir, []):
                w = self.state["workflow"].get(cid, {"status": "detected"})
                statuses[w["status"]] = statuses.get(w["status"], 0) + 1
                if w.get("decision") == "approve":
                    confirmed.append(cid)
                    if w.get("corrected_at") and w.get("warning_at"):
                        corr_days.append((date.fromisoformat(w["corrected_at"]) - date.fromisoformat(w["warning_at"])).days)
                if w["status"] in ("detected", "warning_sent", "responded", "escalated", "records_requested"):
                    open_ += 1
            n = int(promos.get(b.stir, 0))
            rate = 100 * len(confirmed) / n if n else 0.0
            colour = "grey" if n < C.RATING_MIN_PROMOS else next(col for th, col in C.RATING_RATE_BANDS if rate < th)
            colour_count = next(col for th, col in C.RATING_COUNT_BANDS if len(confirmed) <= th) if confirmed else "green"
            prods = [self.cases[c]["mxik"] for c in confirmed]
            rows.append({"stir": b.stir, "name": b.name, "region": b.region, "size": b.size, "shop_type": b.shop_type,
                         "promotions_12m": n, "confirmed_12m": len(confirmed), "rate_per_100": round(rate, 1),
                         "colour": colour, "colour_by_count": colour_count, "open_cases": open_,
                         "avg_days_to_correct": round(float(np.mean(corr_days)), 1) if corr_days else None,
                         "repeat_offender": len(confirmed) >= 2,
                         "repeat_same_product": len(prods) - len(set(prods)), "statuses": statuses,
                         "public_reports": sum(1 for r in self.state["reports"] if r["stir"] == b.stir and r["status"] == "approved")})
        return pd.DataFrame(rows).sort_values(["rate_per_100", "confirmed_12m"], ascending=False)

    def dashboard(self) -> dict:
        wfs = self.state["workflow"]
        st = pd.Series([wfs.get(cid, {"status": "detected"})["status"] for cid in self.cases]).value_counts().to_dict()
        appr = [(cid, w) for cid, w in wfs.items() if w.get("decision") == "approve"]
        months: dict[str, int] = {}
        kinds: dict[str, int] = {}
        for cid, w in appr:
            m = w["warning_at"][:7]
            months[m] = months.get(m, 0) + 1
            for f in self.cases[cid]["flags"]:
                if f.get("legal_role") == "violation":
                    kinds[f["kind"]] = kinds.get(f["kind"], 0) + 1
        corr = [(date.fromisoformat(w["corrected_at"]) - date.fromisoformat(w["warning_at"])).days
                for _, w in appr if w.get("corrected_at")]
        cs = self.company_stats()
        decided = sum(1 for w in wfs.values() if w.get("decision"))
        return _jsonable({
            "today": self.today, "promotions_analysed": len(self.res), "cases": len(self.cases), "statuses": st,
            "confirmed_12m": len(appr), "rejected": sum(1 for w in wfs.values() if w.get("decision") == "reject"),
            "decided": decided, "corrected_share": round(len(corr) / len(appr), 3) if appr else None,
            "avg_days_to_correct": round(float(np.mean(corr)), 1) if corr else None,
            "by_month": dict(sorted(months.items())), "by_kind": dict(sorted(kinds.items(), key=lambda x: -x[1])),
            "colours": cs.colour.value_counts().to_dict(), "top_companies": cs.head(8).to_dict("records"),
            "legal_status": pd.Series([c["legal_status"] for c in self.cases.values()]).value_counts().to_dict(),
            "labels_collected": sum(1 for _ in open(LABELS_CSV, encoding="utf-8")) - 1 if LABELS_CSV.exists() else 0,
            "reports_pending": sum(1 for r in self.state["reports"] if r["status"] == "pending"),
            "load_seconds": self.load_seconds})

    def team(self) -> list[dict]:
        out = []
        for i in INSPECTORS:
            cids = [cid for cid, c in self.cases.items() if c["assignee"] == i["id"]]
            ws = [self.state["workflow"].get(cid, {"status": "detected"}) for cid in cids]
            dec = [w for w in ws if w.get("decision")]
            lag = []
            for cid, w in zip(cids, ws):
                first = next((e for e in w.get("events", []) if e["action"] in ("approve", "reject")), None)
                if first:
                    lag.append((date.fromisoformat(first["at"]) - date.fromisoformat(self.cases[cid]["end"])).days)
            out.append({"id": i["id"], "name": i["name"], "regions": i["regions"], "cases": len(cids),
                        "open": sum(w["status"] in ("detected", "warning_sent", "responded", "escalated") for w in ws),
                        "new": sum(w["status"] == "detected" for w in ws), "decided": len(dec),
                        "approve_rate": round(sum(w["decision"] == "approve" for w in dec) / len(dec), 2) if dec else None,
                        "avg_days_to_decision": round(float(np.mean(lag)), 1) if lag else None,
                        "escalated": sum(w["status"] == "escalated" for w in ws)})
        return out

    # ------------------------------------------------------------ price monitoring
    def monitor(self, stir: str, mxik: str, start: str | None = None, days: int = 150) -> dict:
        from soliq_mock import SoliqMock
        s = SoliqMock(self.d)
        end = pd.Timestamp(start) + pd.Timedelta(days=60) if start else pd.Timestamp(self.today)
        lo = (end - pd.Timedelta(days=days)).date().isoformat()
        rec = s._read(C.RECEIPTS_CSV.name, [("mxik", "==", mxik), ("date", ">=", lo), ("date", "<=", end.date().isoformat())])
        rec["date"] = pd.to_datetime(rec.date)
        own = rec[rec.retailer_stir == stir].sort_values("date")
        mkt = rec[(rec.retailer_stir != stir) & rec.old_price_shown.isna()].groupby("date").price_paid.median()
        inv = s.purchases(stir)
        inv = inv[inv.mxik == mxik].sort_values("date")
        idx = pd.date_range(lo, end)
        min30 = own.set_index("date").price_paid.reindex(idx).rolling(30, min_periods=1).min().shift(1)
        return _jsonable({
            "stir": stir, "business": self.bname.get(stir, ""), "mxik": mxik, "product": self.pname.get(mxik, ""),
            "own": [[d.date().isoformat(), p] for d, p in zip(own.date, own.price_paid)],
            "old": [[d.date().isoformat(), p] for d, p in zip(own.date, own.old_price_shown) if not pd.isna(p)],
            "market": [[d.date().isoformat(), p] for d, p in mkt.items()],
            "min30": [[d.date().isoformat(), p] for d, p in min30.dropna().items()],
            "cost": [[str(d)[:10], round(p * (1 + C.VAT_RATE))] for d, p in zip(inv.date, inv.unit_price) if str(d)[:10] >= lo],
            "products": sorted({(c["mxik"], c["product"]) for c in self.cases.values() if c["stir"] == stir})})

    # ------------------------------------------------------------ consumer
    def check_receipt(self, raw: str) -> dict:
        m = re.search(r"R-(9\d{8})-(\d{8})-(\d{6})", raw or "")
        if not m:
            raise ValueError("bad_receipt")
        tin, ymd, tail = m.groups()
        day = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
        mx = [x for x in self.products.mxik if x.endswith(tail)]
        if not mx:
            raise LookupError("not_found")
        from soliq_mock import SoliqMock
        s = SoliqMock(self.d)
        lo = (pd.Timestamp(day) - pd.Timedelta(days=150)).date().isoformat()
        rec = s._read(C.RECEIPTS_CSV.name, [("retailer_stir", "==", tin), ("mxik", "==", mx[0]), ("date", ">=", lo),
                                            ("date", "<=", day)]).sort_values("date")
        row = rec[rec.date == day]
        if row.empty:
            raise LookupError("not_found")
        row = row.iloc[0]
        out = {"receipt": m.group(0), "date": day, "seller": self.bname.get(tin, tin), "stir": tin, "mxik": mx[0],
               "product": self.pname.get(mx[0], ""), "price": row.price_paid,
               "old_price": None if pd.isna(row.old_price_shown) else row.old_price_shown, "label": row.discount_label}
        if out["old_price"] is None:
            return _jsonable({**out, "verdict": "no_discount"})
        promo = rec[rec.old_price_shown.notna()]
        before = rec[rec.old_price_shown.isna()]
        start = promo.date.iloc[-1]
        for d in reversed(promo.date.tolist()):                # first day of this run of promo days
            if (pd.Timestamp(start) - pd.Timestamp(d)).days > 14:
                break
            start = d
        w30 = rec[(rec.date < start) & (rec.date >= (pd.Timestamp(start) - pd.Timedelta(days=30)).date().isoformat())]
        min30 = float(w30.price_paid.min()) if len(w30) else None
        case = next((c for c in self.cases.values() if c["stir"] == tin and c["mxik"] == mx[0]
                     and c["start"] <= day <= c["end"]), None)
        real = None if not min30 else round((min30 - row.price_paid) / min30 * 100, 1)
        verdict = "cannot_check" if w30.date.nunique() < C.MIN_WINDOW_COVERAGE else \
            "fake" if min30 and row.old_price_shown > min30 * (1 + C.TOLERANCE) else "ok"
        return _jsonable({**out, "promo_start": start, "min30": min30, "min30_days": int(w30.date.nunique()),
                          "stated_pct": row.discount_label, "real_pct_vs_min30": real, "verdict": verdict,
                          "case_status": (self.state["workflow"].get(case["id"], {}).get("status", "detected") if case else None),
                          "history": [[d, p] for d, p in zip(rec.date.tail(60), rec.price_paid.tail(60))], "_unused": len(before)})

    def example_receipts(self, n: int = 4) -> list[str]:
        out = []
        for c in sorted(self.cases.values(), key=lambda c: -c["score"])[: n // 2] + \
                [c for c in self.cases.values() if c["legal_status"] == "minor_deviation"][:1]:
            out.append(f"R-{c['stir']}-{c['start'].replace('-', '')}-{c['mxik'][-6:]}-0001")
        return out

    def add_report(self, user: dict, form: dict, photo: tuple | None) -> dict:
        with self.lock:
            rid = f"REP-{len(self.state['reports']) + 1:05d}"
            ph = None
            if photo:
                up = self.state_dir / "uploads"
                up.mkdir(parents=True, exist_ok=True)
                ext = Path(photo[0]).suffix.lower()[:5] or ".jpg"
                ph = f"{rid}{ext}"
                (up / ph).write_bytes(photo[1][:5_000_000])
            stir = form.get("stir") or ""
            if not stir and form.get("business"):
                hit = self.biz[self.biz.name.str.lower().str.contains(form["business"].lower(), regex=False)]
                stir = hit.stir.iloc[0] if len(hit) else ""
            r = {"id": rid, "by": user["id"], "by_name": user["name"], "stir": stir, "business": self.bname.get(stir, form.get("business", "")),
                 "product": form.get("product", ""), "text": form.get("text", "")[:2000], "receipt": form.get("receipt", ""),
                 "photo": ph, "status": "pending", "at": self.today.isoformat()}
            if r["receipt"]:
                try:
                    r["receipt_check"] = self.check_receipt(r["receipt"])["verdict"]
                except (ValueError, LookupError):
                    r["receipt_check"] = "not_found"
            self.state["reports"].append(r)
            self.notify("committee", None, "report_new", {"business": r["business"] or "-"}, None)
            self._save()
            return r

    def moderate(self, rid: str, user: dict, decision: str, note: str = "") -> dict:
        with self.lock:
            r = next(x for x in self.state["reports"] if x["id"] == rid)
            if decision not in ("approved", "rejected"):
                raise ValueError("bad_decision")
            r.update(status=decision, moderated_by=user["name"], moderation_note=note)
            self.notify("consumer", r["by"], f"report_{decision}", {"business": r["business"] or "-"}, None)
            if decision == "approved" and r["stir"]:
                self.notify("business", r["stir"], "report_published", {"product": r["product"] or "-"}, None)
            self._save()
            return r

    # ------------------------------------------------------------ business tools
    def preregister(self, user: dict, f: dict) -> dict:
        """Pre-check a planned promotion against the rules BEFORE it starts (prevention, not punishment)."""
        mxik, stir = f.get("mxik"), user["stir"]
        old, new = _money(f.get("old_price")), _money(f.get("new_price"))
        start = date.fromisoformat(f["start"])
        checks = []
        days_ahead = (start - self.today).days
        checks.append({"check": "days_ahead", "ok": days_ahead >= C.PREREGISTER_DAYS_AHEAD,
                       "values": {"days": days_ahead, "need": C.PREREGISTER_DAYS_AHEAD}})
        from soliq_mock import SoliqMock
        rec = SoliqMock(self.d)._read(C.RECEIPTS_CSV.name, [("retailer_stir", "==", stir), ("mxik", "==", mxik),
                                                            ("date", ">=", (self.today - timedelta(days=30)).isoformat())])
        min30 = float(rec.price_paid.min()) if len(rec) else None
        checks.append({"check": "old_vs_min30", "ok": min30 is None or (old or 0) <= min30 * (1 + C.TOLERANCE),
                       "values": {"old_price": old, "min30": min30, "days": int(rec.date.nunique()) if len(rec) else 0}})
        pct = _money(f.get("pct"))
        real = round((old - new) / old * 100, 1) if old and new else None
        checks.append({"check": "pct_exact", "ok": pct is None or real is None or abs(pct - real) <= C.LABEL_GAP * 100,
                       "values": {"stated": pct, "real": real}})
        cat = str(self.products.set_index("mxik").category.get(mxik, "")).lower()
        checks.append({"check": "restricted", "ok": cat not in C.RESTRICTED_CATEGORIES, "values": {"category": cat}})
        text = f.get("text", "")
        checks.append({"check": "currency", "ok": not re.search(r"\$|usd|dollar|доллар", text, re.I), "values": {}})
        checks.append({"check": "period", "ok": bool(f.get("end")), "values": {"end": f.get("end")}})
        p = {"id": f"PR-{len(self.state['preregistrations']) + 1:05d}", "stir": stir, "mxik": mxik,
             "product": self.pname.get(mxik, ""), "old_price": old, "new_price": new, "pct": pct, "start": f["start"],
             "end": f.get("end"), "channel": f.get("channel", "website"), "text": text, "checks": checks,
             "ok": all(c["ok"] for c in checks), "at": self.today.isoformat()}
        with self.lock:
            self.state["preregistrations"].append(p)
            self._save()
        return _jsonable(p)

    def price_log(self, user: dict, filename: str, content: bytes) -> dict:
        """Business uploads its 30-day price record (CSV / Excel); compared with its own fiscal receipts."""
        import io
        df = pd.read_excel(io.BytesIO(content)) if filename.lower().endswith((".xlsx", ".xls")) else \
            pd.read_csv(io.BytesIO(content), sep=None, engine="python", dtype=str)
        cols = {}
        for canon, al in ALIASES.items():
            hit = next((c for c in df.columns if str(c).strip().lstrip("﻿").lower() in al), None)
            if hit is not None:
                cols[hit] = canon
        df = df.rename(columns=cols)
        if "date" not in df or "price" not in df or not ({"mxik", "product"} & set(df.columns)):
            raise ValueError("bad_columns")
        iso = pd.to_datetime(df.date, format="ISO8601", errors="coerce")          # 2026-11-02
        df["date"] = iso.fillna(pd.to_datetime(df.date, dayfirst=True, errors="coerce")).dt.date.astype(str)   # 02.11.2026
        df["price"] = df.price.map(_money)
        if "mxik" not in df:
            from matching import Matcher
            m = Matcher(self.products)
            df["mxik"] = [m.match(str(n), 1)[0][0] for n in df["product"]]
        df["mxik"] = df.mxik.astype(str)
        from soliq_mock import SoliqMock
        rec = SoliqMock(self.d)._read(C.RECEIPTS_CSV.name, [("retailer_stir", "==", user["stir"]),
                                                            ("date", ">=", df.date.min()), ("date", "<=", df.date.max())])
        j = df.merge(rec[["date", "mxik", "price_paid"]], on=["date", "mxik"], how="left")
        known = j.price_paid.notna()
        match = (j.price - j.price_paid).abs() <= j.price_paid * C.TOLERANCE
        mism = j[known & ~match].head(10)
        out = {"id": f"PL-{len(self.state['price_logs']) + 1:05d}", "stir": user["stir"], "file": filename,
               "rows": len(df), "products": int(df.mxik.nunique()), "from": df.date.min(), "to": df.date.max(),
               "matched_receipts": int(known.sum()), "consistent": int((known & match).sum()),
               "consistency": round(float((known & match).sum() / known.sum()), 3) if known.any() else None,
               "mismatches": _jsonable(mism[["date", "mxik", "price", "price_paid"]].to_dict("records")),
               "at": self.today.isoformat()}
        with self.lock:
            self.state["price_logs"].append(out)
            self._save()
        return out

    def price_log_template(self, stir: str) -> str:
        from soliq_mock import SoliqMock
        rec = SoliqMock(self.d)._read(C.RECEIPTS_CSV.name, [("retailer_stir", "==", stir),
                                                            ("date", ">=", (self.today - timedelta(days=30)).isoformat())])
        rec = rec.assign(product=rec.mxik.map(self.pname))[["date", "mxik", "product", "price_paid", "old_price_shown"]]
        return rec.rename(columns={"price_paid": "price", "old_price_shown": "old_price"}).sort_values(["mxik", "date"]).to_csv(index=False)

    def connect_api(self, user: dict, base_url: str, key: str) -> dict:
        if not re.match(r"^https://", base_url or "") or len(key or "") < 12:
            raise ValueError("bad_connection")
        c = {"base_url": base_url, "key_masked": key[:4] + "…" + key[-4:], "key_sha256": hashlib.sha256(key.encode()).hexdigest(),
             "scope": "read-only: prices, promotions", "status": "connected (mock: no request is sent)", "at": self.today.isoformat()}
        with self.lock:
            self.state["api_connections"][user["stir"]] = c
            self._save()
        return {k: v for k, v in c.items() if k != "key_sha256"}

    # ------------------------------------------------------------ mock OneID
    def identities(self) -> list[dict]:
        cs = self.company_stats()
        top = cs.sort_values(["confirmed_12m", "open_cases"], ascending=False).head(4).stir.tolist() + \
            cs[cs.colour == "green"].head(1).stir.tolist()
        ids = [{"id": i["id"], "role": "inspector", "name": i["name"], "detail": ", ".join(i["regions"])} for i in INSPECTORS]
        ids.append({"id": SUPERVISOR["id"], "role": "supervisor", "name": SUPERVISOR["name"], "detail": ""})
        ids += [{"id": f"biz-{s}", "role": "business", "name": self.bname[s], "detail": f"STIR {s}", "stir": s} for s in top]
        ids += [{"id": c["id"], "role": "consumer", "name": c["name"], "detail": ""} for c in CONSUMERS]
        return ids

    def oneid_authorize(self, identity_id: str) -> str:
        ident = next(i for i in self.identities() if i["id"] == identity_id)
        code = secrets.token_urlsafe(16)
        self.codes[code] = {"identity": ident, "exp": time.time() + 120}
        return code

    def oneid_token(self, code: str) -> dict:
        c = self.codes.pop(code, None)
        if not c or c["exp"] < time.time():
            raise PermissionError("bad_code")
        tok = secrets.token_urlsafe(24)
        i = c["identity"]
        user = {"id": i["id"], "role": i["role"], "name": i["name"], "stir": i.get("stir"),
                "pinfl_masked": "3" + "*" * 10 + f"{abs(hash(i['id'])) % 90 + 10}"}
        self.tokens[tok] = user
        return {"access_token": tok, "token_type": "Bearer", "user": user, "provider": "OneID (MOCK)"}
