"""Step 5: alerts for the Committee and the businesses -> data/alerts.json.

  python alerts.py [data_dir]               # build / refresh <data_dir>/alerts.json, print counts + organizers' example
  python alerts.py send <id>                # Committee sends a promotion alert to the business (data/alerts.json)
  python alerts.py respond <id> "<text>"    # the business answers
  python alerts.py close <id> "<note>"      # the Committee closes it ...
  python alerts.py escalate <id> "<note>"   # ... or escalates it

Three kinds:
- promotion  one per promotion that counts toward the trust score (signs of a violation and a rule fired).
             For the Committee and, once sent, the business:
             new -> sent_to_business -> business_responded -> closed | escalated; left unanswered past its
             response deadline (C.BUSINESS_RESPONSE_DAYS after sending) it may also go sent_to_business -> escalated
- review     the model alone flagged a promotion (no rule fired): nothing goes to the business and its trust
             score does not change; a Committee officer decides: new -> closed | escalated
- trust      Committee only: the business's trust score (with time decay) is below a C.TRUST_THRESHOLDS threshold
             (<70 warning, <50 inspection, <30 serious case). One alert for the most severe band reached; a band
             that was already handled (or a worse one) is not raised again: new -> closed | escalated
Re-running keeps every alert someone acted on exactly as it is; alerts still "new" follow the current analysis
(refreshed, or dropped when the promotion no longer qualifies). Ids are never reused.
Results are signs of a violation, never proof. Demo businesses are fictional.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import i18n
from engine import analyze, load
from trust import trust_scores

KINDS = ("promotion", "review", "trust")                # also the order in the file
PREFIX = {"promotion": "promo", "review": "review", "trust": "trust"}
AUDIENCE = {"promotion": ["committee", "business"], "review": ["committee"], "trust": ["committee"]}
STATUSES = ("new", "sent_to_business", "business_responded", "closed", "escalated")
# action -> {alert kind: statuses it may start from}; anything else is refused
TRANSITIONS = {
    "send_to_business": {"promotion": ("new",)},
    "respond": {"promotion": ("sent_to_business",)},
    "close": {"promotion": ("business_responded",), "review": ("new",), "trust": ("new",)},
    # from sent_to_business only once the response deadline has passed (checked in _act)
    "escalate": {"promotion": ("business_responded", "sent_to_business"), "review": ("new",), "trust": ("new",)},
}
RESULT = {"send_to_business": "sent_to_business", "respond": "business_responded", "close": "closed",
          "escalate": "escalated"}
ACTOR = {"send_to_business": "committee", "respond": "business", "close": "committee", "escalate": "committee"}
SEVERITY = {name: i for i, (_, name) in enumerate(C.TRUST_THRESHOLDS)}    # 0 = most severe
ABOUT = ("Simulated demo data, fictional businesses (demo). Alerts show signs of a violation, not proof; "
         "the final decision is made by the competent authority.")


class AlertError(ValueError):
    """A refused action. code -> the i18n text "alert.error.<code>"; message(lang) renders it."""

    def __init__(self, code: str, **params):
        self.code, self.params = code, params
        super().__init__(self.message("en"))

    def message(self, lang: str = i18n.DEFAULT_LANG) -> str:
        p = dict(self.params)
        if "status" in p:
            p["status"] = i18n.t(f"alert.status.{p['status']}", lang)
        if "allowed" in p:
            p["allowed"] = ", ".join(i18n.t(f"alert.status.{s}", lang) for s in p["allowed"])
        return i18n.t(f"alert.error.{self.code}", lang, **p)


# ---------------------------------------------------------------- storage
def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _clean(v):
    """A JSON-safe copy: numpy scalars -> Python, NaN/NaT -> None, dates -> ISO strings, tuples -> lists."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_clean(x) for x in v]
    if v is None or v is pd.NaT:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, date):
        return v.isoformat()
    return v


def alerts_path(data_dir=None) -> Path:
    return Path(data_dir) / C.ALERTS_JSON.name if data_dir else C.ALERTS_JSON


def load_alerts(path=None) -> dict:
    path = Path(path) if path else C.ALERTS_JSON
    if not path.exists():
        return {"id_counters": {}, "alerts": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_alerts(doc: dict, path=None) -> None:
    """Atomic write (temp file + replace): a crash never leaves half a file."""
    path = Path(path) if path else C.ALERTS_JSON
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_clean(doc), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8", newline="\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------- build
def _promotion_facts(e) -> dict:
    """What an alert says about one promotion (a row of engine.analyze)."""
    return {"business": {"stir": e.retailer_stir, "name": e.retailer_name},
            "promotion_id": e.promotion_id, "product": e.product_name, "mxik": e.mxik, "category": e.category,
            "promotion": {"start": e.start, "end": e.end, "days": e.days, "label": e.label,
                          "old_price": e.old_price, "sale_price": e.sale_price, "stated_pct": e.stated_pct,
                          "real_pct_vs_old": e.real_pct_vs_old, "min30": e.min30,
                          "real_pct_vs_min30": e.real_pct_vs_min30},
            "flags": e.flags,   # each: kind, points, numbers (prices...), evidence (receipt dates, e-invoice ids)
            "rule_score": e.rule_score, "model_p": e.model_p, "final_score": e.score, "level": e.level}


def _cand(kind: str, key: str, facts: dict) -> dict:
    return _clean({"kind": kind, "key": f"{kind}:{key}", "audience": AUDIENCE[kind], **facts})


def _merge(counters: dict, old: list[dict], cands: list[dict], now: str, stats: dict) -> list[dict]:
    """Old alerts (of the kinds in cands) + fresh candidates -> the new list (rules: module docstring)."""
    by_key = {a["key"]: a for a in old}
    out, seen = [], set()
    for c in cands:
        seen.add(c["key"])
        a = by_key.get(c["key"])
        if a is None:
            p = PREFIX[c["kind"]]
            counters[p] = counters.get(p, 0) + 1
            out.append({"id": f"{p}-{counters[p]:04d}", **c, "status": "new", "created_at": now, "updated_at": now,
                        "business_response": "", "committee_note": "",
                        "history": [{"at": now, "status": "new", "by": "system"}]})
            stats["created"] += 1
        elif a["status"] == "new" and any(a.get(k) != v for k, v in c.items()):
            a.update(c, updated_at=now)
            out.append(a)
            stats["refreshed"] += 1
        else:
            out.append(a)                       # unchanged, or already acted on: kept exactly as it is
            stats["unchanged"] += 1
    for a in old:
        if a["key"] in seen:
            continue
        if a["status"] == "new":
            stats["dropped"] += 1               # never acted on and no longer supported by the analysis
        else:
            out.append(a)
            stats["unchanged"] += 1
    return out


def build(data_dir=None, path=None, data: dict | None = None, res: pd.DataFrame | None = None
          ) -> tuple[dict, dict, pd.DataFrame]:
    """Create or refresh the alerts file from the current analysis -> (document, what changed, trust table).

    data / res: the already loaded data and engine.analyze(data), so a caller (app.py) does not compute them twice.
    """
    path = Path(path) if path else alerts_path(data_dir)
    data = data if data is not None else load(data_dir)
    res, as_of = (res if res is not None else analyze(data)), data["receipts"].date.max()
    tr = trust_scores(res, data["businesses"], as_of=as_of)
    doc, now = load_alerts(path), _now()
    counters = dict(doc.get("id_counters", {}))
    stats = dict.fromkeys(("created", "refreshed", "unchanged", "dropped"), 0)

    ranked = res.sort_values(["score", "retailer_name", "start"], ascending=[False, True, True], kind="stable")
    signs, rule = ranked.level != "ok", ranked.flag_kinds != ""
    cands = [_cand("promotion", e.promotion_id, _promotion_facts(e)) for e in ranked[signs & rule].itertuples()]
    cands += [_cand("review", e.promotion_id, {**_promotion_facts(e), "reason": "model_only"})
              for e in ranked[signs & ~rule].itertuples()]
    alerts = _merge(counters, [a for a in doc["alerts"] if a["kind"] != "trust"], cands, now, stats)

    alert_of = {a["key"].split(":", 1)[1]: a["id"] for a in alerts if a["kind"] == "promotion"}  # promotion id
    old_trust = [a for a in doc["alerts"] if a["kind"] == "trust"]
    tcands = []
    for r in tr[tr.promotions > 0].itertuples():
        band = next(((thr, name) for thr, name in C.TRUST_THRESHOLDS if r.trust_score < thr), None)
        if band is None:
            continue
        thr, name = band
        if any(a["business"]["stir"] == r.stir and a["status"] != "new" and SEVERITY[a["band"]] <= SEVERITY[name]
               for a in old_trust):
            continue                            # this band, or a worse one, was already handled
        pids = [x["promotion_id"] for x in r.counted_promotions]
        tcands.append(_cand("trust", f"{r.stir}:{name}", {
            "business": {"stir": r.stir, "name": r.name}, "band": name, "threshold": thr,
            "trust_score": int(r.trust_score), "trust_no_decay": int(r.trust_no_decay), "trust_level": r.trust_level,
            "as_of": as_of.date(), "promotion_ids": pids, "alert_ids": [alert_of[p] for p in pids if p in alert_of]}))
    alerts += _merge(counters, old_trust, tcands, now, stats)

    changed = stats["created"] or stats["refreshed"] or stats["dropped"]
    doc = {"about": ABOUT, "as_of": as_of.date(), "generated_at": now if changed else doc.get("generated_at", now),
           "id_counters": counters, "alerts": sorted(alerts, key=lambda a: (KINDS.index(a["kind"]), a["id"]))}
    save_alerts(doc, path)
    return _clean(doc), stats, tr


# ---------------------------------------------------------------- actions (with status checks)
def response_due(a: dict) -> date | None:
    """Last day the business may answer a sent promotion alert: stored when sent (else derived from the history)."""
    if a.get("response_due"):
        return date.fromisoformat(a["response_due"])
    sent = [h["at"] for h in a.get("history", []) if h["status"] == "sent_to_business"]
    return datetime.fromisoformat(sent[-1]).date() + timedelta(days=C.BUSINESS_RESPONSE_DAYS) if sent else None


def deadline_passed(a: dict, today: date | None = None) -> bool:
    """Sent to the business and still unanswered after its response deadline (the due day itself still counts)."""
    due = response_due(a)
    if a.get("status") != "sent_to_business" or due is None:
        return False
    return (today or datetime.now().astimezone().date()) > due


def _refusal(action: str, a: dict, today: date | None = None) -> AlertError | None:
    """Why the action is not allowed on this alert now (None = allowed): kind, status and response deadline."""
    allowed = TRANSITIONS[action].get(a["kind"])
    if allowed is None:
        return AlertError("committee_only", id=a["id"])
    if a["status"] not in allowed:
        return AlertError("bad_status", id=a["id"], status=a["status"], allowed=allowed)
    if action == "escalate" and a["status"] == "sent_to_business" and not deadline_passed(a, today):
        due = response_due(a)
        return AlertError("deadline_not_passed", id=a["id"], due=due.isoformat() if due else "-")
    return None


def allowed_actions(a: dict, by: str | None = None, today: date | None = None) -> list[str]:
    """Actions accepted on this alert now (by = "committee" / "business": only that actor's), e.g. for UI buttons."""
    return [x for x in TRANSITIONS if (by is None or ACTOR[x] == by) and _refusal(x, a, today) is None]


def _act(action: str, alert_id: str, path=None, text: str | None = None) -> dict:
    path = Path(path) if path else C.ALERTS_JSON
    doc = load_alerts(path)
    a = next((x for x in doc["alerts"] if x["id"] == alert_id), None)
    if a is None:
        raise AlertError("unknown_id", id=alert_id)
    refusal = _refusal(action, a)
    if refusal is not None:
        raise refusal
    text = (text or "").strip()
    if action == "respond" and not text:
        raise AlertError("empty_response", id=alert_id)
    now, extra = _now(), {}
    if action == "send_to_business":
        due = datetime.fromisoformat(now).date() + timedelta(days=C.BUSINESS_RESPONSE_DAYS)
        a["response_due"] = due.isoformat()       # fixed when sent: a later config change does not move it
    elif action == "respond":
        a["business_response"] = text
    elif action in ("close", "escalate"):
        a["committee_note"] = text
        if a["status"] == "sent_to_business":     # only escalate gets here: no answer by the deadline
            extra["reason"] = "no_response_by_deadline"
    a.update(status=RESULT[action], updated_at=now)
    a["history"].append({"at": now, "status": a["status"], "by": ACTOR[action], **extra,
                         **({"text": text} if text else {})})
    save_alerts(doc, path)
    return a


def send_to_business(alert_id: str, path=None) -> dict:
    """Committee -> business: a promotion alert in status new becomes visible to the business."""
    return _act("send_to_business", alert_id, path)


def respond(alert_id: str, text: str, path=None) -> dict:
    """The business answers a promotion alert that was sent to it."""
    return _act("respond", alert_id, path, text)


def close(alert_id: str, note: str, path=None) -> dict:
    """Committee closes: a promotion alert after the business responded; a review or trust alert while new."""
    return _act("close", alert_id, path, note)


def escalate(alert_id: str, note: str, path=None) -> dict:
    """Committee escalates: as close, plus a promotion alert left unanswered past its response deadline."""
    return _act("escalate", alert_id, path, note)


# ---------------------------------------------------------------- report
def organizers_example(data_dir=None) -> str | None:
    """STIR of the business with the organizers' example in demo_truth.csv (the hand-made demo set), if any."""
    p = (Path(data_dir) if data_dir else C.DATA_DIR) / C.DEMO_TRUTH_CSV.name
    if not p.exists():
        return None
    t = pd.read_csv(p, dtype={"retailer_stir": str})
    hit = t.loc[t.scenario == "organizers_example", "retailer_stir"]
    return hit.iloc[0] if len(hit) else None


def _money(v) -> str:
    return "-" if v is None else f"{v:,.0f}".replace(",", " ")


def print_alert(a: dict, lang: str = "en") -> None:
    kind, status = i18n.t(f"alert.kind.{a['kind']}", lang), i18n.t(f"alert.status.{a['status']}", lang)
    due = response_due(a) if a["status"] == "sent_to_business" else None
    if due:
        status += " | " + i18n.t("alert.deadline_passed" if deadline_passed(a) else "alert.response_due", lang,
                                 due=due.isoformat())
    if a["kind"] == "trust":
        print(f"  {a['id']}  [{kind} | {status}]  "
              + i18n.t(f"threshold.{a['band']}", lang, score=a["trust_score"], threshold=a["threshold"])
              + f"  Promotions: {', '.join(a['alert_ids']) or '-'}")
        return
    p = a["promotion"]
    print(f"  {a['id']}  [{kind} | {status}]  {a['product']} (mxik {a['mxik']}), {p['start']}..{p['end']}: "
          f"old price {_money(p['old_price'])} -> {_money(p['sale_price'])} so'm, label {p['label'] or '-'}")
    mp = "-" if a["model_p"] is None else f"{a['model_p']:.3f}"
    print(f"      rule score {a['rule_score']}, model p {mp}, final score {a['final_score']} ({a['level']}); "
          f"promotion {a['promotion_id']}")
    for f in a["flags"]:
        title, detail = i18n.explain_flag(f, lang)
        ev = f["evidence"]
        print(f"      - {title} (+{f['points']:g}): {detail}")
        print(f"        evidence: receipts {', '.join(ev['receipt_dates']) or '-'}; "
              f"e-invoices {', '.join(ev['einvoice_ids']) or '-'}")
    if a["kind"] == "review":
        print("      " + i18n.t("alert.review", lang, p="-" if a["model_p"] is None else f"{a['model_p']:.0%}"))


def report(doc: dict, stats: dict, tr: pd.DataFrame, path: Path, focus: str | None) -> None:
    alerts = doc["alerts"]
    df = pd.DataFrame([{"stir": a["business"]["stir"], "kind": a["kind"], "status": a["status"]}
                       for a in alerts], columns=["stir", "kind", "status"])
    print(f"{path} (as of {doc['as_of']}): {len(alerts)} alerts: "
          + ", ".join(f"{k} {int((df.kind == k).sum())}" for k in KINDS))
    print("this run:", ", ".join(f"{k} {v}" for k, v in stats.items()))
    if df.empty:
        return
    per_biz = pd.crosstab(df.stir, df.kind).reindex(columns=list(KINDS), fill_value=0)
    per_biz["total"] = per_biz.sum(axis=1)
    per_biz["trust_score"] = per_biz.index.map(dict(zip(tr.stir, tr.trust_score))).astype("Int64")
    band = {a["business"]["stir"]: a["band"] for a in alerts if a["kind"] == "trust"}
    per_biz["trust_band"] = per_biz.index.map(lambda s: band.get(s, "-"))
    per_biz["business"] = per_biz.index.map(dict(zip(tr.stir, tr.name)))
    print("\nalerts per business:")
    print(per_biz.sort_values(["total", "trust_score"], ascending=[False, True]).to_string())
    statuses = [s for s in STATUSES if s in set(df.status)]
    per_status = pd.crosstab(df.status, df.kind).reindex(index=statuses, columns=list(KINDS), fill_value=0)
    per_status["total"] = per_status.sum(axis=1)
    print("\nalerts per status:")
    print(per_status.to_string())
    sent = [a for a in alerts if a["status"] == "sent_to_business"]
    if sent:
        late = [a["id"] for a in sent if deadline_passed(a)]
        print(f"sent to the business: {len(sent)}; no answer within {C.BUSINESS_RESPONSE_DAYS} days "
              f"(deadline passed, may be escalated): {', '.join(late) or '-'}")

    stir = focus or tr.stir.iloc[0]
    row = tr[tr.stir == stir].iloc[0]
    print(f"\n{'organizers example' if focus else 'lowest trust'} business: {row['name']} ({stir})")
    print("  " + " | ".join(i18n.explain_trust(row, "en")))
    mine = [a for a in alerts if a["business"]["stir"] == stir]
    for a in mine:
        print_alert(a)
    for a in (x for x in mine if x["kind"] == "trust"):
        for lang in ("uz", "ru"):
            status = i18n.t(f"alert.status.{a['status']}", lang)
            print(f"  [{lang}] {a['id']} {status}: "
                  + i18n.t(f"threshold.{a['band']}", lang, score=a["trust_score"], threshold=a["threshold"]))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    actions = {"send": (send_to_business, 1), "respond": (respond, 2), "close": (close, 2), "escalate": (escalate, 2)}
    if args and args[0] in actions:
        fn, n = actions[args[0]]
        if len(args) != n + 1:
            sys.exit(__doc__.split("\n\n")[1])
        try:
            a = fn(*args[1:])
        except AlertError as e:
            sys.exit(f"refused: {e}")
        print(f"{a['id']}: {a['status']}")
        return
    data_dir = args[0] if args else None
    path = alerts_path(data_dir)
    doc, stats, tr = build(data_dir, path)
    report(doc, stats, tr, path, organizers_example(data_dir))


if __name__ == "__main__":
    main()
