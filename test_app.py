"""Step 7 checks: every endpoint of app.py through FastAPI's TestClient, with a short JSON sample of each.

  python test_app.py            # demo data (data/), plus the TEST set (data/test) if it exists

Works on temporary copies of the alerts files, so the committed data/alerts.json is never changed (checked at the
end). Needs httpx (requirements.txt). Demo data is simulated; results are signs of a violation, never proof.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

import alerts as A
import app as api
import config as C
import i18n

COMMITTEE = {"X-Role": "committee"}
SIGNS = ("critical", "serious", "warning")


def as_business(stir: str) -> dict:
    return {"X-Role": "business", "X-Stir": stir}


def organizers_example() -> tuple[str, str, str]:
    """(STIR, MXIK, yyyymmdd start) of the organizers' example in data/demo_truth.csv (the kettle)."""
    t = pd.read_csv(C.DEMO_TRUTH_CSV, dtype=str)
    row = t[t.scenario == "organizers_example"].iloc[0]
    return row.retailer_stir, row.mxik, row.start.replace("-", "")


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def trim(v, n: int = 2, values: int = 6, chars: int = 170):
    """A short copy for printing: lists of objects cut to n items, lists of values to `values`, long strings cut."""
    if isinstance(v, dict):
        return {k: trim(x, n, values, chars) for k, x in v.items()}
    if isinstance(v, list):
        limit = values if v and not isinstance(v[0], (dict, list)) else n
        out = [trim(x, n, values, chars) for x in v[:limit]]
        return out + [f"... {len(v) - limit} more"] if len(v) > limit else out
    if isinstance(v, str) and len(v) > chars:
        return v[:chars] + "..."
    return v


def show(title: str, obj, **kw) -> None:
    print(f"\n--- {title}")
    print(json.dumps(trim(obj, **kw), ensure_ascii=False, indent=1))


class Client:
    """TestClient wrapper: every call checks the HTTP status (expect=...)."""

    def __init__(self, c: TestClient):
        self.c = c

    def get(self, path, headers=None, expect=200, **params):
        r = self.c.get(path, headers=headers or {}, params=params)
        assert r.status_code == expect, (path, params, r.status_code, r.text[:400])
        return r

    def json(self, path, headers=None, expect=200, **params):
        return self.get(path, headers, expect, **params).json()

    def post(self, path, headers=None, expect=200, body=None, **params):
        r = self.c.post(path, headers=headers or {}, params=params, json=body)
        assert r.status_code == expect, (path, body, r.status_code, r.text[:400])
        return r.json()


# ---------------------------------------------------------------- checks
def check_login(c: Client, stir: str) -> None:
    for lang in i18n.LANGS:
        e = c.json("/api/overview", expect=401, lang=lang)
        assert e["error"] == "login_required"
        print(f"  no login [{lang}] 401: {e['message']}")
    assert c.json("/api/overview", {"X-Role": "boss"}, expect=401)["error"] == "unknown_role"
    assert c.json("/api/me", {"X-Role": "business"}, expect=401)["error"] == "stir_required"
    assert c.json("/api/me", as_business("900000000"), expect=401)["error"] == "unknown_business"
    assert c.json("/api/overview", as_business(stir), expect=403)["error"] == "committee_required"
    assert c.json("/api/me", COMMITTEE, expect=403)["error"] == "business_required"
    c.get("/api/overview", role="committee")                    # query parameters work too
    c.get("/api/me", role="business", stir=stir)
    c.get(f"/api/business/{stir}", role="committee")            # the path STIR and the login STIR do not clash
    print("  401 / 403 for every wrong login; headers (X-Role, X-Stir) and ?role=&stir= both work")


def check_overview(c: Client) -> dict:
    o = c.json("/api/overview", COMMITTEE, lang="en")
    tot = o["totals"]
    assert tot["flagged"] == sum(x["count"] for x in o["levels"] if x["level"] != "ok")
    assert tot["flagged"] == tot["with_rule_evidence"] + tot["model_only"]
    assert o["flagged_share"] == round(tot["flagged"] / tot["promotions"], 3)
    assert sum(x["count"] for x in o["alerts"]["by_status"]) == o["alerts"]["total"]
    assert sum(x["count"] for x in o["trust_levels"]) == tot["businesses"]
    assert o["data"]["simulated"] and o["models"]["loaded"]
    show("GET /api/overview?lang=en", o, n=5)
    return o


def check_businesses(c: Client, stir: str) -> list[dict]:
    rows = c.json("/api/businesses", COMMITTEE, lang="en")["businesses"]
    ranked = [x for x in rows if x["rank"] is not None]
    assert [x["rank"] for x in ranked] == list(range(1, len(ranked) + 1))
    assert [x["trust_score"] for x in ranked] == sorted(x["trust_score"] for x in ranked)
    assert all(x["trust_level"] == "not_assessed" and x["trust_score"] is None for x in rows if x["rank"] is None)
    show("GET /api/businesses?lang=en (first 2 of %d)" % len(rows), {"businesses": rows}, n=2)
    d = c.json(f"/api/business/{stir}", COMMITTEE, lang="en")
    lost = sum(x["trust_points"] for x in d["lowered_by"])
    assert abs(lost - (100 - d["business"]["trust_score"])) <= 0.1 * len(d["lowered_by"]) + 1e-9
    assert d["alerts"] and all(a["business"]["stir"] == stir for a in d["alerts"])
    assert {x["promotion_id"] for x in d["lowered_by"]} <= {p["promotion_id"] for p in d["promotions"]}
    show(f"GET /api/business/{stir}?lang=en", {k: v for k, v in d.items() if k != "alerts"}
         | {"alerts": [a["id"] for a in d["alerts"]]}, n=2)
    assert c.json("/api/business/900000000", COMMITTEE, expect=404)["error"] == "unknown_business"
    return rows


def check_alerts(c: Client, stir: str, name_part: str) -> int:
    al = c.json("/api/alerts", COMMITTEE, lang="en")
    assert al["count"] == al["total"] > 0
    for a in al["alerts"]:
        assert a["status_label"] and a["kind_label"] and isinstance(a["actions"], list)
        assert all(f["title"] and f["detail"] for f in a.get("flags", []))
    cases = [({"status": "new"}, lambda a: a["status"] == "new"),
             ({"kind": "trust,review"}, lambda a: a["kind"] in ("trust", "review")),
             ({"level": "critical"}, lambda a: (a.get("level") or a.get("band")) == "critical"),
             ({"level": "serious_case"}, lambda a: a.get("band") == "serious_case"),
             ({"business": stir}, lambda a: a["business"]["stir"] == stir),
             ({"business": name_part}, lambda a: name_part in a["business"]["name"].lower())]
    for params, ok in cases:
        got = c.json("/api/alerts", COMMITTEE, **params)
        assert got["count"] > 0 and all(ok(a) for a in got["alerts"]), params
    print("  filters status / kind / level (risk level or trust band) / business (STIR or name) OK")
    show("GET /api/alerts?lang=en (first alert)", al, n=1)
    show("GET /api/alerts?kind=trust&lang=ru (first)", c.json("/api/alerts", COMMITTEE, kind="trust", lang="ru"),
         n=1)
    return al["total"]


def check_promotion(c: Client, promo_id: str) -> None:
    p = c.json(f"/api/promotion/{promo_id}", COMMITTEE, lang="en")
    ch = p["chart"]
    assert [s["key"] for s in ch["series"]] == list(i18n.CHART_SERIES)
    assert all(len(s["values"]) == len(ch["dates"]) for s in ch["series"])
    i = ch["dates"].index(p["start"])
    on_start = {s["key"]: s["values"][i] for s in ch["series"]}
    assert on_start["min30"] == round(p["min30"]) and on_start["old_price"] == round(p["old_price"])
    assert on_start["old_price"] is not None and ch["series"][1]["values"][i - 1] is None    # old price on promo days
    assert p["final_score"] == p["score"] and p["model"]["available"] and p["model"]["confidence_label"]
    assert all(f["title"] and f["detail"] and f["evidence"] for f in p["flags"])
    assert p["evidence"]["einvoices"] and all(x["buyer"]["stir"] == p["retailer_stir"]
                                             for x in p["evidence"]["einvoices"])
    print(f"  chart {ch['dates'][0]}..{ch['dates'][-1]} ({len(ch['dates'])} days); on the start day: {on_start}")
    show(f"GET /api/promotion/{promo_id}?lang=en", p, n=2)
    assert c.json("/api/promotion/nope", COMMITTEE, expect=404)["error"] == "unknown_promotion"


def check_chain(c: Client, mxik: str, stir: str) -> None:
    ch = c.json(f"/api/chain/{mxik}", COMMITTEE, lang="en")
    assert [lv["role"] for lv in ch["levels"]] == list(i18n.BUSINESS_ROLES)
    path = next(x for x in ch["paths"] if x["steps"][-1]["stir"] == stir)
    assert [s["role"] for s in path["steps"]] == list(i18n.BUSINESS_ROLES)
    whole, shop = path["steps"][1], path["steps"][2]
    assert abs(shop["markup_pct"] - (shop["price"] / (1 + C.VAT_RATE) / whole["price"] - 1) * 100) < 1
    for x in ch["paths"]:
        print("  " + " -> ".join(f"{s['name']} {s['price']:,.0f}".replace(",", " ")
                                 + ("" if s["markup_pct"] is None else f" (+{s['markup_pct']}%)") for s in x["steps"]))
    show(f"GET /api/chain/{mxik}?lang=en", ch, n=1)
    assert c.json("/api/chain/123", COMMITTEE, expect=404)["error"] == "unknown_product"


def check_models(c: Client, application, tmp: Path) -> None:
    m = c.json("/api/models", COMMITTEE, lang="en")
    assert [x["set"] for x in m["comparison"]] == list(i18n.MODEL_SETS)
    used = [r for x in m["comparison"] for r in x["rows"] if r["used"]]
    assert len(used) == 3 and all(0 <= r["f1"] <= 1 for r in used) and "SIMULATED" in m["note"]
    for x in m["comparison"]:
        print(f"  {x['label']}: " + "; ".join(f"{r['label']} F1 {r['f1']}" for r in x["rows"]))
    show("GET /api/models?lang=ru", c.json("/api/models", COMMITTEE, lang="ru"), n=5)
    st = application.state.ctx
    keep, st.report_path = st.report_path, tmp / "no_report.md"
    e = c.json("/api/models", COMMITTEE, expect=404, lang="en")
    st.report_path = keep
    assert e["error"] == "no_models"
    print("  without models/report.md:", e["message"])


def check_me(c: Client, stir: str, committee_trust: int) -> None:
    me = c.json("/api/me", as_business(stir), lang="en")
    assert me["business"]["trust_score"] == committee_trust
    assert "model_only" not in me["business"] and "band" not in me["business"]
    assert me["alerts"]["total"] == 0 and all(x["alert"] is None for x in me["lowered_by"])   # nothing sent yet
    assert not any(set(x["flag_kinds"]) & set(api.MODEL_FLAGS) for x in me["lowered_by"]), "model-only signs stay hidden"
    show("GET /api/me?lang=en (business, before anything was sent)", me, n=1)


def check_workflow(c: Client, alerts_path: Path, stir: str, other: str, promo_id: str) -> None:
    today = datetime.now().astimezone().date()
    biz = as_business(stir)
    aid = c.json(f"/api/promotion/{promo_id}", COMMITTEE)["alert"]["id"]
    assert c.json("/api/me/alerts", biz)["count"] == 0, "nothing is visible before the Committee sends it"
    assert c.post(f"/api/alerts/{aid}/escalate", COMMITTEE, 409, {"note": "x"})["error"] == "bad_status"
    a = c.post(f"/api/alerts/{aid}/send", COMMITTEE, lang="en")
    assert a["status"] == "sent_to_business" and not a["deadline_passed"] and a["actions"] == []
    assert a["response_due"] == (today + timedelta(days=C.BUSINESS_RESPONSE_DAYS)).isoformat()
    show(f"POST /api/alerts/{aid}/send?lang=en", {k: a[k] for k in ("id", "status", "status_label", "response_due",
                                                                    "deadline_passed", "deadline_text", "actions")})
    e = c.post(f"/api/alerts/{aid}/escalate", COMMITTEE, 409, {"note": "no answer"}, lang="ru")
    assert e["error"] == "deadline_not_passed"
    print(f"  escalate before the deadline -> 409: {e['message']}")

    mine = c.json("/api/me/alerts", biz, lang="en")
    assert mine["count"] == 1 and [x["action"] for x in mine["alerts"][0]["actions"]] == ["respond"]
    assert "committee_note" not in mine["alerts"][0] and mine["alerts"][0]["deadline_text"].startswith("Response due")
    assert "model_p" not in mine["alerts"][0], "the model's probability stays with the Committee"
    assert not {f["kind"] for f in mine["alerts"][0]["flags"]} & set(api.MODEL_FLAGS), "model-only signs stay hidden"
    show("GET /api/me/alerts?lang=en (business)", mine, n=1)
    assert c.json("/api/me/alerts", as_business(other))["count"] == 0
    assert c.post(f"/api/me/alerts/{aid}/respond", as_business(other), 404, {"text": "not mine"})["error"] == "unknown_id"
    e = c.post(f"/api/me/alerts/{aid}/respond", biz, 422, {"text": "   "}, lang="uz")
    assert e["error"] == "empty_response"
    print(f"  another business -> 404; empty answer -> 422: {e['message']}")
    r = c.post(f"/api/me/alerts/{aid}/respond", biz, body={"text": "Narx yorlig'i xato edi, tuzatildi."}, lang="en")
    assert r["status"] == "business_responded" and r["business_response"].startswith("Narx")
    show(f"POST /api/me/alerts/{aid}/respond?lang=en", {k: r[k] for k in ("id", "status", "status_label",
                                                                          "business_response", "actions", "history")})
    cl = c.post(f"/api/alerts/{aid}/close", COMMITTEE, body={"note": "Internal: re-check in a month."}, lang="en")
    assert cl["status"] == "closed" and cl["committee_note"].startswith("Internal")
    seen = c.json("/api/me/alerts", biz)["alerts"][0]
    assert seen["status"] == "closed" and "committee_note" not in seen
    assert not any("text" in h for h in seen["history"] if h["by"] == "committee")
    print(f"  {aid}: new -> sent_to_business -> business_responded -> closed; the business never sees the "
          "Committee's note")

    # response deadline: the business's next alert is sent, then 11 days pass (its due date is moved into the past
    # on disk; the app re-reads the changed file)
    aid2 = next(x["alert"]["id"] for x in c.json(f"/api/business/{stir}", COMMITTEE)["promotions"]
                if x["alert"] and x["alert"]["kind"] == "promotion" and x["alert"]["status"] == "new")
    c.post(f"/api/alerts/{aid2}/send", COMMITTEE)
    doc = A.load_alerts(alerts_path)
    for x in doc["alerts"]:
        if x["id"] == aid2:
            x["response_due"] = (today - timedelta(days=1)).isoformat()
    A.save_alerts(doc, alerts_path)
    late = next(x for x in c.json("/api/alerts", COMMITTEE, status="sent_to_business", lang="en")["alerts"]
                if x["id"] == aid2)
    assert late["deadline_passed"] and late["deadline_text"].startswith("Deadline passed")
    assert [x["action"] for x in late["actions"]] == ["escalate"]
    print(f"  {aid2}: {late['status_label']} | {late['deadline_text']} -> actions {late['actions']}")
    es = c.post(f"/api/alerts/{aid2}/escalate", COMMITTEE, body={"note": "No answer within 10 days."}, lang="en")
    assert es["status"] == "escalated" and es["history"][-1].get("reason") == "no_response_by_deadline"

    tid = c.json("/api/alerts", COMMITTEE, kind="trust", business=stir)["alerts"][0]["id"]
    assert c.post(f"/api/alerts/{tid}/send", COMMITTEE, 409)["error"] == "committee_only"
    e = c.post(f"/api/alerts/{tid}/close", COMMITTEE, 422, {"note": "x" * (api.TEXT_MAX + 1)}, lang="en")
    assert e["error"] == "bad_request"
    assert c.post(f"/api/alerts/{tid}/escalate", COMMITTEE, body={"note": "Open a case."})["status"] == "escalated"
    assert c.post("/api/alerts/promo-9999/send", COMMITTEE, 404)["error"] == "unknown_id"
    statuses = {x["id"]: x["status"] for x in A.load_alerts(alerts_path)["alerts"]}
    assert (statuses[aid], statuses[aid2], statuses[tid]) == ("closed", "escalated", "escalated")
    print(f"  {aid2} escalated after the deadline; {tid} (trust) cannot be sent, escalated; unknown id -> 404; "
          "note too long -> 422")


def check_export(c: Client, n_alerts: int, n_promotions: int) -> None:
    r = c.get("/api/export.csv", COMMITTEE, lang="ru")
    assert r.content[:3] == b"\xef\xbb\xbf" and r.headers["content-type"].startswith("text/csv")
    assert r.headers["content-disposition"].startswith("attachment")
    text = r.content.decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text)))
    assert len(rows) == n_alerts and list(rows[0]) == api.ALERT_CSV
    print(f"--- GET /api/export.csv?lang=ru ({r.headers['content-disposition']}): UTF-8 BOM, {len(rows)} rows")
    for line in text.splitlines()[:3]:
        print("  " + (line[:230] + "..." if len(line) > 230 else line))
    trust = list(csv.DictReader(io.StringIO(c.get("/api/export.csv", COMMITTEE, kind="trust").content
                                            .decode("utf-8-sig"))))
    assert trust and all(x["kind"] == "trust" for x in trust)
    p = c.get("/api/export.csv", COMMITTEE, what="promotions", lang="en")
    prow = list(csv.DictReader(io.StringIO(p.content.decode("utf-8-sig"))))
    assert len(prow) == n_promotions and list(prow[0]) == api.PROMO_CSV
    assert [int(x["score"]) for x in prow] == sorted((int(x["score"]) for x in prow), reverse=True)
    print(f"--- GET /api/export.csv?what=promotions: {len(prow)} rows, riskiest first; first row:")
    print("  " + p.content.decode("utf-8-sig").splitlines()[1][:230])
    assert c.json("/api/export.csv", COMMITTEE, expect=422, what="nope")["error"] == "bad_request"
    semi = c.get("/api/export.csv", COMMITTEE, what="promotions", sep=";").content.decode("utf-8-sig")
    assert list(csv.DictReader(io.StringIO(semi), delimiter=";"))[0]["score"] == prow[0]["score"]
    print(f"  ?sep=; -> header: {semi.splitlines()[0][:80]}...")
    assert c.json("/api/export.csv", COMMITTEE, expect=422, sep="|")["error"] == "bad_request"


def check_promotions(c: Client, promo_id: str) -> None:
    ps = c.json("/api/promotions", COMMITTEE, lang="en")
    scores = [x["score"] for x in ps["promotions"]]
    assert ps["count"] == ps["total"] and scores == sorted(scores, reverse=True)
    top = ps["promotions"][0]
    f = c.json("/api/promotions", COMMITTEE, level="critical,serious", business=top["retailer_name"][:5],
               category=top["category"], q=top["product_name"][:4].lower())
    assert promo_id in {x["promotion_id"] for x in ps["promotions"]} and f["count"] >= 1
    assert all(x["level"] in ("critical", "serious") and x["category"] == top["category"] for x in f["promotions"])
    print(f"  {ps['count']} promotions, riskiest first ({scores[:4]}...); filters {f['filters']} -> {f['count']}")
    u = c.json("/api/ui", lang="ru")
    assert u["simulated"] and u["receipt_examples"] and u["logins"][0] == {"role": "committee"}
    assert {x["role"] for x in u["logins"][1:]} == {"business"} and all(x["business_role"] for x in u["logins"][1:])
    assert all(k.startswith(api.UI_TEXT_PREFIXES) for k in u["texts"]) and "ui.title" in u["texts"]
    print(f"  /api/ui?lang=ru: {len(u['texts'])} texts, {len(u['logins'])} demo logins, examples {u['receipt_examples']}")


def check_receipt(c: Client, receipt_id: str) -> None:
    for lang in i18n.LANGS:
        r = c.json(f"/api/receipt/{receipt_id}", lang=lang)          # no login: customers
        print(f"  [{lang}] {r['verdict_label']} | {r['lines'][0]['headline']}")
    r = c.json(f"/api/receipt/{receipt_id}", lang="en")
    line = r["lines"][0]
    assert r["verdict"] in SIGNS and line["real_pct"] <= 1 and len(r["advice"]) == 3 and r["disclaimer"]
    assert {f["kind"] for f in line["flags"]} <= set(api.PUBLIC_FLAGS)
    assert all(set(f) == {"kind", "title", "detail"} for f in line["flags"]) and line["restricted_note"]
    dumped = json.dumps(r, ensure_ascii=False)
    assert "100 000" not in dumped and "100000" not in dumped and "EF-" not in dumped   # no purchase cost / e-invoice
    show(f"GET /api/receipt/{receipt_id}?lang=en", r, n=3)
    nf = c.json("/api/receipt/R-1-20260101-1", expect=404, lang="en")
    examples = nf["examples"]
    print(f"  unknown receipt -> 404: {nf['message']} examples {examples}")
    honest, plain = c.json(f"/api/receipt/{examples[1]}", lang="en"), c.json(f"/api/receipt/{examples[-1]}", lang="en")
    assert honest["verdict"] == "ok" and not honest["advice"] and honest["lines"][0].get("real_text")
    assert plain["verdict"] == "no_discount" and plain["lines"][0]["verdict_label"] == "No discount"
    print(f"  honest promotion: {honest['verdict_label']} | {honest['lines'][0]['headline']} | "
          f"{honest['lines'][0]['real_text']}")
    print(f"  no discount: {plain['verdict_label']}")
    assert c.json(f"/api/receipt/{receipt_id.lower()}")["receipt_id"] == receipt_id
    other_product = receipt_id.rsplit("-", 1)[0] + "-" + "1" * 17          # same shop and day, unknown MXIK
    assert c.json(f"/api/receipt/{other_product}", expect=404)["error"] == "unknown_receipt"
    assert c.json("/api/receipt/R-917954603-20261340-1", expect=404)["error"] == "unknown_receipt"   # no such date


def check_languages_and_errors(c: Client, promo_id: str) -> None:
    titles = {lang: c.json(f"/api/promotion/{promo_id}", COMMITTEE, lang=lang)["flags"][0]["title"]
              for lang in i18n.LANGS}
    assert len(set(titles.values())) == 3
    fallback = c.json(f"/api/promotion/{promo_id}", COMMITTEE, lang="xx")["flags"][0]["title"]
    assert fallback == titles[i18n.DEFAULT_LANG]
    print(f"  first flag title: {titles}; ?lang=xx -> {i18n.DEFAULT_LANG}")
    for lang in i18n.LANGS:
        print(f"  [{lang}] 404: {c.json('/api/nope', COMMITTEE, expect=404, lang=lang)['message']}")
    r = c.c.post("/api/overview", headers=COMMITTEE, params={"lang": "en"})
    assert r.status_code == 405 and r.json()["error"] == "method_not_allowed"
    r = c.c.post("/api/alerts/promo-0001/close", headers={**COMMITTEE, "Content-Type": "application/json"},
                 content="{not json", params={"lang": "en"})
    assert r.status_code == 422 and r.json()["error"] == "bad_request"
    print(f"  405: {c.c.post('/api/overview', headers=COMMITTEE, params={'lang': 'en'}).json()['message']} | "
          f"422: {r.json()['message']}")


def check_home(c: Client, application, tmp: Path) -> None:
    r = c.get("/", lang="ru")
    index = C.STATIC_DIR / "index.html"
    if index.is_file():
        assert r.content == index.read_bytes()
        print("  / serves static/index.html")
    else:
        assert "static/index.html" in r.text and "/docs" in r.text
        print("  static/index.html not built yet -> / shows:", re.sub(r"<[^>]+>", " ", r.text).split("</h1>")[-1]
              .replace("Chegirma Detektor  ", "", 1).strip()[:160])
    sd = tmp / "static"
    sd.mkdir()
    (sd / "index.html").write_text("<!DOCTYPE html><title>t</title>frontend", encoding="utf-8")
    keep, application.state.static_dir = application.state.static_dir, sd
    r = c.get("/")
    application.state.static_dir = keep
    assert r.text.endswith("frontend") and r.headers["content-type"].startswith("text/html")
    print("  with a static/index.html it is served as is")


def check_missing_data(tmp: Path) -> None:
    empty = tmp / "empty"
    empty.mkdir()
    with TestClient(api.create_app(data_dir=empty)) as tc:
        c = Client(tc)
        for lang in i18n.LANGS:
            e = c.json("/api/overview", COMMITTEE, expect=503, lang=lang)
            assert e["error"] == "data_missing" and all(n in e["message"] for n in api.DATA_FILES)
            print(f"  [{lang}] 503: {e['message']}")
        assert c.json("/api/receipt/R-1-20260101-1", expect=503)["error"] == "data_missing"
        c.get("/")                                          # the page itself still loads
    assert not (empty / "alerts.json").exists()


def check_test_set(tmp: Path) -> None:
    d = C.DATA_DIR / "test"
    if not (d / C.RECEIPTS_CSV.name).is_file():
        print("  data/test not found (python train.py makes it): skipped")
        return
    t0 = time.time()
    with TestClient(api.create_app(data_dir=d, alerts_path=tmp / "test_alerts.json")) as tc:
        c = Client(tc)
        o = c.json("/api/overview", COMMITTEE, lang="en")
        kinds = {x["kind"]: x["count"] for x in o["alerts"]["by_kind"]}
        print(f"  startup {time.time() - t0:.1f} s; {o['totals']['promotions']} promotions, flagged "
              f"{o['flagged_share']:.1%}; alerts {kinds}; trust levels "
              f"{ {x['level']: x['count'] for x in o['trust_levels']} }")
        reviews = c.json("/api/alerts", COMMITTEE, kind="review", lang="en")["alerts"]
        assert len(reviews) == kinds["review"] > 0
        r0 = reviews[0]
        assert [x["action"] for x in r0["actions"]] == ["close", "escalate"] and "no rule fired" in r0["message"]
        assert c.post(f"/api/alerts/{r0['id']}/send", COMMITTEE, 409)["error"] == "committee_only"
        stir = r0["business"]["stir"]
        b = c.json(f"/api/business/{stir}", COMMITTEE, lang="en")
        me = c.json("/api/me", as_business(stir), lang="en")
        assert b["business"]["model_only"] >= 1 and "model alone" in b["explanation"]["detail"]
        assert "model_only" not in me["business"] and "model" not in me["explanation"]["detail"].lower()
        assert all(a["kind"] == "promotion" for a in c.json("/api/me/alerts", as_business(stir))["alerts"])
        print(f"  review item {r0['id']} ({r0['business']['name']}, p {r0['model_p']}): Committee only, actions "
              f"{[x['action'] for x in r0['actions']]}")
        print(f"    Committee sees: {b['explanation']['detail']}")
        print(f"    the business sees: {me['explanation']['detail']}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    assert not i18n.check(), i18n.check()
    committed = {p: md5(p) for p in (C.ALERTS_JSON, C.DATA_DIR / "test" / C.ALERTS_JSON.name) if p.is_file()}
    stir, mxik, start = organizers_example()
    promo_id, receipt_id = f"{stir}-{mxik}-{start}", f"R-{stir}-{start}-{mxik}"
    with tempfile.TemporaryDirectory(prefix="chegirma_api_") as tmp_dir:
        tmp = Path(tmp_dir)
        alerts_path = tmp / "alerts.json"
        shutil.copy(C.ALERTS_JSON, alerts_path)
        application = api.create_app(alerts_path=alerts_path)
        with TestClient(application) as tc:
            c = Client(tc)
            print(f"startup (data, models, analysis, trust, alerts): {time.time() - t0:.1f} s")
            print("\n== 1. demo login")
            check_login(c, stir)
            print("\n== 2. committee: overview")
            o = check_overview(c)
            print("\n== 3. committee: businesses")
            rows = check_businesses(c, stir)
            me_row = next(x for x in rows if x["stir"] == stir)
            other = next(x["stir"] for x in rows if x["role"] == "retailer" and x["stir"] != stir)
            print("\n== 4. committee: alerts")
            n_alerts = check_alerts(c, stir, me_row["name"].split()[0].lower())
            print("\n== 5. committee: promotion")
            check_promotion(c, promo_id)
            check_promotions(c, promo_id)
            print("\n== 6. committee: supply chain")
            check_chain(c, mxik, stir)
            print("\n== 7. committee: models")
            check_models(c, application, tmp)
            print("\n== 8. business: me")
            check_me(c, stir, me_row["trust_score"])
            print("\n== 9. workflow: send / respond / close / escalate, response deadline")
            check_workflow(c, alerts_path, stir, other, promo_id)
            print("\n== 10. committee: CSV export")
            check_export(c, n_alerts, o["totals"]["promotions"])
            print("\n== 11. customer: receipt")
            check_receipt(c, receipt_id)
            print("\n== 12. languages and errors")
            check_languages_and_errors(c, promo_id)
            print("\n== 13. home page")
            check_home(c, application, tmp)
        print("\n== 14. data missing")
        check_missing_data(tmp)
        print("\n== 15. TEST set (data/test): model-only review items")
        check_test_set(tmp)
    for p, h in committed.items():
        assert md5(p) == h, f"{p} changed"
    print(f"\nall checks passed in {time.time() - t0:.0f} s; committed alerts files unchanged")


if __name__ == "__main__":
    main()
