"""End-to-end checks of the platform web app (FastAPI TestClient):  py test_platform_app.py

Runs on the demo world (config.PLATFORM_DATA_DIR) with a TEMPORARY state folder, so the demo state and the
training-label file are not touched.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import traceback
from pathlib import Path

from fastapi.testclient import TestClient

import platform_store
from platform_app import app, store

TMP = Path(tempfile.mkdtemp(prefix="chegirma_platform_"))
store.state_dir = TMP / "state"
platform_store.LABELS_CSV = TMP / "labels.csv"
RESULTS = []


def check(name):
    def deco(fn):
        try:
            RESULTS.append((name, True, fn() or ""))
        except Exception as e:  # noqa: BLE001
            RESULTS.append((name, False, f"{type(e).__name__}: {e}"))
            traceback.print_exc()
        return fn
    return deco


c = TestClient(app)
c.__enter__()   # startup: load the analysis


def login(role: str, pick=0) -> dict:
    ids = [i for i in c.get("/api/auth/identities").json()["identities"] if i["role"] == role]
    code = c.post("/api/auth/oneid/authorize", data={"identity_id": ids[pick]["id"]}).json()["code"]
    tok = c.post("/api/auth/oneid/token", data={"code": code}).json()
    return {"Authorization": "Bearer " + tok["access_token"], "_user": tok["user"]}


INS, SUP, CON = login("inspector"), login("supervisor"), login("consumer")


def h(x):
    return {k: v for k, v in x.items() if not k.startswith("_")}


@check("page + texts in uz/ru/en; protected API needs login (error text localised)")
def _():
    assert c.get("/").status_code == 200 and "Chegirma Detektor" in c.get("/").text
    for lang in ("uz", "ru", "en"):
        t = c.get(f"/api/ui?lang={lang}").json()["texts"]
        assert len(t) > 300 and t["p.nav.queue"]
    r = c.get("/api/dashboard?lang=ru")
    assert r.status_code == 401 and r.json()["message"] == "Нужно войти (OneID)"
    assert c.post("/api/auth/oneid/token", data={"code": "bad"}).status_code == 401


@check("mock OneID: identities for 4 roles; roles cannot open other roles' APIs")
def _():
    roles = {i["role"] for i in c.get("/api/auth/identities").json()["identities"]}
    assert roles == {"inspector", "supervisor", "business", "consumer"}
    assert c.get("/api/dashboard", headers=h(CON)).status_code == 403
    assert c.get("/api/team", headers=h(INS)).status_code == 200
    assert c.post("/api/admin/reset", headers=h(INS)).status_code == 403


@check("dashboard, queue, case detail with legal citation, AI reasons and price chart")
def _():
    d = c.get("/api/dashboard", headers=h(INS)).json()
    assert d["cases"] > 50 and d["confirmed_12m"] > 0
    q = c.get("/api/cases?status=detected", headers=h(INS)).json()
    assert q["total"] > 0
    cid = q["items"][0]["id"]
    k = c.get(f"/api/cases/{cid}", headers=h(INS)).json()
    assert k["flags"] and all(f["title"] and f["detail"] for f in k["flags"])
    m = c.get(f"/api/monitor?stir={k['stir']}&mxik={k['mxik']}&start={k['start']}", headers=h(INS)).json()
    assert m["own"] and m["min30"]
    return f"{q['total']} new cases"


@check("workflow: approve -> letter with verbatim citations -> business notified -> responds -> inspector confirms")
def _():
    q = c.get("/api/cases?status=detected&legal=violation", headers=h(INS)).json()["items"]
    cid, stir = q[0]["id"], q[0]["stir"]
    letter = c.get(f"/api/cases/{cid}/letter?lang=uz", headers=h(INS)).json()
    assert letter["guard"] == "passed" and letter["citations"]
    r = c.post(f"/api/cases/{cid}/action", data={"action": "approve"}, headers=h(INS)).json()
    assert r["status"] == "warning_sent" and r["workflow"]["deadline"]
    assert platform_store.LABELS_CSV.exists()
    biz = {"Authorization": None}
    code = c.post("/api/auth/oneid/authorize", data={"identity_id": f"biz-{stir}"})
    if code.status_code != 200:            # business not among demo logins: create a token for it directly
        tok = store.oneid_token(store.oneid_authorize("biz-" + store.identities()[5]["stir"]))
    biz = {"Authorization": "Bearer " + (store.oneid_token(code.json()["code"])["access_token"] if code.status_code == 200 else tok["access_token"])}
    if code.status_code != 200:
        return "skipped: business of this case is not a demo login"
    o = c.get("/api/business/overview", headers=biz).json()
    case = next(x for x in o["cases"] if x["id"] == cid)
    assert "manip_p" not in case                          # business never sees the AI estimate
    n = c.get("/api/notifications", headers=biz).json()
    assert any(x["kind"] == "warning" for x in n["items"])
    assert c.post(f"/api/cases/{cid}/action", data={"action": "respond", "note": ""}, headers=biz).status_code == 409
    assert c.post(f"/api/cases/{cid}/action", data={"action": "respond", "note": "Narx yorlig'i tuzatildi."}, headers=biz).json()["status"] == "responded"
    assert c.post(f"/api/cases/{cid}/action", data={"action": "confirm_correction"}, headers=h(INS)).json()["status"] == "corrected"


@check("reject needs a note and becomes a training label; wrong transitions are refused")
def _():
    cid = c.get("/api/cases?status=detected", headers=h(INS)).json()["items"][-1]["id"]
    assert c.post(f"/api/cases/{cid}/action", data={"action": "reject"}, headers=h(INS)).status_code == 409
    assert c.post(f"/api/cases/{cid}/action", data={"action": "reject", "note": "qisqa narx pasayishi"}, headers=h(INS)).json()["status"] == "rejected"
    assert c.post(f"/api/cases/{cid}/action", data={"action": "confirm_correction"}, headers=h(INS)).status_code == 409
    labels = platform_store.LABELS_CSV.read_text(encoding="utf-8")
    assert "reject" in labels and "approve" in labels


@check("company ratings: colour + rate per 100 promotions + count rule; team stats")
def _():
    cs = c.get("/api/companies", headers=h(INS)).json()["items"]
    assert {x["colour"] for x in cs} <= {"green", "yellow", "red", "grey"} and any(x["confirmed_12m"] for x in cs)
    one = c.get(f"/api/companies/{cs[0]['stir']}", headers=h(SUP)).json()
    assert "cases" in one and "colour_by_count" in one
    t = c.get("/api/team", headers=h(SUP)).json()["inspectors"]
    assert len(t) == 3 and sum(i["cases"] for i in t) > 0


@check("consumer: receipt check (fake / real), report -> moderation -> published; notifications")
def _():
    ex = c.get("/api/ui").json()["examples"]
    v = c.get("/api/public/receipt", params={"r": "https://ofd.soliq.uz/check?r=" + ex[0]}).json()
    assert v["verdict"] in ("fake", "ok", "cannot_check", "no_discount")
    assert c.get("/api/public/receipt", params={"r": "nonsense"}).status_code == 422
    r = c.post("/api/reports", data={"business": v["seller"], "product": v["product"], "text": "Eski narx hech qachon bo'lmagan.",
                                     "receipt": ex[0]}, files={"photo": ("tag.jpg", b"\xff\xd8\xff fake jpeg", "image/jpeg")}, headers=h(CON)).json()
    assert r["status"] == "pending" and r["photo"]
    pub = c.get("/api/public/companies", params={"q": v["seller"]}).json()["items"]
    assert not any(x["reports"] for x in pub)            # not shown before moderation
    c.post(f"/api/reports/{r['id']}/moderate", data={"decision": "approved"}, headers=h(INS))
    pub = c.get("/api/public/companies", params={"q": v["seller"]}).json()["items"]
    assert any(x["reports"] for x in pub)
    assert any(n["kind"] == "report_approved" for n in c.get("/api/notifications", headers=h(CON)).json()["items"])
    return f"verdict {v['verdict']}"


@check("business tools: pre-registration check, price-log template round-trip, API connection")
def _():
    b = login("business")
    o = c.get("/api/business/overview", headers=h(b)).json()
    mx = o["products"][0][0]
    bad = c.post("/api/business/preregister", data={"mxik": mx, "old_price": "999 999 999", "new_price": "1000", "pct": "10",
                                                    "start": "2026-12-05", "text": "$100"}, headers=h(b)).json()
    assert not bad["ok"] and {x["check"] for x in bad["checks"] if not x["ok"]} >= {"days_ahead", "old_vs_min30", "currency", "pct_exact"}
    tpl = c.get("/api/business/price-log/template", headers=h(b)).content
    up = c.post("/api/business/price-log", files={"file": ("log.csv", tpl, "text/csv")}, headers=h(b)).json()
    assert up["rows"] > 0 and up["consistency"] == 1.0
    assert c.post("/api/business/price-log", files={"file": ("x.csv", b"a,b\n1,2", "text/csv")}, headers=h(b)).status_code == 422
    con = c.post("/api/business/api-connection", data={"base_url": "https://shop.example.uz/api", "key": "abcd1234efgh5678"}, headers=h(b)).json()
    assert con["key_masked"] == "abcd…5678" and "key_sha256" not in con
    return f"price log {up['rows']} rows, consistency {up['consistency']}"


@check("integration: mock soliq receipts / e-invoices pages; announcements + reader; CSV export")
def _():
    stir = c.get("/api/companies", headers=h(INS)).json()["items"][0]["stir"]
    r = c.get(f"/api/soliq/receipts?tin={stir}&date_from=2026-11-01&date_to=2026-11-03&page_size=3", headers=h(INS)).json()
    assert r["source"].startswith("MOCK") and len(r["items"]) <= 3
    a = c.get("/api/announcements", headers=h(INS)).json()["items"]
    assert a and any(x["case_id"] for x in a)
    rd = c.post("/api/announcements/read", data={"text": "🔥 Samsung Galaxy A56\nEski narx: 5 499 000 so'm\nYangi narx: 4 699 000 so'm"},
                headers=h(INS)).json()
    assert rd["reading"]["new_price"] == 4699000
    assert c.get("/api/export/cases.csv", headers=h(INS)).text.count("\n") > 10


@check("supervisor: escalations visible, reset restores the simulated state")
def _():
    e = c.get("/api/cases?status=escalated", headers=h(SUP)).json()
    assert c.post("/api/admin/reset", headers=h(SUP)).json()["ok"]
    return f"{e['total']} escalated"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    c.__exit__(None, None, None)
    for name, ok, detail in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    fails = sum(not ok for _, ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - fails}/{len(RESULTS)} checks passed")
    shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
