"""Chegirma Detektor — platform web app (FastAPI). All data SIMULATED; login is a MOCK of OneID.

  py -m uvicorn platform_app:app --port 8010      # then open http://127.0.0.1:8010
  py platform_app.py --reset                      # forget all actions, re-create the simulated history

Roles: inspector, supervisor (Committee), business, consumer. The AI never decides: an inspector approves or
rejects every case before a warning goes out (Law on Informatization art. 7-1, added by ZRU-1115).
"""
from __future__ import annotations

import io
import logging
import sys
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response

import config as C
import i18n
from platform_store import INSPECTORS, Store, _jsonable

log = logging.getLogger("uvicorn.error")
STATIC = C.BASE_DIR / "static" / "platform.html"
store = Store()
app = FastAPI(title="Chegirma Detektor — platform (MOCK OneID, simulated data)", version="2.0")


class ApiError(Exception):
    def __init__(self, status: int, code: str, **values):
        self.status, self.code, self.values = status, code, values


@app.exception_handler(ApiError)
def _api_error(request: Request, e: ApiError):
    lang = request.query_params.get("lang", "uz")
    lang = lang if lang in i18n.LANGS else "uz"
    return JSONResponse({"error": e.code, "message": i18n.t(f"perr.{e.code}", lang, **e.values)}, status_code=e.status)


@app.on_event("startup")
def _startup():
    store.load()
    log.info("Chegirma platform: %s, %d promotions, %d cases, today %s (load %.1fs)", store.d, len(store.res),
             len(store.cases), store.today, store.load_seconds)


def lang_q(lang: str = "uz") -> str:
    return lang if lang in i18n.LANGS else "uz"


def user(authorization: str | None = Header(default=None), lang: str = Depends(lang_q)) -> dict:
    tok = (authorization or "").removeprefix("Bearer ").strip()
    u = store.tokens.get(tok)
    if not u:
        raise ApiError(401, "login_required")
    return {**u, "lang": lang}


def role(*roles):
    def dep(u: dict = Depends(user)) -> dict:
        if u["role"] not in roles:
            raise ApiError(403, "forbidden")
        return u
    return dep


committee = role("inspector", "supervisor")


# ---------------------------------------------------------------- page, texts, auth (MOCK OneID)
@app.get("/", include_in_schema=False)
def page():
    return FileResponse(STATIC, media_type="text/html")


@app.get("/api/ui")
def ui(lang: str = Depends(lang_q)):
    keys = [k for k in i18n.TEXTS if k.startswith(("p.", "legal_status.", "flag.", "perr."))]
    return {"lang": lang, "texts": {k: i18n.TEXTS[k][lang] for k in keys},
            "today": store.today.isoformat(), "simulated": True, "examples": store.example_receipts()}


@app.get("/api/auth/identities")
def identities():
    """MOCK OneID: the demo identities a citizen / employee could log in as."""
    return {"provider": "OneID (MOCK)", "identities": store.identities()}


@app.post("/api/auth/oneid/authorize")
def authorize(identity_id: str = Form(...), redirect_uri: str = Form("/")):
    try:
        code = store.oneid_authorize(identity_id)
    except StopIteration:
        raise ApiError(404, "not_found")
    return {"redirect": f"{redirect_uri}#code={code}", "code": code, "state": "mock"}


@app.post("/api/auth/oneid/token")
def token(code: str = Form(...)):
    try:
        return store.oneid_token(code)
    except PermissionError:
        raise ApiError(401, "bad_code")


@app.get("/api/me")
def me(u: dict = Depends(user)):
    return {**u, "unread": sum(not n["read"] for n in store.notifications_for(u))}


@app.post("/api/auth/logout")
def logout(authorization: str | None = Header(default=None)):
    store.tokens.pop((authorization or "").removeprefix("Bearer ").strip(), None)
    return {"ok": True}


# ---------------------------------------------------------------- committee
@app.get("/api/dashboard")
def dashboard(u: dict = Depends(committee)):
    return store.dashboard()


@app.get("/api/cases")
def cases(status: str | None = None, priority: str | None = None, legal: str | None = None, q: str | None = None,
          mine: bool = False, u: dict = Depends(committee)):
    items = store.list_cases(u, status, priority, legal, q, mine)
    return {"total": len(items), "items": items[:500], "inspectors": INSPECTORS}


def _case(cid: str) -> None:
    if cid not in store.cases:
        raise ApiError(404, "not_found")


def _texts(c: dict, lang: str) -> dict:
    """Flag title + explanation in the user's language (numbers formatted by i18n)."""
    c["flags"] = [{**f, "title": i18n.explain_flag(f, lang)[0], "detail": i18n.explain_flag(f, lang)[1]} for f in c["flags"]]
    return c


@app.get("/api/cases/{cid}")
def case(cid: str, u: dict = Depends(committee)):
    _case(cid)
    return _texts(store.case_view(cid), u["lang"])


@app.get("/api/cases/{cid}/letter")
def letter(cid: str, u: dict = Depends(committee)):
    """Draft warning letter (Claude if configured, else template); every quote verified against lex.uz text."""
    _case(cid)
    import legal_rag
    c = store.cases[cid]
    return legal_rag.draft_letter({"business": c["business"], "product": c["product"], "start": c["start"],
                                   "legal_status": c["legal_status"], "flags": c["flags"],
                                   "deadline_days": C.BUSINESS_RESPONSE_DAYS}, u["lang"])


@app.post("/api/cases/{cid}/action")
def action(cid: str, action: str = Form(...), note: str = Form(""), letter: str | None = Form(None),
           u: dict = Depends(role("inspector", "supervisor", "business"))):
    _case(cid)
    try:
        return store.act(cid, u, action, note, letter)
    except PermissionError:
        raise ApiError(403, "forbidden")
    except ValueError as e:
        raise ApiError(409, str(e))


@app.get("/api/companies")
def companies(q: str | None = None, colour: str | None = None, u: dict = Depends(committee)):
    cs = store.company_stats()
    if q:
        cs = cs[cs.name.str.lower().str.contains(q.lower(), regex=False) | cs.stir.str.contains(q)]
    if colour:
        cs = cs[cs.colour == colour]
    return {"items": _jsonable(cs.to_dict("records")), "bands": {"rate": C.RATING_RATE_BANDS[:-1], "count": C.RATING_COUNT_BANDS[:-1],
                                                      "min_promos": C.RATING_MIN_PROMOS}}


@app.get("/api/companies/{stir}")
def company(stir: str, u: dict = Depends(user)):
    if u["role"] == "business" and u["stir"] != stir:
        raise ApiError(403, "forbidden")
    if u["role"] == "consumer":
        raise ApiError(403, "forbidden")
    cs = store.company_stats()
    row = cs[cs.stir == stir]
    if row.empty:
        raise ApiError(404, "not_found")
    return {**_jsonable(row.iloc[0].to_dict()), "cases": store.list_cases(u, stir=stir),
            "reports": [r for r in store.state["reports"] if r["stir"] == stir and r["status"] == "approved"],
            "api_connection": store.state["api_connections"].get(stir),
            "price_logs": [p for p in store.state["price_logs"] if p["stir"] == stir][-5:],
            "preregistrations": [p for p in store.state["preregistrations"] if p["stir"] == stir][-10:]}


@app.get("/api/monitor")
def monitor(stir: str, mxik: str, start: str | None = None, u: dict = Depends(user)):
    if u["role"] == "business" and u["stir"] != stir:
        raise ApiError(403, "forbidden")
    return store.monitor(stir, mxik, start)


@app.get("/api/team")
def team(u: dict = Depends(committee)):
    return {"inspectors": store.team()}


@app.get("/api/announcements")
def announcements(q: str | None = None, channel: str | None = None, u: dict = Depends(committee)):
    a = store.promos
    if q:
        a = a[a.product_name.str.lower().str.contains(q.lower(), regex=False)]
    if channel:
        a = a[a.channel == channel]
    a = a.sort_values("start", ascending=False).head(200)
    case_of = {(c["stir"], c["mxik"], c["start"]): c["id"] for c in store.cases.values()}
    items = a.assign(business=a.retailer_stir.map(store.bname)).fillna("").to_dict("records")
    for it in items:
        it["case_id"] = next((cid for (s, m, st), cid in case_of.items() if s == it["retailer_stir"] and m == it["mxik"]
                              and abs((__import__("pandas").Timestamp(st) - __import__("pandas").Timestamp(it["start"])).days) <= 3), None)
    return {"items": items}


@app.post("/api/announcements/read")
def read_post(text: str = Form(...), post_date: str = Form(""), u: dict = Depends(committee)):
    """Announcement reader (Claude if configured, else rules) + product matching + price check."""
    import reader
    from matching import Matcher
    r = reader.read(text, post_date or store.today.isoformat())
    match = Matcher(store.products).match(r["product"], 3) if r.get("product") else []
    return {"reading": r, "matches": [{"mxik": m, "name": n, "score": s} for m, n, s in match],
            "currency_ok": r.get("currency") in (None, "UZS")}


@app.post("/api/announcements/read-photo")
async def read_photo(photo: UploadFile = File(...), post_date: str = Form(""), u: dict = Depends(user)):
    import reader
    data = await photo.read()
    r = reader.read_image(data[:5_000_000], photo.content_type or "image/jpeg", post_date or store.today.isoformat())
    return {"reading": r, "llm_available": r is not None}


@app.get("/api/reports")
def reports(status: str = "pending", u: dict = Depends(committee)):
    return {"items": [r for r in reversed(store.state["reports"]) if status == "all" or r["status"] == status]}


@app.post("/api/reports/{rid}/moderate")
def moderate(rid: str, decision: str = Form(...), note: str = Form(""), u: dict = Depends(committee)):
    try:
        return store.moderate(rid, u, decision, note)
    except StopIteration:
        raise ApiError(404, "not_found")
    except ValueError as e:
        raise ApiError(409, str(e))


@app.get("/api/uploads/{name}", include_in_schema=False)
def upload_file(name: str, u: dict = Depends(committee)):
    p = (store.state_dir / "uploads" / Path(name).name)
    if not p.exists():
        raise ApiError(404, "not_found")
    return FileResponse(p)


@app.get("/api/export/cases.csv")
def export(u: dict = Depends(committee)):
    import pandas as pd
    df = pd.DataFrame(store.list_cases(u))
    return Response("﻿" + df.to_csv(index=False), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=cases.csv"})


@app.post("/api/admin/reset")
def reset(u: dict = Depends(role("supervisor"))):
    store.reset()
    return {"ok": True}


# ---------------------------------------------------------------- integrations: MOCK soliq.uz
@app.get("/api/soliq/receipts")
def soliq_receipts(tin: str, date_from: str, date_to: str, page: int = 1, page_size: int = 20, u: dict = Depends(committee)):
    from soliq_mock import SoliqMock
    return SoliqMock(store.d).receipts(tin, date_from, date_to, page, page_size)


@app.get("/api/soliq/einvoices")
def soliq_einvoices(tin: str, role_: str = "buyer", date_from: str = "2025-12-01", date_to: str = "2026-12-01",
                    page: int = 1, page_size: int = 20, u: dict = Depends(committee)):
    from soliq_mock import SoliqMock
    return SoliqMock(store.d).einvoices(tin, role_, date_from, date_to, page, page_size)


# ---------------------------------------------------------------- business
biz = role("business")


@app.get("/api/business/overview")
def business_overview(u: dict = Depends(biz)):
    cs = store.company_stats()
    row = _jsonable(cs[cs.stir == u["stir"]].iloc[0].to_dict())
    items = [_texts(store.case_view(c["id"], for_business=True), u["lang"]) for c in store.list_cases(u, stir=u["stir"])
             if c["status"] not in ("detected", "rejected")]
    return {**row, "cases": items, "api_connection": store.state["api_connections"].get(u["stir"]),
            "reports": [r for r in store.state["reports"] if r["stir"] == u["stir"] and r["status"] == "approved"],
            "preregistrations": [p for p in store.state["preregistrations"] if p["stir"] == u["stir"]][-10:],
            "price_logs": [p for p in store.state["price_logs"] if p["stir"] == u["stir"]][-5:],
            "products": sorted({(m, store.pname.get(m, "")) for m in store.res[store.res.retailer_stir == u["stir"]].mxik},
                               key=lambda x: x[1])}


@app.post("/api/business/preregister")
def preregister(mxik: str = Form(...), old_price: str = Form(...), new_price: str = Form(...), pct: str = Form(""),
                start: str = Form(...), end: str = Form(""), channel: str = Form("website"), text: str = Form(""),
                u: dict = Depends(biz)):
    return store.preregister(u, {"mxik": mxik, "old_price": old_price, "new_price": new_price, "pct": pct or None,
                                 "start": start, "end": end, "channel": channel, "text": text})


@app.post("/api/business/price-log")
async def price_log(file: UploadFile = File(...), u: dict = Depends(biz)):
    try:
        return store.price_log(u, file.filename or "upload.csv", await file.read())
    except ValueError as e:
        raise ApiError(422, str(e) if str(e) == "bad_columns" else "bad_file")


@app.get("/api/business/price-log/template")
def price_log_template(u: dict = Depends(biz)):
    return Response("﻿" + store.price_log_template(u["stir"]), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=price_log_30_days.csv"})


@app.post("/api/business/api-connection")
def api_connection(base_url: str = Form(...), key: str = Form(...), u: dict = Depends(biz)):
    try:
        return store.connect_api(u, base_url, key)
    except ValueError:
        raise ApiError(422, "bad_connection")


# ---------------------------------------------------------------- consumer + public
@app.get("/api/public/receipt")
def public_receipt(r: str):
    """Anyone: receipt id or QR link -> is the discount on it real?"""
    try:
        return store.check_receipt(r)
    except ValueError:
        raise ApiError(422, "bad_receipt")
    except LookupError:
        raise ApiError(404, "receipt_not_found")


@app.get("/api/public/companies")
def public_companies(q: str = ""):
    cs = store.company_stats()
    if q:
        cs = cs[cs.name.str.lower().str.contains(q.lower(), regex=False)]
    cols = ["stir", "name", "region", "colour", "rate_per_100", "confirmed_12m", "promotions_12m", "public_reports"]
    items = _jsonable(cs[cols].head(30).to_dict("records"))
    for it in items:
        it["reports"] = [{k: r[k] for k in ("product", "text", "at")} for r in store.state["reports"]
                         if r["stir"] == it["stir"] and r["status"] == "approved"][-5:]
    return {"items": items}


@app.post("/api/reports")
async def report(business: str = Form(""), stir: str = Form(""), product: str = Form(""), text: str = Form(...),
                 receipt: str = Form(""), photo: UploadFile | None = File(None), u: dict = Depends(role("consumer"))):
    if len(text.strip()) < 10:
        raise ApiError(422, "text_too_short")
    ph = (photo.filename, await photo.read()) if photo and photo.filename else None
    return store.add_report(u, {"business": business, "stir": stir, "product": product, "text": text, "receipt": receipt}, ph)


@app.get("/api/my/reports")
def my_reports(u: dict = Depends(role("consumer"))):
    return {"items": [r for r in reversed(store.state["reports"]) if r["by"] == u["id"]]}


# ---------------------------------------------------------------- notifications
@app.get("/api/notifications")
def notifications(u: dict = Depends(user)):
    items = store.notifications_for(u)
    for n in items:
        n["text"] = i18n.t(f"p.notif.{n['kind']}", u["lang"], **n["values"])
    return {"items": items, "unread": sum(not n["read"] for n in items)}


@app.post("/api/notifications/read")
def notifications_read(u: dict = Depends(user)):
    with store.lock:
        for n in store.notifications_for(u):
            n["read"] = True
        store._save()
    return {"ok": True}


def main() -> None:
    if "--reset" in sys.argv:
        store.reset()
        print("state reset:", store._path())
        return
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8010)


if __name__ == "__main__":
    main()
