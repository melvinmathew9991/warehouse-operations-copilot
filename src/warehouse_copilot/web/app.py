"""Server-rendered web app. Pages and the assistant call the same tools, so their answers agree."""
# no `from __future__ import annotations` here: FastAPI has to read the User/Posted/Lead types defined below
import re
import socket
import sys
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated
from urllib.parse import urlencode, urlsplit

from fastapi import Depends, FastAPI, Form, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .. import tools
from ..agent import MAX_QUERY_CHARS
from ..planner import STATE_NAMES, HybridPlanner, LLMPlanner, Plan, RulePlanner
from ..state import AppContext
from .store import LONGEST, REASONS, ROLES, Store, StoreError

HERE = Path(__file__).parent
COOKIE, PER_PAGE = "session", 25
TABS = {"late": "Late", "risk": "Not due yet", "stalled": "Stalled"}
ACCENTS = {"AP": "Amapá", "CE": "Ceará", "ES": "Espírito Santo", "GO": "Goiás", "MA": "Maranhão", "PA": "Pará",
           "PB": "Paraíba", "PR": "Paraná", "PI": "Piauí", "RO": "Rondônia", "SP": "São Paulo"}
STATES = {c: ACCENTS.get(c, n.title().replace(" Do ", " do ").replace(" De ", " de ")) for n, c in sorted(STATE_NAMES.items())}
DATE_WORDS = re.compile(r"\b(today|yesterday|tomorrow|tonight|(this|last|next|past) (week|month|year|quarter|\w+day)|"
                        r"january|february|march|april|june|july|august|september|october|november|december|20\d\d)\b", re.I)
HEADERS = {"Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'",
           "X-Content-Type-Options": "nosniff", "Referrer-Policy": "same-origin", "Cache-Control": "no-store"}


class NotLoggedIn(Exception):
    pass


def describe(plan: Plan) -> str:
    """The plan in plain words, shown with every answer so a misunderstanding is visible."""
    place = f" in {STATES.get(plan.state, plan.state)}" if plan.state else ""
    many = f"up to {plan.limit or 10} "
    return {"kpis": "Overall numbers, all time",
            "at_risk_orders": f"List {many}orders {'that may become late' if plan.not_yet_due_only else 'that are late'}{place}",
            "explain_order": "Explain one order", "missing_dimensions": f"List {many}products with missing size or weight",
            "expedite_order": "Request that one order is expedited",
            "clarify": "Not clear enough to act on", "refuse": "Not something I can do"}[plan.intent]


def create_app(ctx: AppContext, store: Store, planner=None, https: bool = False,
               hosts: tuple[str, ...] = ("localhost", "127.0.0.1")) -> FastAPI:
    planner = planner or RulePlanner()

    @asynccontextmanager
    async def lifespan(_app):
        if isinstance(planner, HybridPlanner):       # load the model without delaying the pages
            threading.Thread(target=planner.llm.warm_up, daemon=True).start()
        yield

    app = FastAPI(title="Warehouse Copilot", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(hosts))
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    pages = Jinja2Templates(directory=HERE / "templates")
    pages.env.filters["when"] = lambda s: f"{datetime.fromisoformat(s).astimezone():%d %b %Y, %H:%M}"
    pages.env.globals.update(states=STATES, reasons=REASONS, roles=ROLES, tabs=TABS, stalled_days=tools.STALLED_DAYS,
                             as_of=f"{ctx.con.execute('select as_of from meta').fetchone()[0]:%d %B %Y}")

    @app.middleware("http")
    async def protect(request: Request, call_next):
        # a form posted from another site carries that site's Origin
        origin = request.headers.get("origin")
        if request.method == "POST" and origin and urlsplit(origin).netloc != request.headers.get("host"):
            return HTMLResponse("Request refused: it came from another site.", 403)
        response = await call_next(request)
        for k, v in HEADERS.items():
            response.headers.setdefault(k, v)
        return response

    def page(request: Request, name: str, user: dict | None = None, status: int = 200, **data):
        waiting = len(store.requests(pending=True)) if user else 0
        return pages.TemplateResponse(request, f"{name}.html", {"user": user, "waiting": waiting, **data}, status_code=status)

    def current(request: Request) -> dict:
        user = store.session(request.cookies.get(COOKIE))
        if not user:
            raise NotLoggedIn
        return user

    def posted(request: Request, csrf: Annotated[str, Form()] = "") -> dict:
        user = current(request)
        if csrf != user["csrf"]:
            raise HTTPException(403, "This form has expired. Go back, reload the page and try again.")
        return user

    def lead(user: Annotated[dict, Depends(posted)]) -> dict:
        if user["role"] != "lead":
            raise HTTPException(403, "Only a shift lead can decide requests.")
        return user

    User, Posted, Lead = (Annotated[dict, Depends(f)] for f in (current, posted, lead))

    @app.exception_handler(NotLoggedIn)
    def to_login(request: Request, _exc):
        return RedirectResponse("/login", 303)

    @app.exception_handler(HTTPException)
    def problem(request: Request, exc: HTTPException):
        text = "This page does not exist." if exc.status_code == 404 and exc.detail == "Not Found" else exc.detail
        return page(request, "problem", store.session(request.cookies.get(COOKIE)), exc.status_code, message=text)

    @app.exception_handler(RequestValidationError)
    def bad_address(request: Request, _exc):
        return page(request, "problem", store.session(request.cookies.get(COOKIE)), 400,
                    message="This address is not valid. Check it, or start again from Orders.")

    @app.get("/login")
    def login_page(request: Request):
        return page(request, "login")

    @app.post("/login")
    def login(request: Request, username: Annotated[str, Form()] = "", password: Annotated[str, Form()] = ""):
        try:
            token = store.login(username.strip(), password)
        except StoreError as e:
            return page(request, "login", status=401, error=str(e), username=username)
        r = RedirectResponse("/orders", 303)
        r.set_cookie(COOKIE, token, max_age=int(LONGEST.total_seconds()), httponly=True, samesite="lax", secure=https)
        return r

    @app.post("/logout")
    def logout(request: Request, user: Posted):
        store.logout(request.cookies[COOKIE])
        r = RedirectResponse("/login", 303)
        r.delete_cookie(COOKIE)
        return r

    @app.get("/")
    def home():
        return RedirectResponse("/orders", 303)

    @app.get("/orders")
    def orders(request: Request, user: User, tab: str = "late", state: str = "", p: int = 1):
        tab = tab if tab in TABS else "late"
        if state and state not in STATES:
            raise HTTPException(404, "Unknown state.")
        queue = tools.order_queue(ctx, state or None)
        rows, last = queue[tab], max(1, -(-len(queue[tab]) // PER_PAGE))
        p = min(max(p, 1), last)
        return page(request, "orders", user, tab=tab, state=state, counts={k: len(v) for k, v in queue.items()},
                    rows=rows[(p - 1) * PER_PAGE:p * PER_PAGE], p=p, last=last, active=store.active_orders(),
                    link=lambda **kw: "/orders?" + urlencode({"tab": tab, "state": state, **kw}))

    @app.get("/find")
    def find(user: User, order_id: str = ""):
        return RedirectResponse(f"/orders/{_checked(order_id)}", 303)

    def _checked(order_id: str) -> str:
        try:
            return tools.explain_order(ctx, order_id)["order_id"]
        except tools.ToolError as e:
            raise HTTPException(404, "No order has that ID. Order IDs have 32 letters and digits."
                                if "32" in str(e) or "no such" in str(e) else str(e)) from None

    def order_page(request, user, order_id, status=200, **data):
        o = tools.explain_order(ctx, _checked(order_id))
        try:
            tools.check_open(ctx, o["order_id"])
            can_request = o["order_id"] not in store.active_orders()
        except tools.ToolError:
            can_request = False
        return page(request, "order", user, status, o=o, can_request=can_request,
                    history=store.requests(order_id=o["order_id"]), **data)

    @app.get("/orders/{order_id}")
    def order(request: Request, user: User, order_id: str, done: str = ""):
        return order_page(request, user, order_id, sent=done == "1")

    @app.post("/orders/{order_id}/request")
    def ask_expedite(request: Request, user: Posted, order_id: str, reason: Annotated[str, Form()] = "",
                     note: Annotated[str, Form()] = ""):
        try:
            oid = tools.check_open(ctx, _checked(order_id))
            store.request_expedite(oid, user["username"], reason, note)
        except (tools.ToolError, StoreError) as e:
            return order_page(request, user, order_id, 409, error=str(e), reason=reason, note=note)
        return RedirectResponse(f"/orders/{oid}?done=1", 303)

    def approvals_page(request, user, status=200, **data):
        waiting = [{**r, "o": tools.explain_order(ctx, r["order_id"])} for r in store.requests(pending=True)]
        return page(request, "approvals", user, status, rows=waiting, history=store.requests(pending=False, limit=50), **data)

    @app.get("/approvals")
    def approvals(request: Request, user: User):
        return approvals_page(request, user)

    @app.post("/approvals/{request_id}")
    def decide(request: Request, user: Lead, request_id: int, decision: Annotated[str, Form()] = "",
               note: Annotated[str, Form()] = ""):
        try:
            if decision not in ("approve", "reject"):
                raise StoreError("Choose approve or reject.")
            r = store.get_request(request_id)
            if r and decision == "approve":
                tools.check_open(ctx, r["order_id"])       # it may have been delivered since the request
            store.decide(request_id, user["username"], decision == "approve", note)
        except (tools.ToolError, StoreError) as e:
            return approvals_page(request, user, 409, error=str(e))
        return RedirectResponse("/approvals", 303)

    @app.get("/overview")
    def overview(request: Request, user: User):
        return page(request, "overview", user, k=tools.kpis(ctx))

    @app.get("/assistant")
    def assistant(request: Request, user: User, q: str = "", thanks: str = ""):
        # a plain GET: asking changes nothing, and Back and Refresh keep working
        message = q.strip()[:MAX_QUERY_CHARS]
        if not message:
            return page(request, "assistant", user, thanks=thanks == "1")
        plan, res, text = planner.plan(message), None, ""
        if plan.intent in tools.READ_TOOLS:
            res = tools.run_read(ctx, plan.model_dump())
            text = res.get("error", "")
        elif plan.intent == "expedite_order":
            try:
                tools.check_open(ctx, plan.order_id)
            except tools.ToolError as e:
                plan, text = Plan(intent="refuse"), f"This order cannot be expedited: {e}."
        else:
            text = plan.note
        return page(request, "assistant", user, message=message, plan=plan, understood=describe(plan), res=res,
                    text=text, dated=bool(DATE_WORDS.search(message)) and res is not None and plan.intent != "explain_order",
                    active=store.active_orders())

    @app.post("/assistant/feedback")
    def feedback(user: Posted, message: Annotated[str, Form()] = "", understood: Annotated[str, Form()] = ""):
        store.add_feedback(user["username"], message, understood)
        return RedirectResponse("/assistant?thanks=1", 303)

    return app


def serve(raw: str, as_of: str | None, store_path: str, port: int, planner: str) -> int:
    import uvicorn
    store = Store(store_path)
    if not any(not u["disabled"] for u in store.users()):
        print("No accounts yet. Create one first:\n  warehouse-copilot user add <name> --role lead", file=sys.stderr)
        return 1
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            print(f"Port {port} is already in use. The app may already be running at http://localhost:{port}; "
                  "if not, choose another with --port.", file=sys.stderr)
            return 1
    try:
        ctx = AppContext.build(Path(raw), as_of=as_of)
    except ValueError as e:
        print(f"cannot use this data: {e}", file=sys.stderr)
        return 1
    app = create_app(ctx, store, HybridPlanner(LLMPlanner()) if planner == "hybrid" else RulePlanner())
    print(f"Open http://localhost:{port}  (Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    return 0
