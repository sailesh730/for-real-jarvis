"""
app.py - FastAPI server for SaileshGPT.

Run:   python app.py        (then open http://127.0.0.1:8080)
Needs: templates/index.html, agent.py, rag.py, tools.py, database.py,
       model_config.py, system_tools.py, jarvis_routes.py in the same folder.

Optional environment variables (every one has a safe default):
  APP_HOST / APP_PORT / APP_RELOAD     server binding (default 127.0.0.1:8080, reload on)
  ALLOWED_HOSTS                        extra Host headers to accept, comma separated
  ALLOWED_ORIGINS                      extra browser origins allowed to POST, comma separated
  EXPOSE_ERRORS                        show real error text in the browser (default: loopback only)
  RATE_LIMIT_CHAT / RATE_LIMIT_UPLOAD  requests per minute per session, 0 disables (30 / 10)
  REPLY_TIMEOUT_SECONDS                how long a conversation counts as "busy" (default 600)
  HEARTBEAT_SECONDS                    keep-alive ping interval on streams (default 15)
  MAX_UPLOAD_MB                        maximum document upload size (default 100)
  UPLOAD_DIR                           temp folder for uploads (default: OS temp dir)
"""

import asyncio
import json
import logging
import os
import re
import secrets
import socket
import tempfile
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import urlopen

import certifi
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv()  # fallback: a .env found from the current directory
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

import uvicorn  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.responses import JSONResponse, Response, StreamingResponse  # noqa: E402
from fastapi.templating import Jinja2Templates  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from starlette.datastructures import Headers, MutableHeaders  # noqa: E402
from starlette.exceptions import HTTPException as StarletteHTTPException  # noqa: E402
from starlette.middleware.trustedhost import TrustedHostMiddleware  # noqa: E402

import database  # noqa: E402
from database import (  # noqa: E402
    SessionLocal,
    create_or_update_conversation,
    get_chat_history,
    get_user_conversation,
    get_user_conversations,
    init_db,
    save_chat_message,
)
from jarvis_routes import build_router, is_local_request  # noqa: E402
from jarvis_telemetry import build_telemetry_router  # noqa: E402
from model_config import (  # noqa: E402
    DEFAULT_MODEL,
    LEGACY_MODEL_ALIASES,
    MODEL_IDS,
    MODEL_OPTIONS,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("saileshgpt")


# ==========================================================================
# Configuration
# ==========================================================================
def env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def env_list(name: str) -> list:
    return [item.strip() for item in os.getenv(name, "").split(",") if item.strip()]


HOST = os.getenv("APP_HOST", "127.0.0.1")
PORT = env_int("APP_PORT", 8080)
IS_LOOPBACK = HOST in {"127.0.0.1", "localhost", "::1"}

EXPOSE_ERRORS = env_bool("EXPOSE_ERRORS", IS_LOOPBACK)
RATE_LIMIT_CHAT = env_int("RATE_LIMIT_CHAT", 30)
RATE_LIMIT_UPLOAD = env_int("RATE_LIMIT_UPLOAD", 10)
REPLY_TIMEOUT_SECONDS = env_int("REPLY_TIMEOUT_SECONDS", 600)
HEARTBEAT_SECONDS = env_int("HEARTBEAT_SECONDS", 15)

SESSION_COOKIE = "sailesh_session"
SESSION_PATTERN = re.compile(r"[A-Za-z0-9_-]{40,50}")
THREAD_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,80}")
ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".py", ".csv"}
AGENT_TYPES = {"general", "travel", "jarvis"}
MAX_UPLOAD_MB = max(100, env_int("MAX_UPLOAD_MB", 100))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_MESSAGE_CHARS = 10_000
MAX_JSON_BYTES = MAX_MESSAGE_CHARS * 4 + 4096  # worst case: 4 bytes per character

# Uploads go to the OS temp folder, NOT the project folder. Uploaded .py files inside the
# project would make uvicorn's --reload restart the server in the middle of the request.
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR") or Path(tempfile.gettempdir()) / "saileshgpt_uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
(BASE_DIR / "data").mkdir(exist_ok=True)

# localhost / 127.0.0.1 are always safe Host values. A DNS-rebinding attack has to use the
# attacker's own domain, so rejecting unknown Hosts stops a web page from driving Jarvis.
ALLOWED_HOSTS = ["localhost", "127.0.0.1"] + env_list("ALLOWED_HOSTS")
if not IS_LOOPBACK and not env_list("ALLOWED_HOSTS"):
    ALLOWED_HOSTS = ["*"]
ALLOWED_ORIGINS = {origin.rstrip("/").lower() for origin in env_list("ALLOWED_ORIGINS")}

START_TIME = time.time()


# ==========================================================================
# Small helpers
# ==========================================================================
SECRET_PATTERN = re.compile(
    r"(sk-[A-Za-z0-9_\-]{10,}|AIza[0-9A-Za-z_\-]{20,}|gsk_[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9._\-]{10,})"
)


def error_text(exc: Exception, request_id: str = "-") -> str:
    """Browser-safe error message. Real text is shown only when EXPOSE_ERRORS is on,
    and anything that looks like an API key is redacted either way."""
    if EXPOSE_ERRORS:
        text = SECRET_PATTERN.sub("[redacted]", str(exc)).strip()[:400]
        if text:
            return text
    return f"Chat request failed. Check the server logs (ref {request_id})."


def clean_title(text: str, fallback: str = "New conversation") -> str:
    return " ".join(text.split())[:80] or fallback


def validate_thread_id(thread_id: str) -> str:
    if not THREAD_ID_PATTERN.fullmatch(thread_id or ""):
        raise HTTPException(status_code=400, detail="Invalid conversation ID.")
    return thread_id


def safe_display_name(filename: Optional[str]) -> str:
    name = Path((filename or "").replace("\\", "/")).name
    return re.sub(r"[\x00-\x1f\x7f]", "", name).strip()[:150]


def sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def purge_stale_uploads(max_age_seconds: int = 3600) -> None:
    """Remove temp files left behind by a crash."""
    cutoff = time.time() - max_age_seconds
    for path in UPLOAD_DIR.glob("*"):
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            pass


# ==========================================================================
# Rate limiting and per-conversation locking
# ==========================================================================
class RateLimiter:
    """In-memory sliding-window limiter. Returns 0 if allowed, else seconds to wait."""

    def __init__(self) -> None:
        self._hits: dict = {}
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, window: float) -> int:
        now = time.monotonic()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] > window:
                hits.popleft()
            if len(hits) >= limit:
                return max(1, int(window - (now - hits[0])) + 1)
            hits.append(now)
            if len(self._hits) > 5000:  # keep memory bounded
                for stale in [k for k, v in self._hits.items() if not v or now - v[-1] > 3600]:
                    self._hits.pop(stale, None)
            return 0


rate_limiter = RateLimiter()


def enforce_rate_limit(request: Request, session_id: str, bucket: str, limit: int) -> None:
    if limit <= 0:
        return
    client_ip = request.client.host if request.client else "unknown"
    # Per session, plus a looser per-IP cap so rotating fake cookies doesn't bypass it.
    retry = rate_limiter.check(f"{bucket}:s:{session_id}", limit, 60) or rate_limiter.check(
        f"{bucket}:ip:{client_ip}", limit * 3, 60
    )
    if retry:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please slow down a little.",
            headers={"Retry-After": str(retry)},
        )


class ThreadGuard:
    """Allows one in-flight reply per conversation. Each claim has a lease, so a crashed
    worker can never lock a conversation forever."""

    def __init__(self, lease_seconds: int) -> None:
        self._active: dict = {}
        self._lock = threading.Lock()
        self._lease = lease_seconds

    def acquire(self, thread_id: str) -> Optional[str]:
        now = time.monotonic()
        with self._lock:
            current = self._active.get(thread_id)
            if current and now - current[1] < self._lease:
                return None
            token = secrets.token_hex(4)
            self._active[thread_id] = (token, now)
            return token

    def release(self, thread_id: str, token: Optional[str]) -> None:
        with self._lock:
            current = self._active.get(thread_id)
            if current and current[0] == token:
                self._active.pop(thread_id, None)

    def is_active(self, thread_id: str) -> bool:
        with self._lock:
            current = self._active.get(thread_id)
            return bool(current and time.monotonic() - current[1] < self._lease)


thread_guard = ThreadGuard(REPLY_TIMEOUT_SECONDS)


def claim_thread(thread_id: str) -> str:
    token = thread_guard.acquire(thread_id)
    if token is None:
        raise HTTPException(
            status_code=409,
            detail="This conversation is still generating a reply. Wait for it to finish.",
        )
    return token


# ==========================================================================
# App, middleware and error handling
# ==========================================================================
@asynccontextmanager
async def lifespan(_: FastAPI):
    await run_in_threadpool(init_db)
    await run_in_threadpool(purge_stale_uploads)
    if not (BASE_DIR / "templates" / "index.html").exists():
        logger.warning("templates/index.html not found - the home page will fail to load.")
    if not IS_LOOPBACK and not env_list("ALLOWED_HOSTS"):
        logger.warning(
            "Listening on %s with no ALLOWED_HOSTS set: any Host header is accepted. "
            "Set ALLOWED_HOSTS to your domain or IP to block DNS-rebinding attacks.",
            HOST,
        )
    yield


UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{8,64}")
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",  # stops clickjacking of the Jarvis approval buttons
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}
BODY_LIMITS = {
    "/chat": MAX_JSON_BYTES,
    "/chat/stream": MAX_JSON_BYTES,
    "/upload": MAX_UPLOAD_BYTES + 1024 * 1024,  # file + multipart overhead
}


def origin_allowed(headers: Headers) -> bool:
    """Block cross-site POST/PUT/PATCH/DELETE. No Origin header = not a browser = allowed."""
    origin = headers.get("origin")
    if origin is None:
        return True
    origin = origin.rstrip("/").lower()
    if origin == "null":
        return False
    if origin in ALLOWED_ORIGINS:
        return True
    return urlparse(origin).netloc == (headers.get("host") or "").lower()


class RequestContextMiddleware:
    """Pure-ASGI middleware (safe for streaming): request IDs, origin check, early body-size
    rejection, security headers and one access-log line per request."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        incoming = headers.get("x-request-id", "")
        request_id = incoming if REQUEST_ID_PATTERN.fullmatch(incoming) else uuid.uuid4().hex[:12]
        scope.setdefault("state", {})["request_id"] = request_id
        method, path = scope["method"], scope["path"]

        rejection = None
        if method in UNSAFE_METHODS and not origin_allowed(headers):
            rejection = ("Cross-origin request blocked.", 403)
        elif method == "POST" and path in BODY_LIMITS:
            declared = headers.get("content-length", "")
            if declared.isdigit() and int(declared) > BODY_LIMITS[path]:
                rejection = ("Request body is too large.", 413)
        if rejection:
            logger.warning("%s %s rejected: %s [%s]", method, path, rejection[0], request_id)
            response = JSONResponse(
                {"error": rejection[0]},
                status_code=rejection[1],
                headers={"X-Request-ID": request_id},
            )
            await response(scope, receive, send)
            return

        started = time.perf_counter()
        status = 500

        async def send_wrapper(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                out = MutableHeaders(scope=message)
                out["X-Request-ID"] = request_id
                for key, value in SECURITY_HEADERS.items():
                    out.setdefault(key, value)
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            if path != "/health":
                logger.info(
                    "%s %s -> %s (%.0f ms) [%s]",
                    method, path, status, (time.perf_counter() - started) * 1000, request_id,
                )


app = FastAPI(title="SaileshGPT", lifespan=lifespan)
app.add_middleware(RequestContextMiddleware)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)  # added last = runs first
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


# The front-end reads data.error, so every error leaves the server in that shape.
@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_: Request, exc: StarletteHTTPException):
    return JSONResponse(
        {"error": exc.detail}, status_code=exc.status_code, headers=getattr(exc, "headers", None)
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError):
    message = "Invalid request."
    errors = exc.errors()
    if errors:
        location = ".".join(
            str(part) for part in errors[0].get("loc", ()) if part not in ("body", "query", "path", "form")
        )
        message = f"Invalid request: {location or 'body'} - {errors[0].get('msg', 'invalid value')}."
    return JSONResponse({"error": message}, status_code=422)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", "-")
    logger.error("Unhandled error [%s]", request_id, exc_info=exc)
    return JSONResponse({"error": error_text(exc, request_id)}, status_code=500)


def get_browser_session_id(request: Request) -> str:
    session_id = request.cookies.get(SESSION_COOKIE, "")
    if not SESSION_PATTERN.fullmatch(session_id):
        raise HTTPException(status_code=401, detail="Refresh the page to start a session.")
    return session_id


# Voice (ElevenLabs) and PC-control approval endpoints live in jarvis_routes.py.
app.include_router(build_router(get_browser_session_id))
app.include_router(build_telemetry_router(get_browser_session_id, is_local_request))


# ==========================================================================
# Pages, models and health
# ==========================================================================
@app.get("/")
async def home(request: Request):
    response = templates.TemplateResponse(request=request, name="index.html", context={})
    if not SESSION_PATTERN.fullmatch(request.cookies.get(SESSION_COOKIE, "")):
        response.set_cookie(
            key=SESSION_COOKIE,
            value=secrets.token_urlsafe(32),
            max_age=60 * 60 * 24 * 365,
            httponly=True,
            secure=request.url.scheme == "https",
            samesite="lax",
        )
    return response


@app.get("/models")
async def list_models():
    return JSONResponse(
        {
            "default_model": DEFAULT_MODEL,
            "models": [{"id": model_id, "label": label} for model_id, label in MODEL_OPTIONS],
        }
    )


@app.get("/health")
def health():
    db = SessionLocal()
    try:
        list(get_user_conversations(db, "__healthcheck__"))
        return JSONResponse({"status": "ok", "uptime_seconds": int(time.time() - START_TIME)})
    except Exception:
        logger.exception("Health check failed")
        return JSONResponse({"status": "error"}, status_code=503)
    finally:
        db.close()


# ==========================================================================
# Conversations (plain `def` endpoints run in the threadpool, so DB calls don't block)
# ==========================================================================
class RenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)


def _require_db_function(name: str):
    func = getattr(database, name, None)
    if func is None:
        raise HTTPException(
            status_code=501,
            detail=f"Deleting is not set up yet: add '{name}' to database.py.",
        )
    return func


def _cleanup_thread_data(thread_id: str) -> None:
    """Best-effort removal of a chat's uploaded-document chunks and agent context."""
    try:
        from rag import delete_thread_documents

        delete_thread_documents(thread_id)
    except Exception:
        logger.warning("Could not delete documents for %s", thread_id, exc_info=True)
    try:
        from agent import delete_thread_state

        delete_thread_state(thread_id)
    except Exception:
        logger.warning("Could not delete agent state for %s", thread_id, exc_info=True)


@app.get("/conversations")
def list_conversations(
    request: Request,
    q: str = "",
    limit: int = Query(200, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    """Newest-first list. Optional ?q= title search and ?limit=/?offset= paging.
    The total match count is returned in the X-Total-Count header."""
    session_id = get_browser_session_id(request)
    db = SessionLocal()
    try:
        items = list(get_user_conversations(db, session_id))
        needle = q.strip().lower()
        if needle:
            items = [c for c in items if needle in (c.title or "").lower()]
        page = items[offset : offset + limit]
        return JSONResponse(
            [
                {
                    "thread_id": c.thread_id,
                    "title": c.title or "New conversation",
                    "updated_at": c.updated_at.isoformat() if c.updated_at else None,
                }
                for c in page
            ],
            headers={"X-Total-Count": str(len(items))},
        )
    finally:
        db.close()


@app.get("/conversations/{thread_id}")
def load_conversation(thread_id: str, request: Request):
    session_id = get_browser_session_id(request)
    validate_thread_id(thread_id)
    db = SessionLocal()
    try:
        conversation = get_user_conversation(db, thread_id, session_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return JSONResponse(
            {
                "thread_id": conversation.thread_id,
                "title": conversation.title or "New conversation",
                "messages": [
                    {"role": m.role, "content": m.content} for m in get_chat_history(db, thread_id)
                ],
            }
        )
    finally:
        db.close()


@app.patch("/conversations/{thread_id}")
def rename_conversation(thread_id: str, body: RenameRequest, request: Request):
    session_id = get_browser_session_id(request)
    validate_thread_id(thread_id)
    title = clean_title(body.title, fallback="")
    if not title:
        raise HTTPException(status_code=400, detail="Title cannot be empty.")
    db = SessionLocal()
    try:
        if get_user_conversation(db, thread_id, session_id) is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        create_or_update_conversation(db, thread_id=thread_id, user_id=session_id, title=title)
    finally:
        db.close()
    return JSONResponse({"thread_id": thread_id, "title": title})


@app.get("/conversations/{thread_id}/export")
def export_conversation(thread_id: str, request: Request, fmt: str = Query("md", alias="format")):
    """Download a conversation as Markdown (?format=md) or JSON (?format=json)."""
    session_id = get_browser_session_id(request)
    validate_thread_id(thread_id)
    if fmt not in {"md", "json"}:
        raise HTTPException(status_code=400, detail="Format must be 'md' or 'json'.")
    db = SessionLocal()
    try:
        conversation = get_user_conversation(db, thread_id, session_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        title = conversation.title or "New conversation"
        messages = [{"role": m.role, "content": m.content} for m in get_chat_history(db, thread_id)]
    finally:
        db.close()

    if fmt == "json":
        body = json.dumps(
            {"thread_id": thread_id, "title": title, "messages": messages},
            ensure_ascii=False,
            indent=2,
        )
        media_type = "application/json"
    else:
        parts = [f"# {title}", ""]
        for m in messages:
            speaker = "You" if m["role"] == "user" else "SaileshGPT"
            parts += [f"## {speaker}", "", m["content"], ""]
        body = "\n".join(parts)
        media_type = "text/markdown"

    slug = re.sub(r"[^A-Za-z0-9]+", "-", title).strip("-")[:50] or "conversation"
    return Response(
        body,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{slug}.{fmt}"'},
    )


@app.delete("/conversations/{thread_id}")
def delete_conversation(thread_id: str, request: Request):
    session_id = get_browser_session_id(request)
    validate_thread_id(thread_id)
    delete_one = _require_db_function("delete_user_conversation")
    if thread_guard.is_active(thread_id):
        raise HTTPException(status_code=409, detail="Wait for the reply to finish before deleting.")
    db = SessionLocal()
    try:
        if get_user_conversation(db, thread_id, session_id) is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        delete_one(db, thread_id, session_id)
    finally:
        db.close()
    _cleanup_thread_data(thread_id)
    return JSONResponse({"ok": True})


@app.delete("/conversations")
def delete_all_conversations(request: Request):
    session_id = get_browser_session_id(request)
    delete_all = _require_db_function("delete_user_conversations")
    db = SessionLocal()
    try:
        thread_ids = [c.thread_id for c in get_user_conversations(db, session_id)]
        if any(thread_guard.is_active(t) for t in thread_ids):
            raise HTTPException(
                status_code=409, detail="Wait for running replies to finish before deleting."
            )
        delete_all(db, session_id)
    finally:
        db.close()
    for thread_id in thread_ids:
        _cleanup_thread_data(thread_id)
    return JSONResponse({"ok": True, "deleted": len(thread_ids)})


# ==========================================================================
# Chat
# ==========================================================================
@dataclass(frozen=True)
class ChatJob:
    session_id: str
    message: str
    thread_id: str
    is_new: bool
    model_id: str
    agent_type: str


def thread_belongs_to_session(thread_id: str, session_id: str) -> bool:
    db = SessionLocal()
    try:
        return get_user_conversation(db, thread_id, session_id) is not None
    finally:
        db.close()


async def prepare_chat_job(request: Request) -> ChatJob:
    """Validate a chat request. Raises HTTPException (-> {"error": ...}) on any problem."""
    session_id = get_browser_session_id(request)
    enforce_rate_limit(request, session_id, "chat", RATE_LIMIT_CHAT)

    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body.") from None
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Invalid JSON body.")

    message = payload.get("message")
    message = message.strip() if isinstance(message, str) else ""
    if not message:
        raise HTTPException(status_code=400, detail="Message is required.")
    if len(message) > MAX_MESSAGE_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"Message is too long (max {MAX_MESSAGE_CHARS} characters).",
        )

    thread_id = payload.get("thread_id")
    if thread_id is not None and not isinstance(thread_id, str):
        raise HTTPException(status_code=400, detail="Invalid conversation ID.")
    is_new = not thread_id
    if thread_id:
        validate_thread_id(thread_id)
        if not await run_in_threadpool(thread_belongs_to_session, thread_id, session_id):
            raise HTTPException(status_code=404, detail="Conversation not found.")
    else:
        thread_id = f"chat_{uuid.uuid4().hex}"

    model_id = payload.get("model_id") or DEFAULT_MODEL
    if isinstance(model_id, str):
        model_id = LEGACY_MODEL_ALIASES.get(model_id, model_id)
    if not isinstance(model_id, str) or model_id not in MODEL_IDS:
        raise HTTPException(status_code=400, detail="Select a supported model.")

    agent_type = payload.get("agent") or "general"
    if not isinstance(agent_type, str) or agent_type not in AGENT_TYPES:
        raise HTTPException(status_code=400, detail="Select a supported assistant.")
    if agent_type == "jarvis" and not is_local_request(request):
        raise HTTPException(status_code=403, detail="Jarvis can only be used from this computer.")

    return ChatJob(session_id, message, thread_id, is_new, model_id, agent_type)


def save_chat_turn(job: ChatJob, reply: str) -> str:
    db = SessionLocal()
    try:
        conversation = create_or_update_conversation(
            db,
            thread_id=job.thread_id,
            user_id=job.session_id,
            title=clean_title(job.message) if job.is_new else None,
        )
        save_chat_message(db, job.thread_id, "user", job.message)
        save_chat_message(db, job.thread_id, "assistant", reply)
        return conversation.title or "New conversation"
    finally:
        db.close()


def run_chat(job: ChatJob):
    from agent import get_reply_chunks  # imported here so a setup problem shows up as a chat error

    reply = "".join(
        get_reply_chunks(job.message, job.thread_id, job.model_id, job.agent_type)
    ).strip()
    reply = reply or "I did not receive a response."
    return reply, save_chat_turn(job, reply)


@app.post("/chat")
async def chat(request: Request):
    job = await prepare_chat_job(request)
    request_id = getattr(request.state, "request_id", "-")
    token = claim_thread(job.thread_id)
    try:
        reply, title = await run_in_threadpool(run_chat, job)
        return JSONResponse({"reply": reply, "thread_id": job.thread_id, "title": title})
    except Exception as exc:
        logger.exception("Chat request failed [%s]", request_id)
        return JSONResponse({"error": error_text(exc, request_id)}, status_code=500)
    finally:
        thread_guard.release(job.thread_id, token)


_DONE = object()


@app.post("/chat/stream")
async def chat_stream(request: Request):
    job = await prepare_chat_job(request)
    request_id = getattr(request.state, "request_id", "-")
    token = claim_thread(job.thread_id)

    async def event_stream():
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        stop_requested = threading.Event()
        reply_parts: list = []
        saved = False

        def emit(item) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:  # event loop already closed during shutdown
                pass

        def produce() -> None:
            """Runs the (blocking) agent in a worker thread and feeds the queue."""
            events = None
            try:
                from agent import get_reply_events

                events = get_reply_events(job.message, job.thread_id, job.model_id, job.agent_type)
                for event in events:
                    if stop_requested.is_set():
                        break
                    emit(event)
            except Exception as exc:
                logger.exception("Streaming chat request failed [%s]", request_id)
                emit(exc)
            finally:
                close = getattr(events, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
                emit(_DONE)

        producer = loop.run_in_executor(None, produce)
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=HEARTBEAT_SECONDS)
                except asyncio.TimeoutError:
                    # Keeps proxies from closing a quiet stream; a dead client fails this write.
                    yield sse({"type": "ping"})
                    continue

                if item is _DONE:
                    break
                if isinstance(item, Exception):
                    yield sse({"type": "error", "message": error_text(item, request_id)})
                    return
                if item.get("type") == "delta":
                    reply_parts.append(item.get("text", ""))
                yield sse(item)

            reply = "".join(reply_parts).strip() or "I did not receive a response."
            title = await run_in_threadpool(save_chat_turn, job, reply)
            saved = True
            yield sse(
                {
                    "type": "complete",
                    "thread_id": job.thread_id,
                    "title": title,
                    "reply": reply,
                    "model_id": job.model_id,
                }
            )
        finally:
            # Runs on normal end, errors AND client disconnects (stop button / closed tab).
            stop_requested.set()
            partial = "".join(reply_parts).strip()
            if not saved and partial:
                try:
                    save_chat_turn(job, partial + "\n\n*(response interrupted)*")
                except Exception:
                    logger.warning("Could not save partial reply [%s]", request_id, exc_info=True)
            # Free the conversation only once the worker has really stopped.
            producer.add_done_callback(lambda _: thread_guard.release(job.thread_id, token))

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ==========================================================================
# Upload
# ==========================================================================
def get_or_create_upload_thread(thread_id, session_id, original_name):
    """Returns (thread_id, title, created_now), or None if the thread isn't this session's."""
    if not thread_id:
        return f"chat_{uuid.uuid4().hex}", clean_title(original_name), True
    db = SessionLocal()
    try:
        conversation = get_user_conversation(db, thread_id, session_id)
        if conversation is None:
            return None
        return thread_id, conversation.title or clean_title(original_name), False
    finally:
        db.close()


def save_upload_messages(session_id, thread_id, title, original_name, confirmation):
    db = SessionLocal()
    try:
        create_or_update_conversation(db, thread_id=thread_id, user_id=session_id, title=title)
        save_chat_message(db, thread_id, "user", f"Uploaded file: {original_name}")
        save_chat_message(db, thread_id, "assistant", confirmation)
    finally:
        db.close()


def content_matches_extension(extension: str, head: bytes) -> bool:
    """Cheap sanity check so a renamed binary can't reach the document parsers."""
    if extension == ".pdf":
        return b"%PDF" in head[:1024]
    if extension == ".docx":
        return head.startswith(b"PK\x03\x04")
    return b"\x00" not in head  # text-like files must not contain NUL bytes


@app.post("/upload")
async def upload_file(
    request: Request,
    file: UploadFile = File(...),
    thread_id: Optional[str] = Form(default=None),
):
    session_id = get_browser_session_id(request)
    enforce_rate_limit(request, session_id, "upload", RATE_LIMIT_UPLOAD)

    original_name = safe_display_name(file.filename)
    extension = Path(original_name).suffix.lower()
    if not original_name or extension not in ALLOWED_UPLOAD_EXTENSIONS:
        await file.close()
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload PDF, DOCX, TXT, MD, PY, or CSV files.",
        )
    if thread_id:
        validate_thread_id(thread_id)

    thread = await run_in_threadpool(get_or_create_upload_thread, thread_id, session_id, original_name)
    if thread is None:
        await file.close()
        raise HTTPException(status_code=404, detail="Conversation not found.")
    thread_id, title, created_now = thread

    stored_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{extension}"
    total_bytes = 0
    try:
        with stored_path.open("xb") as destination:
            while chunk := await file.read(1024 * 1024):
                if total_bytes == 0 and not content_matches_extension(extension, chunk[:2048]):
                    raise HTTPException(
                        status_code=400,
                        detail=f"This doesn't look like a valid {extension} file.",
                    )
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File is too large. Maximum upload size is {MAX_UPLOAD_MB} MB.",
                    )
                await run_in_threadpool(destination.write, chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")

        from rag import add_document_to_rag  # imported here so a setup problem shows up as an upload error

        result = await run_in_threadpool(
            add_document_to_rag, str(stored_path), thread_id, source_name=original_name
        )
        confirmation = f"Uploaded and indexed {original_name} ({result['chunks']} text chunks)."
        await run_in_threadpool(
            save_upload_messages, session_id, thread_id, title, original_name, confirmation
        )
        return JSONResponse(
            {
                "thread_id": thread_id,
                "title": title,
                "filename": original_name,
                "chunks": result["chunks"],
                "message": confirmation,
            }
        )
    except HTTPException:
        if created_now:
            await run_in_threadpool(_cleanup_thread_data, thread_id)
        raise
    except ValueError as exc:
        if created_now:
            await run_in_threadpool(_cleanup_thread_data, thread_id)
        raise HTTPException(status_code=400, detail=str(exc)[:300]) from None
    except Exception as exc:
        request_id = getattr(request.state, "request_id", "-")
        logger.exception("Upload failed [%s]", request_id)
        if created_now:
            await run_in_threadpool(_cleanup_thread_data, thread_id)
        return JSONResponse(
            {"error": f"Upload failed: {error_text(exc, request_id)}"}, status_code=500
        )
    finally:
        stored_path.unlink(missing_ok=True)  # the text is indexed; the raw file isn't needed
        await file.close()


def _port_bind_error(host: str, port: int) -> Optional[OSError]:
    try:
        addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        for family, socket_type, protocol, _, address in addresses:
            with socket.socket(family, socket_type, protocol) as probe:
                probe.bind(address)
    except OSError as exc:
        return exc
    return None


def _existing_saileshgpt_url(host: str, port: int) -> Optional[str]:
    probe_host = host
    if host in {"0.0.0.0", "::", ""}:
        probe_host = "::1" if ":" in host else "127.0.0.1"
    elif host == "localhost":
        probe_host = "127.0.0.1"
    url_host = f"[{probe_host}]" if ":" in probe_host else probe_host
    base_url = f"http://{url_host}:{port}"

    try:
        with urlopen(f"{base_url}/models", timeout=1) as response:
            payload = json.load(response)
    except (OSError, URLError, ValueError):
        return None

    if (
        response.status == 200
        and isinstance(payload, dict)
        and isinstance(payload.get("default_model"), str)
        and isinstance(payload.get("models"), list)
    ):
        return base_url
    return None


if __name__ == "__main__":
    port_error = _port_bind_error(HOST, PORT)
    if port_error:
        existing_url = _existing_saileshgpt_url(HOST, PORT)
        if existing_url:
            logger.info(
                "SaileshGPT is already running at %s; not starting a second instance.",
                existing_url,
            )
        else:
            logger.error(
                "Cannot bind SaileshGPT to %s:%s (%s). Stop the process using that port "
                "or set APP_PORT to an available port.",
                HOST,
                PORT,
                port_error,
            )
            raise SystemExit(1)
    else:
        # 127.0.0.1 keeps the dev server private. To share it on your network set
        # APP_HOST=0.0.0.0 and ALLOWED_HOSTS=<your-ip-or-domain>.
        uvicorn.run(
            "app:app",
            host=HOST,
            port=PORT,
            reload=env_bool("APP_RELOAD", True),
            app_dir=str(BASE_DIR),
            access_log=False,  # RequestContextMiddleware logs one line per request instead
        )