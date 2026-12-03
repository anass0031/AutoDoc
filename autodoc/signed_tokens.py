"""HMAC-signed, expiring tokens shared by the backend and the MCP server.

* caller token   — who is calling the MCP tools (user id, role, groups); issued by the backend
                   for one request, verified by the MCP server on EVERY call (server-side authorization).
* approval token — a workshop manager's approval bound to the EXACT ticket content
                   (sha256 of equipment_id|title|description), the approver and an idempotency key;
                   any modification of the content invalidates it; it expires.

Format: base64url(json payload) "." base64url(HMAC-SHA256(secret, payload)).
The secret comes from AUTODOC_MCP_SECRET (or config/mcp_secret.local, git-ignored, for local runs).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from pathlib import Path

from autodoc.config import PROJECT_ROOT


class TokenError(ValueError):
    pass


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def load_secret(explicit: str | None = None) -> bytes:
    if explicit:
        return explicit.encode()
    path = PROJECT_ROOT / "config" / "mcp_secret.local"
    if not path.exists():
        path.write_text(secrets.token_urlsafe(48), encoding="utf-8")
    return path.read_text(encoding="utf-8").strip().encode()


def sign(payload: dict, secret: bytes, ttl_s: int) -> str:
    body = dict(payload)
    body["exp"] = int(time.time()) + ttl_s
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    sig = hmac.new(secret, raw, hashlib.sha256).digest()
    return f"{_b64(raw)}.{_b64(sig)}"


def verify(token: str, secret: bytes, *, purpose: str) -> dict:
    try:
        raw_b64, sig_b64 = token.split(".", 1)
        raw = _unb64(raw_b64)
        sig = _unb64(sig_b64)
    except Exception as exc:
        raise TokenError("malformed token") from exc
    if not hmac.compare_digest(hmac.new(secret, raw, hashlib.sha256).digest(), sig):
        raise TokenError("invalid signature")
    payload = json.loads(raw)
    if payload.get("purpose") != purpose:
        raise TokenError("wrong token purpose")
    if int(payload.get("exp", 0)) < time.time():
        raise TokenError("token expired")
    return payload


def content_hash(equipment_id: str, title: str, description: str) -> str:
    return hashlib.sha256(f"{equipment_id}\x1f{title}\x1f{description}".encode("utf-8")).hexdigest()


def caller_token(user, secret: bytes, ttl_s: int = 300) -> str:
    return sign({"purpose": "mcp_caller", "sub": user.user_id, "role": user.role, "groups": list(user.groups)},
                secret, ttl_s)


def approval_token(approver, equipment_id: str, title: str, description: str, idempotency_key: str,
                   secret: bytes, ttl_s: int = 600) -> str:
    return sign({"purpose": "ticket_approval", "approver": approver.user_id, "role": approver.role,
                 "groups": list(approver.groups), "content_sha256": content_hash(equipment_id, title, description),
                 "equipment_id": equipment_id, "idempotency_key": idempotency_key}, secret, ttl_s)
