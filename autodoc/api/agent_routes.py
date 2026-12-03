"""V3/V4 API routes: agentic requests, human approvals, maintenance consultation (MCP).

All routes reuse the API's authentication (bearer token, or the Telegram bot's shared secret +
mapped Telegram id). Authorization is enforced here AND again by the MCP server.
"""

# No `from __future__ import annotations`: FastAPI resolves the Depends() aliases at definition time.
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from autodoc.agent.service import ApprovalError
from autodoc.mcp_client import MCPBudget, MCPBudgetExceeded, MCPToolError
from autodoc.schemas import User


class AgentResponse(BaseModel):
    thread_id: str
    status: str
    question: str | None = None
    equipment_id: str | None = None
    answer: dict | None = None
    history: dict | None = None
    open_tickets: dict | None = None
    draft: dict | None = None
    approval: dict | None = None
    ticket: dict | None = None
    errors: list[str] = []
    trace: list[str] = []
    model_calls: int = 0
    mcp_calls: list[str] = []
    auto_seconds: float = 0.0


class ApproveBody(BaseModel):
    content_sha256: str = Field(min_length=64, max_length=64)


class RejectBody(BaseModel):
    reason: str = Field(default="", max_length=500)


class EditBody(BaseModel):
    title: str = Field(min_length=5, max_length=120)
    description: str = Field(min_length=10, max_length=2000)


def to_response(res) -> AgentResponse:
    st = res.state
    return AgentResponse(thread_id=res.thread_id, status=res.status, question=st.get("question"),
                         equipment_id=st.get("equipment_id"), answer=st.get("answer"), history=st.get("history"),
                         open_tickets=st.get("open_tickets"), draft=st.get("draft"), approval=st.get("approval"),
                         ticket=st.get("ticket"), errors=st.get("errors", []), trace=st.get("trace", []),
                         model_calls=st.get("model_calls", 0), mcp_calls=st.get("mcp_calls", []),
                         auto_seconds=st.get("auto_seconds", 0.0))


def build_router(svc, current_user, rate_limit) -> APIRouter:
    r = APIRouter()
    U = Annotated[User, Depends(current_user)]

    def _approval_error(exc: ApprovalError):
        raise HTTPException(exc.status_code, str(exc)) from exc

    @r.post("/agent/requests", response_model=AgentResponse, tags=["agent"])
    async def start(user: U,
                    question: Annotated[str, Form(min_length=3, max_length=2000)],
                    vehicle_model: Annotated[str | None, Form(max_length=60)] = None,
                    equipment_id: Annotated[str | None, Form(max_length=12)] = None,
                    request_ticket: Annotated[bool, Form()] = False,
                    image: Annotated[UploadFile | None, File()] = None) -> AgentResponse:
        s = svc()
        rate_limit(user, "agent")
        data = None
        if image is not None and image.filename:
            limit = s.settings.max_image_mb * 1024 * 1024
            data = await image.read(limit + 1)
            if len(data) > limit:
                raise HTTPException(413, f"image larger than {s.settings.max_image_mb} MB")
            from autodoc.vision.image_input import InvalidImage, prepare_image

            try:
                prepare_image(data, max_mb=s.settings.max_image_mb)
            except InvalidImage as exc:
                raise HTTPException(422, f"invalid image: {exc}") from exc
        res = await run_in_threadpool(s.agent.start, user, question, vehicle_model=vehicle_model or None,
                                      equipment_id=equipment_id or None, request_ticket=request_ticket, image=data)
        return to_response(res)

    @r.get("/agent/requests", tags=["agent"])
    def list_requests(user: U, status: str | None = None) -> list[dict]:
        return svc().agent.list_requests(user, status)

    @r.get("/agent/requests/{thread_id}", response_model=AgentResponse, tags=["agent"])
    def get_request(thread_id: str, user: U) -> AgentResponse:
        try:
            return to_response(svc().agent.get(thread_id, user))
        except ApprovalError as exc:
            _approval_error(exc)

    @r.get("/agent/approvals", tags=["agent"])
    def pending(user: U) -> list[dict]:
        if user.role != "chef_atelier":
            return [x for x in svc().agent.list_requests(user, "pending_approval")]
        return svc().agent.list_requests(user, "pending_approval")

    @r.post("/agent/approvals/{thread_id}/approve", response_model=AgentResponse, tags=["agent"])
    async def approve(thread_id: str, body: ApproveBody, user: U) -> AgentResponse:
        rate_limit(user, "approval")
        try:
            res = await run_in_threadpool(svc().agent.approve, thread_id, user, body.content_sha256)
        except ApprovalError as exc:
            _approval_error(exc)
        return to_response(res)

    @r.post("/agent/approvals/{thread_id}/reject", response_model=AgentResponse, tags=["agent"])
    def reject(thread_id: str, body: RejectBody, user: U) -> AgentResponse:
        try:
            return to_response(svc().agent.reject(thread_id, user, body.reason))
        except ApprovalError as exc:
            _approval_error(exc)

    @r.post("/agent/approvals/{thread_id}/edit", response_model=AgentResponse, tags=["agent"])
    def edit(thread_id: str, body: EditBody, user: U) -> AgentResponse:
        try:
            return to_response(svc().agent.edit(thread_id, user, body.title, body.description))
        except ApprovalError as exc:
            _approval_error(exc)

    @r.post("/agent/requests/{thread_id}/cancel", response_model=AgentResponse, tags=["agent"])
    def cancel(thread_id: str, user: U) -> AgentResponse:
        try:
            return to_response(svc().agent.cancel(thread_id, user))
        except ApprovalError as exc:
            _approval_error(exc)

    # ------------------------------------------------------- maintenance (MCP)
    def _mcp(call: str, equipment_id: str, user: User) -> dict[str, Any]:
        rate_limit(user, "mcp")
        try:
            return getattr(svc().mcp, call)(equipment_id, user, MCPBudget(max_calls=1))
        except MCPToolError as exc:
            msg = str(exc)
            raise HTTPException(404 if "introuvable" in msg else 422 if "invalide" in msg else 502, msg) from exc
        except MCPBudgetExceeded as exc:  # pragma: no cover - one call per route
            raise HTTPException(429, str(exc)) from exc

    @r.get("/maintenance/{equipment_id}/history", tags=["maintenance"])
    def history(equipment_id: str, user: U) -> dict:
        return _mcp("get_equipment_history", equipment_id, user)

    @r.get("/maintenance/{equipment_id}/tickets", tags=["maintenance"])
    def tickets(equipment_id: str, user: U) -> dict:
        return _mcp("get_open_tickets", equipment_id, user)

    @r.get("/maintenance/vehicles", tags=["maintenance"])
    def vehicles(user: U) -> list[dict]:
        """Vehicles of the user's groups (fictional fleet) — for selection menus."""
        from sqlalchemy import select

        from autodoc.maintenance.db import Vehicle, vehicle_dict

        with svc().maintenance_sessions() as sess:
            rows = sess.scalars(select(Vehicle).where(Vehicle.access_group.in_(user.groups)).order_by(Vehicle.equipment_id)).all()
            return [vehicle_dict(v) for v in rows]

    return r
