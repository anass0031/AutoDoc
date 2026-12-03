"""Agent service: runs the LangGraph workflow and manages human approvals (promptV4 §4).

* ``start``   runs a request until it ends or stops at the approval interrupt;
* ``approve`` (workshop manager only, groups covering the vehicle, EXACT content hash shown to the
  manager, draft not expired) resumes the run; the MCP server re-checks the signed approval;
* ``reject`` / ``cancel`` / ``edit`` (an edit creates a new draft that needs a new approval);
* a request index (SQLite) lists pending approvals per user; the run state itself is in the
  LangGraph checkpoint (SQLite), so a pending approval survives an API restart.
"""

from __future__ import annotations

import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from langgraph.types import Command

from autodoc.agent.graph import TERMINAL, AgentDeps, build_graph
from autodoc.schemas import User


class ApprovalError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class AgentResult:
    thread_id: str
    status: str
    state: dict


_INDEX_SQL = """
CREATE TABLE IF NOT EXISTS agent_requests (
    thread_id TEXT PRIMARY KEY, requester TEXT NOT NULL, status TEXT NOT NULL, equipment_id TEXT,
    vehicle_group TEXT, title TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
"""


class AgentService:
    def __init__(self, deps: AgentDeps, db_path: str | Path, vehicle_group_of=None):
        from langgraph.checkpoint.sqlite import SqliteSaver

        self.deps = deps
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(self.db_path, check_same_thread=False)
        self._con.executescript(_INDEX_SQL)
        self._lock = threading.RLock()
        self.graph = build_graph(deps, SqliteSaver(self._con))
        # plate -> vp/vu, used for the backend-side approver check (the MCP server checks again)
        self.vehicle_group_of = vehicle_group_of or (lambda plate: None)

    def _cfg(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": self.deps.settings.agent_recursion_limit}

    def _index(self, thread_id: str, state: dict) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        draft = state.get("draft") or {}
        eq = state.get("equipment_id")
        with self._lock:
            self._con.execute(
                "INSERT INTO agent_requests(thread_id, requester, status, equipment_id, vehicle_group, title, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(thread_id) DO UPDATE SET status=excluded.status, "
                "title=excluded.title, vehicle_group=COALESCE(excluded.vehicle_group, agent_requests.vehicle_group), "
                "updated_at=excluded.updated_at",
                (thread_id, state["user"]["user_id"], state.get("status", "error"), eq,
                 self.vehicle_group_of(eq) if eq else None, draft.get("title"), now, now))
            self._con.commit()

    def _result(self, thread_id: str) -> AgentResult:
        snap = self.graph.get_state(self._cfg(thread_id))
        state = dict(snap.values)
        if snap.next and "human_approval" in snap.next:
            state["status"] = "pending_approval"
        self._index(thread_id, state)
        return AgentResult(thread_id, state.get("status", "error"), state)

    # ------------------------------------------------------------------ API
    def start(self, user: User, question: str, *, vehicle_model: str | None = None, equipment_id: str | None = None,
              request_ticket: bool = False, image: bytes | None = None) -> AgentResult:
        thread_id = uuid.uuid4().hex
        if image:
            self.deps.images[thread_id] = image
        self.graph.invoke({"thread_id": thread_id, "user": user.model_dump(), "question": question,
                           "vehicle_model": vehicle_model, "equipment_id": equipment_id,
                           "request_ticket": request_ticket, "has_image": bool(image), "trace": [], "auto_seconds": 0.0},
                          self._cfg(thread_id))
        return self._result(thread_id)

    def get(self, thread_id: str, user: User) -> AgentResult:
        res = self._existing(thread_id)
        if not self._can_view(user, res.state):
            raise ApprovalError(404, "demande introuvable")
        return res

    def _existing(self, thread_id: str) -> AgentResult:
        snap = self.graph.get_state(self._cfg(thread_id))
        if not snap.values:
            raise ApprovalError(404, "demande introuvable")
        return self._result(thread_id)

    def _can_view(self, user: User, state: dict) -> bool:
        if state["user"]["user_id"] == user.user_id:
            return True
        group = self.vehicle_group_of(state.get("equipment_id")) if state.get("equipment_id") else None
        return user.role == "chef_atelier" and (group is None or group in user.groups)

    def _pending(self, thread_id: str) -> AgentResult:
        res = self._existing(thread_id)
        if res.status != "pending_approval":
            raise ApprovalError(409, f"aucune approbation en attente (statut : {res.status})")
        return res

    def approve(self, thread_id: str, approver: User, content_sha256: str) -> AgentResult:
        res = self._pending(thread_id)
        draft = res.state["draft"]
        if approver.role != "chef_atelier":
            raise ApprovalError(403, "seul un chef d'atelier peut approuver un ordre de réparation")
        group = self.vehicle_group_of(draft["equipment_id"])
        if group is not None and group not in approver.groups:
            raise ApprovalError(403, "ce véhicule n'appartient pas à vos groupes")
        if content_sha256 != draft["content_sha256"]:
            raise ApprovalError(409, "le contenu approuvé ne correspond pas au brouillon actuel (modifié ?) : "
                                     "relisez le brouillon et approuvez à nouveau")
        if datetime.fromisoformat(draft["expires_at"]) < datetime.now(timezone.utc):
            self.graph.invoke(Command(resume={"decision": "approve", "by": approver.model_dump(),
                                              "content_sha256": content_sha256}), self._cfg(thread_id))
            raise ApprovalError(410, "approbation expirée : le brouillon doit être préparé à nouveau")
        self.graph.invoke(Command(resume={"decision": "approve", "by": approver.model_dump(),
                                          "content_sha256": content_sha256}), self._cfg(thread_id))
        return self._result(thread_id)

    def reject(self, thread_id: str, approver: User, reason: str = "") -> AgentResult:
        self._pending(thread_id)
        if approver.role != "chef_atelier":
            raise ApprovalError(403, "seul un chef d'atelier peut refuser un ordre de réparation")
        self.graph.invoke(Command(resume={"decision": "reject", "by": approver.model_dump(), "reason": reason[:500]}),
                          self._cfg(thread_id))
        return self._result(thread_id)

    def cancel(self, thread_id: str, user: User) -> AgentResult:
        res = self._pending(thread_id)
        if user.user_id != res.state["user"]["user_id"] and user.role != "chef_atelier":
            raise ApprovalError(403, "seul le demandeur ou un chef d'atelier peut annuler")
        self.graph.invoke(Command(resume={"decision": "cancel", "by": user.model_dump()}), self._cfg(thread_id))
        return self._result(thread_id)

    def edit(self, thread_id: str, user: User, title: str, description: str) -> AgentResult:
        res = self._pending(thread_id)
        if user.user_id != res.state["user"]["user_id"] and user.role != "chef_atelier":
            raise ApprovalError(403, "seul le demandeur ou un chef d'atelier peut modifier le brouillon")
        if not (5 <= len(title.strip()) <= 120 and 10 <= len(description.strip()) <= 2000):
            raise ApprovalError(422, "titre (5-120) ou description (10-2000) invalide")
        self.graph.invoke(Command(resume={"decision": "edit", "by": user.model_dump(), "title": title,
                                          "description": description}), self._cfg(thread_id))
        return self._result(thread_id)

    def list_requests(self, user: User, status: str | None = None) -> list[dict]:
        q = "SELECT thread_id, requester, status, equipment_id, vehicle_group, title, created_at, updated_at FROM agent_requests"
        rows = self._con.execute(q + " ORDER BY updated_at DESC LIMIT 200").fetchall()
        out = []
        for r in rows:
            d = dict(zip(["thread_id", "requester", "status", "equipment_id", "vehicle_group", "title", "created_at",
                          "updated_at"], r))
            if status and d["status"] != status:
                continue
            visible = d["requester"] == user.user_id or (
                user.role == "chef_atelier" and (d["vehicle_group"] is None or d["vehicle_group"] in user.groups))
            if visible:
                out.append(d)
        return out


__all__ = ["AgentService", "AgentResult", "ApprovalError", "TERMINAL"]
