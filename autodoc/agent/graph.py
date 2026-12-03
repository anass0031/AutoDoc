"""AutoDoc agent — LangGraph state machine (promptV4 §1).

    receive ─► authorize ─► analyze ─┬─► (photo unusable) ───────────────────────────► finalize
                                     ├─► history ─► open_tickets ─┐   (registration given: the
                                     │                            ▼    vehicle restricts the search)
                                     └────────────────────► retrieve (+ rerank) ─┬─► (no evidence) ─► finalize
                                                                                 └─► generate
    generate ─► verify_evidence ─┬─► (ticket not requested / no answer) ─────────────► finalize
                                 └─► draft_ticket ─► human_approval ⟲ (edit = new approval)
    human_approval ─┬─► approve ─► create_ticket (MCP) ─► finalize
                    └─► reject / cancel / expired ──────────────────────────────────► finalize

* typed state (``AgentState``), explicit nodes and conditional edges;
* human-in-the-loop: ``interrupt()`` in ``human_approval``; the run is checkpointed (SQLite) and
  resumed by the approval API with ``Command(resume=...)``;
* limits: ≤ 6 model calls, ≤ 3 MCP calls, automatic-processing time budget (optional evidence
  check skipped and reported when exceeded), LangGraph recursion limit;
* errors are caught per node and end the run with status ``error`` (never a silent ticket).

Heavy objects of the automatic phase (photo, retrieved passages) stay in an in-process work area
keyed by thread id; the checkpointed state only holds serialisable data.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field

from autodoc.mcp_client import MCPBudget, MCPBudgetExceeded, MCPToolError
from autodoc.rag.prompts import format_sources, sanitize_untrusted
from autodoc.schemas import AskRequest, User
from autodoc.signed_tokens import approval_token, content_hash

log = logging.getLogger("autodoc.agent")

TERMINAL = {"answered", "needs_clarification", "insufficient_evidence", "ticket_created", "rejected",
            "cancelled", "expired", "error"}


class AgentState(TypedDict, total=False):
    thread_id: str
    user: dict
    question: str
    vehicle_model: str | None
    equipment_id: str | None
    request_ticket: bool
    has_image: bool
    status: str
    answer: dict | None
    history: dict | None
    open_tickets: dict | None
    draft: dict | None
    approval: dict | None
    ticket: dict | None
    errors: list[str]
    trace: list[str]
    model_calls: int
    mcp_calls: list[str]
    auto_seconds: float


def _all_required(schema: dict) -> None:
    schema["required"] = list(schema.get("properties", {}))


class EvidenceCheck(BaseModel):
    model_config = ConfigDict(json_schema_extra=_all_required)
    ref: int
    supported: bool


class EvidenceReport(BaseModel):
    model_config = ConfigDict(json_schema_extra=_all_required)
    checks: list[EvidenceCheck] = Field(default_factory=list)


class TicketDraft(BaseModel):
    model_config = ConfigDict(json_schema_extra=_all_required)
    title: str
    description: str


@dataclass
class AgentDeps:
    multimodal: Any                 # MultimodalRAGPipeline
    mcp: Any                        # MaintenanceMCPClient
    secret: bytes
    settings: Any
    llm_factory: Any                # callable(schema, prompt_name) -> runnable (structured)
    work: dict = field(default_factory=dict)    # thread_id -> transient objects
    images: dict = field(default_factory=dict)  # thread_id -> photo bytes (automatic phase only)


def _user(state: AgentState) -> User:
    return User(**state["user"])


def _timed(name: str):
    def deco(fn):
        def wrapper(state: AgentState):
            t0 = time.perf_counter()
            try:
                out = fn(state) or {}
            except (MCPBudgetExceeded, MCPToolError) as exc:
                out = {"errors": state.get("errors", []) + [f"{name}: {exc}"]}
            except Exception as exc:  # any failure ends the run cleanly, never creates a ticket
                log.exception("agent node %s failed", name)
                out = {"status": "error", "errors": state.get("errors", []) + [f"{name}: {type(exc).__name__}: {exc}"]}
            out["trace"] = state.get("trace", []) + [name]
            out["auto_seconds"] = round(state.get("auto_seconds", 0.0) + (time.perf_counter() - t0), 2)
            return out
        return wrapper
    return deco


def build_graph(deps: AgentDeps, checkpointer):
    s = deps.settings
    max_calls = s.max_model_calls

    def spend_model(state: AgentState, n: int = 1) -> int:
        calls = state.get("model_calls", 0) + n
        if calls > max_calls:
            raise RuntimeError(f"budget d'appels au modèle dépassé ({max_calls})")
        return calls

    def budget(state: AgentState) -> MCPBudget:
        return MCPBudget(max_calls=s.max_mcp_calls, calls=list(state.get("mcp_calls", [])))

    # ------------------------------------------------------------------ nodes
    @_timed("receive")
    def receive(state: AgentState):
        q = (state.get("question") or "").strip()
        if not 3 <= len(q) <= s.max_question_chars:
            return {"status": "error", "errors": ["question invalide"]}
        eq = (state.get("equipment_id") or "").strip().upper() or None
        return {"question": q, "equipment_id": eq, "status": "running", "errors": [], "model_calls": 0,
                "mcp_calls": [], "history": None, "open_tickets": None, "draft": None, "approval": None,
                "ticket": None}

    @_timed("authorize")
    def authorize(state: AgentState):
        u = _user(state)
        if u.role not in ("mecanicien", "chef_atelier") or not u.groups:
            return {"status": "error", "errors": ["utilisateur non autorisé"]}
        if state.get("request_ticket") and not state.get("equipment_id"):
            return {"status": "needs_clarification",
                    "answer": {"status": "needs_clarification",
                               "answer": "Pour préparer un ordre de réparation, indiquez l'immatriculation du véhicule.",
                               "clarification_question": "Quelle est l'immatriculation du véhicule ?",
                               "citations": [], "uncertainties": []}}
        return {}

    @_timed("analyze")
    def analyze(state: AgentState):
        req = AskRequest(question=state["question"], vehicle_model=state.get("vehicle_model"))
        image = deps.images.pop(state["thread_id"], None)
        a = deps.multimodal.step_analyze(req, _user(state), image)
        deps.work[state["thread_id"]] = {"analysis_step": a, "req": req}
        out = {"model_calls": spend_model(state, a.calls)}
        if a.early is not None:
            out.update(status=a.early.status, answer=a.early.model_dump(mode="json"))
        return out

    @_timed("retrieve")
    def retrieve(state: AgentState):
        w = deps.work[state["thread_id"]]
        hist = state.get("history") or {}
        model = (hist.get("vehicle") or {}).get("model")
        if model and not w["req"].vehicle_model:
            # the registration identifies the vehicle: search only its manual(s)
            w["req"] = w["req"].model_copy(update={"vehicle_model": model})
        r = deps.multimodal.step_retrieve(w["req"], _user(state), w["analysis_step"])
        w["retrieval_step"] = r
        if r.early is not None:
            return {"status": r.early.status, "answer": r.early.model_dump(mode="json")}
        return {}

    @_timed("history")
    def history(state: AgentState):
        b = budget(state)
        h = deps.mcp.get_equipment_history(state["equipment_id"], _user(state), b)
        return {"history": h, "mcp_calls": b.calls}

    @_timed("open_tickets")
    def open_tickets(state: AgentState):
        b = budget(state)
        t = deps.mcp.get_open_tickets(state["equipment_id"], _user(state), b)
        return {"open_tickets": t, "mcp_calls": b.calls}

    @_timed("generate")
    def generate(state: AgentState):
        w = deps.work[state["thread_id"]]
        calls = spend_model(state)
        resp = deps.multimodal.step_generate(w["req"], _user(state), w["analysis_step"], w["retrieval_step"])
        return {"status": resp.status, "answer": resp.model_dump(mode="json"), "model_calls": calls}

    @_timed("verify_evidence")
    def verify_evidence(state: AgentState):
        ans = state["answer"]
        cites = ans.get("citations") or []
        if not s.evidence_check or not cites:
            return {}
        if state.get("auto_seconds", 0) > s.max_processing_s:
            ans["uncertainties"] = ans.get("uncertainties", []) + [
                "Vérification des citations par le modèle non effectuée : budget de temps dépassé."]
            return {"answer": ans}
        w = deps.work[state["thread_id"]]
        context = w["retrieval_step"].context
        calls = spend_model(state)
        refs = sorted({c["ref"] for c in cites})
        report: EvidenceReport = deps.llm_factory(EvidenceReport, "evidence_check_v1").invoke(
            {"sources": format_sources(context), "answer": sanitize_untrusted(ans["answer"]), "refs": refs})
        unsupported = {c.ref for c in report.checks if not c.supported and c.ref in refs}
        if unsupported:
            kept = [c for c in cites if c["ref"] not in unsupported]
            text = ans["answer"]
            for n in unsupported:
                text = text.replace(f"[{n}]", "")
            ans.update(citations=kept, answer=text.strip())
            ans["uncertainties"] = ans.get("uncertainties", []) + [
                f"Citation(s) {sorted(unsupported)} retirée(s) : non soutenue(s) selon la vérification."]
            if not kept:
                ans.update(status="insufficient_evidence")
                return {"answer": ans, "status": "insufficient_evidence", "model_calls": calls}
        ans["evidence_checked"] = True
        return {"answer": ans, "model_calls": calls}

    @_timed("draft_ticket")
    def draft_ticket(state: AgentState):
        ans = state["answer"] or {}
        calls = spend_model(state)
        hist = state.get("history") or {}
        vehicle = hist.get("vehicle", {})
        cites = "; ".join(f"[{c['ref']}] {c['document_name']} p.{c['page']}" for c in ans.get("citations", []))
        d: TicketDraft = deps.llm_factory(TicketDraft, "ticket_draft_v1").invoke({
            "vehicle": f"{state['equipment_id']} — {vehicle.get('brand', '')} {vehicle.get('model', '')}",
            "question": sanitize_untrusted(state["question"]),
            "observations": sanitize_untrusted("; ".join(ans.get("visual_observations", [])) or "aucune photo"),
            "answer": sanitize_untrusted(ans.get("answer", "")), "citations": cites or "aucune",
            "history": sanitize_untrusted(json.dumps(hist.get("interventions", [])[:3], ensure_ascii=False)),
            "tickets": sanitize_untrusted(json.dumps([t["title"] for t in (state.get("open_tickets") or {}).get("tickets", [])],
                                                     ensure_ascii=False)),
        })
        title = d.title.strip()[:120]
        if len(title) < 5:
            title = f"Contrôle demandé — {state['question'][:80]}"
        # The description is assembled from validated material only: the model's free text added
        # statements absent from the manuals during the V4 acceptance test.
        obs = "; ".join(ans.get("visual_observations", [])[:2])
        parts = [f"Demande du mécanicien : {state['question']}"]
        if obs:
            parts.append(f"Constat sur la photo : {obs}")
        parts.append(f"Ce que dit la notice : {ans.get('answer', '').strip()}")
        if cites:
            parts.append(f"Références : {cites}")
        parts.append("Contrôle à réaliser par un technicien habilité (aucun diagnostic garanti).")
        desc = "\n".join(parts)[:2000]
        return {"draft": _new_draft(state, title, desc, window_s=s.approval_window_s), "status": "pending_approval",
                "model_calls": calls}

    def human_approval(state: AgentState):
        decision = interrupt({"draft": state["draft"]})
        trace = state.get("trace", []) + ["human_approval"]
        kind = decision.get("decision")
        draft = state["draft"]
        if kind == "edit":
            new = _new_draft(state, decision["title"], decision["description"], window_s=s.approval_window_s,
                             revision=draft["revision"] + 1)
            return {"draft": new, "status": "pending_approval", "trace": trace}
        if kind == "approve":
            by = decision["by"]
            if datetime.fromisoformat(draft["expires_at"]) < datetime.now(timezone.utc):
                return {"status": "expired", "trace": trace, "errors": state.get("errors", []) + ["approbation expirée"]}
            if by.get("role") != "chef_atelier" or decision.get("content_sha256") != draft["content_sha256"]:
                return {"status": "pending_approval", "trace": trace,
                        "errors": state.get("errors", []) + ["approbation invalide ignorée"]}
            return {"approval": {"by": by, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                 "content_sha256": draft["content_sha256"]}, "status": "approved", "trace": trace}
        if kind == "reject":
            return {"status": "rejected", "approval": {"by": decision.get("by"), "reason": decision.get("reason")},
                    "trace": trace}
        return {"status": "cancelled", "trace": trace}

    @_timed("create_ticket")
    def create_ticket(state: AgentState):
        d, appr = state["draft"], state["approval"]
        approver = User(**appr["by"])
        token = approval_token(approver, d["equipment_id"], d["title"], d["description"], d["idempotency_key"],
                               deps.secret, ttl_s=s.approval_ttl_s)
        b = budget(state)
        res = deps.mcp.create_ticket(d["equipment_id"], d["title"], d["description"], token, _user(state), b)
        return {"ticket": res, "status": "ticket_created", "mcp_calls": b.calls}

    @_timed("finalize")
    def finalize(state: AgentState):
        deps.work.pop(state.get("thread_id"), None)
        deps.images.pop(state.get("thread_id"), None)
        status = state.get("status") or "error"
        if status in ("running", "approved"):
            status = "error"
        return {"status": status}

    # ------------------------------------------------------------------ routing
    def after_authorize(state):
        return "finalize" if state.get("status") in TERMINAL else "analyze"

    def after_analyze(state):
        if state.get("status") in TERMINAL:
            return "finalize"
        # with a registration, the vehicle (history) is looked up first: it restricts the manual search
        return "history" if state.get("equipment_id") else "retrieve"

    def after_retrieve(state):
        return "finalize" if state.get("status") in TERMINAL else "generate"

    def after_tickets(state):
        return "retrieve"

    def after_verify(state):
        if state.get("status") == "error":
            return "finalize"
        if state.get("request_ticket") and state.get("equipment_id") and state.get("status") == "answered":
            return "draft_ticket"
        return "finalize"

    def after_approval(state):
        st = state.get("status")
        if st == "approved":
            return "create_ticket"
        if st == "pending_approval":
            return "human_approval"
        return "finalize"

    g = StateGraph(AgentState)
    for name, fn in [("receive", receive), ("authorize", authorize), ("analyze", analyze), ("retrieve", retrieve),
                     ("history", history), ("open_tickets", open_tickets), ("generate", generate),
                     ("verify_evidence", verify_evidence), ("draft_ticket", draft_ticket),
                     ("human_approval", human_approval), ("create_ticket", create_ticket), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "receive")
    g.add_conditional_edges("receive", lambda st: "finalize" if st.get("status") == "error" else "authorize")
    g.add_conditional_edges("authorize", after_authorize)
    g.add_conditional_edges("analyze", after_analyze)
    g.add_conditional_edges("retrieve", after_retrieve)
    g.add_edge("history", "open_tickets")
    g.add_conditional_edges("open_tickets", after_tickets)
    g.add_edge("generate", "verify_evidence")
    g.add_conditional_edges("verify_evidence", after_verify)
    g.add_conditional_edges("draft_ticket", lambda st: "human_approval" if st.get("status") == "pending_approval" else "finalize")
    g.add_conditional_edges("human_approval", after_approval)
    g.add_edge("create_ticket", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)


def _new_draft(state: AgentState, title: str, description: str, *, window_s: int, revision: int = 1) -> dict:
    eq = state["equipment_id"]
    sha = content_hash(eq, title.strip(), description.strip())
    now = datetime.now(timezone.utc)
    return {
        "equipment_id": eq, "title": title.strip(), "description": description.strip(), "content_sha256": sha,
        # same thread + same content => same key (replays cannot create a second ticket)
        "idempotency_key": hashlib.sha256(f"{state['thread_id']}|{sha}".encode()).hexdigest()[:40],
        "requested_by": state["user"]["user_id"], "revision": revision,
        "created_at": now.isoformat(timespec="seconds"),
        "expires_at": (now + timedelta(seconds=window_s)).isoformat(timespec="seconds"),
        "requires_approval_from": "chef_atelier",
    }


def make_llm_factory(settings):
    """Structured-output runnables for the agent prompts (Ollama, same model as V2 answers)."""
    import yaml
    from langchain_ollama import ChatOllama

    cache: dict = {}

    def factory(schema, prompt_name: str):
        key = (schema.__name__, prompt_name)
        if key not in cache:
            spec = yaml.safe_load((settings.prompts_dir / f"{prompt_name}.yaml").read_text(encoding="utf-8"))
            llm = ChatOllama(model=settings.answer_model_text or settings.answer_model_v2 or settings.vlm_model,
                             base_url=settings.ollama_base_url,
                             temperature=0, num_ctx=settings.answer_num_ctx_v2, keep_alive=settings.vlm_keep_alive,
                             client_kwargs={"timeout": settings.vlm_timeout_s})
            cache[key] = ChatPromptTemplate.from_messages([("system", spec["system"]), ("human", spec["human"])]) \
                | llm.with_structured_output(schema, method="json_schema")
        return cache[key]

    return factory
