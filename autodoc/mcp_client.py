"""MCP client used by the agent (promptV4 §3).

* tool selection is explicit (one method per tool), inputs validated BEFORE any call;
* every call carries a caller token signed for the current user (server re-checks it);
* per-request budget: at most ``max_calls`` (3) MCP calls — a 4th raises ``MCPBudgetExceeded``;
* timeouts on every call; server errors are surfaced as ``MCPToolError`` (message only);
* tool results are DATA: returned as parsed JSON, never interpreted as instructions.

Target: an in-process ``MCPServer`` (tests, single-process demo) or the URL of the MCP service
(``http://mcp:8765/mcp`` in Docker Compose).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

import anyio
from mcp.client.client import Client

from autodoc.maintenance.db import PLATE_RE
from autodoc.signed_tokens import caller_token

log = logging.getLogger("autodoc.mcp_client")


class MCPToolError(RuntimeError):
    pass


class MCPBudgetExceeded(RuntimeError):
    pass


@dataclass
class MCPBudget:
    max_calls: int = 3
    calls: list[str] = field(default_factory=list)

    def spend(self, tool: str) -> None:
        if len(self.calls) >= self.max_calls:
            raise MCPBudgetExceeded(f"budget MCP atteint ({self.max_calls} appels par demande)")
        self.calls.append(tool)


def _check_plate(equipment_id: str) -> str:
    plate = (equipment_id or "").strip().upper()
    if not PLATE_RE.match(plate):
        raise MCPToolError("immatriculation invalide (format attendu : AA-123-AA)")
    return plate


class MaintenanceMCPClient:
    def __init__(self, target, secret: bytes, *, timeout_s: float = 15.0):
        self.target = target          # MCPServer instance or URL
        self.secret = secret
        self.timeout_s = timeout_s

    async def _acall(self, tool: str, args: dict) -> dict:
        with anyio.fail_after(self.timeout_s + 5):
            async with Client(self.target, read_timeout_seconds=self.timeout_s) as c:
                r = await c.call_tool(tool, args, read_timeout_seconds=self.timeout_s)
        text = "".join(getattr(x, "text", "") for x in r.content)
        if r.is_error:
            raise MCPToolError(text.split(": ", 1)[-1] if text.startswith("Error executing tool") else text)
        return r.structured_content if isinstance(r.structured_content, dict) and r.structured_content else json.loads(text)

    def _call(self, tool: str, args: dict, user, budget: MCPBudget) -> dict:
        budget.spend(tool)
        args = {**args, "caller_token": caller_token(user, self.secret)}
        try:
            return anyio.run(self._acall, tool, args)
        except MCPToolError:
            raise
        except TimeoutError as exc:
            raise MCPToolError(f"délai dépassé pour {tool}") from exc
        except Exception as exc:  # transport errors
            log.warning("mcp transport error on %s: %s", tool, type(exc).__name__)
            raise MCPToolError(f"service de maintenance indisponible ({type(exc).__name__})") from exc

    # ------------------------------------------------------------------ tools
    def get_equipment_history(self, equipment_id: str, user, budget: MCPBudget) -> dict:
        return self._call("get_equipment_history", {"equipment_id": _check_plate(equipment_id)}, user, budget)

    def get_open_tickets(self, equipment_id: str, user, budget: MCPBudget) -> dict:
        return self._call("get_open_tickets", {"equipment_id": _check_plate(equipment_id)}, user, budget)

    def create_ticket(self, equipment_id: str, title: str, description: str, approval_token: str, user,
                      budget: MCPBudget) -> dict:
        if not (5 <= len(title.strip()) <= 120 and 10 <= len(description.strip()) <= 2000):
            raise MCPToolError("titre (5-120) ou description (10-2000) invalide")
        return self._call("create_ticket", {"equipment_id": _check_plate(equipment_id), "title": title.strip(),
                                            "description": description.strip(), "approval_token": approval_token},
                          user, budget)
