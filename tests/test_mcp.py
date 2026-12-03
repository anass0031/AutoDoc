"""MCP maintenance server + client over the real MCP protocol (in-memory transport)."""

import time

import pytest

from autodoc.maintenance.seed import seed
from autodoc.mcp_client import MaintenanceMCPClient, MCPBudget, MCPBudgetExceeded, MCPToolError
from autodoc.mcp_server.server import build_server
from autodoc.schemas import User
from autodoc.signed_tokens import approval_token, sign

SECRET = b"test-mcp-secret"
VP = User(user_id="meca_vp", display_name="vp", role="mecanicien", groups=["vp"])
VU = User(user_id="meca_vu", display_name="vu", role="mecanicien", groups=["vu"])
CHEF = User(user_id="chef", display_name="chef", role="chef_atelier", groups=["vp", "vu"])
TITLE = "Témoin de pression d'huile allumé"
DESC = "Contrôle du niveau et de la pression d'huile à réaliser."


@pytest.fixture
def mcp(tmp_path):
    url = f"sqlite:///{(tmp_path / 'm.sqlite3').as_posix()}"
    seed(url)
    return MaintenanceMCPClient(build_server(url, SECRET), SECRET, timeout_s=10)


def b():
    return MCPBudget(max_calls=10)


def test_tools_are_exposed(mcp):
    import anyio
    from mcp.client.client import Client

    async def names():
        async with Client(mcp.target) as c:
            return sorted(t.name for t in (await c.list_tools()).tools)

    assert anyio.run(names) == ["create_ticket", "get_equipment_history", "get_open_tickets"]


def test_history_and_tickets(mcp):
    h = mcp.get_equipment_history("AA-104-AD", VP, b())
    assert h["vehicle"]["model"] == "Duster 2" and len(h["interventions"]) == 3
    t = mcp.get_open_tickets("aa-104-ad", VP, b())   # plate normalised by the client
    assert [x["title"] for x in t["tickets"]] == ["Bruit au freinage à l'avant"]


def test_server_side_group_authorization(mcp):
    with pytest.raises(MCPToolError, match="introuvable ou non autorisé"):
        mcp.get_equipment_history("AA-104-AD", VU, b())      # vp vehicle, vu mechanic
    assert mcp.get_equipment_history("AA-105-AD", VU, b())["vehicle"]["model"] == "Dokker"
    with pytest.raises(MCPToolError, match="introuvable ou non autorisé"):
        mcp.get_equipment_history("ZZ-999-ZZ", CHEF, b())    # unknown: same message (no existence leak)


def test_input_validation(mcp):
    with pytest.raises(MCPToolError, match="immatriculation invalide"):
        mcp.get_open_tickets("DROP TABLE", VP, b())


def test_forged_or_expired_caller_token_is_refused(mcp):
    import anyio
    from mcp.client.client import Client

    async def call(token):
        async with Client(mcp.target) as c:
            r = await c.call_tool("get_open_tickets", {"equipment_id": "AA-104-AD", "caller_token": token})
            return r.is_error, "".join(x.text for x in r.content)

    forged = sign({"purpose": "mcp_caller", "sub": "x", "role": "chef_atelier", "groups": ["vp", "vu"]}, b"other", 60)
    assert anyio.run(call, forged) == (True, "Error executing tool get_open_tickets: accès refusé : jeton appelant invalide (invalid signature)")
    expired = sign({"purpose": "mcp_caller", "sub": "x", "role": "chef_atelier", "groups": ["vp"]}, SECRET, -1)
    assert "token expired" in anyio.run(call, expired)[1]


def test_create_ticket_requires_valid_approval(mcp):
    mech_approval = approval_token(VP, "AA-101-AD", TITLE, DESC, "k-mech", SECRET)
    with pytest.raises(MCPToolError, match="pas chef d'atelier"):
        mcp.create_ticket("AA-101-AD", TITLE, DESC, mech_approval, VP, b())
    ok = approval_token(CHEF, "AA-101-AD", TITLE, DESC, "k-1", SECRET)
    with pytest.raises(MCPToolError, match="modifié depuis l'approbation"):
        mcp.create_ticket("AA-101-AD", TITLE, DESC + " (ajout)", ok, VP, b())
    with pytest.raises(MCPToolError, match="modifié"):
        mcp.create_ticket("AA-102-AD", TITLE, DESC, ok, VP, b())  # other vehicle
    expired = approval_token(CHEF, "AA-101-AD", TITLE, DESC, "k-2", SECRET, ttl_s=-1)
    with pytest.raises(MCPToolError, match="expired"):
        mcp.create_ticket("AA-101-AD", TITLE, DESC, expired, VP, b())
    vu_chef = User(user_id="chef_vu", display_name="c", role="chef_atelier", groups=["vu"])
    wrong_group = approval_token(vu_chef, "AA-101-AD", TITLE, DESC, "k-3", SECRET)
    with pytest.raises(MCPToolError, match="n'a pas accès"):
        mcp.create_ticket("AA-101-AD", TITLE, DESC, wrong_group, VP, b())


def test_create_ticket_is_idempotent(mcp):
    tok = approval_token(CHEF, "AA-101-AD", TITLE, DESC, "same-key", SECRET)
    first = mcp.create_ticket("AA-101-AD", TITLE, DESC, tok, VP, b())
    second = mcp.create_ticket("AA-101-AD", TITLE, DESC, tok, VP, b())
    assert first["created"] is True and second["created"] is False and second["duplicate"] is True
    assert first["ticket"]["ticket_id"] == second["ticket"]["ticket_id"]
    titles = [t["title"] for t in mcp.get_open_tickets("AA-101-AD", VP, b())["tickets"]]
    assert titles.count(TITLE) == 1
    assert first["ticket"]["approved_by"] == "chef" and first["ticket"]["created_by"] == "meca_vp"


def test_budget_of_three_calls(mcp):
    budget = MCPBudget()   # default: 3
    for _ in range(3):
        mcp.get_open_tickets("AA-104-AD", VP, budget)
    with pytest.raises(MCPBudgetExceeded):
        mcp.get_open_tickets("AA-104-AD", VP, budget)


def test_unreachable_server_is_reported(tmp_path):
    client = MaintenanceMCPClient("http://127.0.0.1:9/mcp", SECRET, timeout_s=2)
    t0 = time.time()
    with pytest.raises(MCPToolError, match="indisponible|délai"):
        client.get_open_tickets("AA-104-AD", VP, b())
    assert time.time() - t0 < 15
