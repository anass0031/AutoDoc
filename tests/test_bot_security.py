"""Telegram bot logic against the REAL API (ASGI transport) + security controls."""

import logging

import pytest
from fastapi.testclient import TestClient

from autodoc.api.main import create_app
from autodoc.bot.logic import BotLogic
from autodoc.ratelimit import RateLimited, RateLimiter
from tests.conftest import TOKENS

TG_VP, TG_CHEF, TG_UNKNOWN = 1001, 3003, 9999


@pytest.fixture
def app_client(indexed):
    return TestClient(create_app(indexed))


class _ApiAsBot:
    """Routes the bot's HTTP calls to the in-process API (TestClient), with the bot's headers."""

    def __init__(self, client, headers):
        self.client, self.headers = client, headers

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, url, **kw):
        return self.client.get(url, headers=self.headers, **kw)

    def post(self, url, **kw):
        return self.client.post(url, headers=self.headers, **kw)


class InProcessBot(BotLogic):
    def __init__(self, client, secret):
        super().__init__("http://testserver", secret)
        self.client = client

    def _client(self, tg_user_id):
        return _ApiAsBot(self.client, {"X-Bot-Secret": self.bot_secret, "X-Telegram-User-Id": str(tg_user_id)})


@pytest.fixture
def bot(app_client):
    return InProcessBot(app_client, "test-bot-secret")


def test_unlinked_telegram_account_gets_nothing(bot):
    assert "non associé" in bot.start(TG_UNKNOWN).text
    assert "non associé" in bot.ask(TG_UNKNOWN, "Que signifie le témoin de pression d'huile ?").text


def test_wrong_bot_secret_is_rejected(app_client):
    evil = InProcessBot(app_client, "guessed-secret")
    assert "non associé" in evil.start(TG_CHEF).text
    r = app_client.get("/me", headers={"X-Telegram-User-Id": str(TG_CHEF)})   # no secret at all
    assert r.status_code == 401


def test_commands(bot):
    assert "Mécanicien" in bot.start(TG_VP).text or "Méca" in bot.start(TG_VP).text
    ans = bot.ask(TG_VP, "Que signifie le témoin de pression d'huile ?").text
    assert "Réponse sourcée" in ans and "page" in ans
    assert "Sandero 3" in bot.history(TG_VP, "AA-101-AD").text
    assert "Usage" in bot.history(TG_VP, "pas une plaque").text
    assert "Bruit au freinage" in bot.tickets(TG_VP, "AA-104-AD").text


def test_ticket_flow_through_telegram(bot, indexed):
    r = bot.create_ticket(TG_VP, "AA-101-AD Le témoin de pression d'huile s'allume, que faire ?")
    assert "en attente d'approbation" in r.text
    thread = r.text.split("/approve ")[-1].strip()
    # the mechanic cannot approve, even through the bot
    shown = bot.show_for_approval(TG_VP, thread)
    data = shown.buttons[0][1]
    assert "seul un chef" in bot.on_button(TG_VP, data).text
    # the workshop manager approves the exact content shown
    shown = bot.show_for_approval(TG_CHEF, thread)
    assert shown.buttons and shown.buttons[0][1].startswith("ap:")
    done = bot.on_button(TG_CHEF, shown.buttons[0][1])
    assert "Ordre de réparation créé" in done.text and "créé" in done.text
    # replaying the button does not duplicate
    assert "Rien à approuver" in bot.show_for_approval(TG_CHEF, thread).text


def test_rate_limiter():
    rl = RateLimiter({"ask": 2})
    rl.check("u", "ask")
    rl.check("u", "ask")
    with pytest.raises(RateLimited):
        rl.check("u", "ask")
    rl.check("other", "ask")      # per user


def test_rate_limit_returns_429(app_client, indexed):
    indexed.rate_limiter.limits["ask"] = 1
    h = {"Authorization": f"Bearer {TOKENS['meca_vp']}"}
    assert app_client.post("/ask", headers=h, json={"question": "témoin pression d'huile ?"}).status_code == 200
    assert app_client.post("/ask", headers=h, json={"question": "témoin pression d'huile ?"}).status_code == 429


def test_logs_contain_no_question_text(app_client, caplog):
    h = {"Authorization": f"Bearer {TOKENS['meca_vp']}"}
    secret_q = "Question-confidentielle-XYZ témoin pression d'huile ?"
    with caplog.at_level(logging.INFO):
        app_client.post("/ask", headers=h, json={"question": secret_q})
        app_client.post("/agent/requests", headers=h, data={"question": secret_q})
    assert "Question-confidentielle-XYZ" not in caplog.text
