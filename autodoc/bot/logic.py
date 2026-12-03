"""Bot command logic, independent of Telegram (unit-testable).

The bot never decides anything itself: every command is an API call made on behalf of the
Telegram user, identified by the backend from its Telegram id (``X-Telegram-User-Id``) and the
bot's shared secret (``X-Bot-Secret``). Permissions and approvals are enforced by the backend
(and by the MCP server for tickets); an unlinked Telegram account gets nothing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import httpx

PLATE_RE = re.compile(r"\b([A-Z]{2}-\d{3}-[A-Z]{2})\b", re.IGNORECASE)
STATUS_FR = {
    "answered": "✅ Réponse sourcée", "needs_clarification": "❓ Précision nécessaire",
    "insufficient_evidence": "⚠️ Informations insuffisantes dans les notices", "no_source": "⚠️ Aucune source",
    "pending_approval": "⏳ Brouillon en attente d'approbation", "ticket_created": "🛠️ Ordre de réparation créé",
    "rejected": "⛔ Brouillon refusé", "cancelled": "🚫 Demande annulée", "expired": "⌛ Approbation expirée",
    "error": "❌ Erreur",
}
HELP = ("Commandes :\n"
        "/ask <question> — question documentaire\n"
        "/analyze — envoyez une photo avec la question en légende (ou /analyze en légende)\n"
        "/history <immatriculation> — historique du véhicule\n"
        "/tickets <immatriculation> — ordres de réparation ouverts\n"
        "/create_ticket <immatriculation> <constat> — préparer un ordre de réparation\n"
        "/approve <id> — relire et approuver un brouillon (chef d'atelier)\n"
        "/cancel <id> — annuler une demande en attente")


@dataclass
class Reply:
    text: str
    buttons: list[tuple[str, str]] = field(default_factory=list)   # (label, callback_data)


class BotLogic:
    def __init__(self, api_url: str, bot_secret: str, *, transport: httpx.BaseTransport | None = None,
                 timeout: float = 240.0):
        self.api_url = api_url.rstrip("/")
        self.bot_secret = bot_secret
        self.transport = transport
        self.timeout = timeout

    def _client(self, tg_user_id: int) -> httpx.Client:
        return httpx.Client(base_url=self.api_url, transport=self.transport, timeout=self.timeout,
                            headers={"X-Bot-Secret": self.bot_secret, "X-Telegram-User-Id": str(tg_user_id)})

    @staticmethod
    def _error(r: httpx.Response) -> Reply:
        if r.status_code == 401:
            return Reply("🔒 Compte Telegram non associé à un utilisateur AutoDoc. Communiquez votre identifiant "
                         "Telegram au chef d'atelier.")
        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text
        return Reply(f"❌ {detail}")

    # ------------------------------------------------------------------ formatting
    @staticmethod
    def format_agent(res: dict) -> Reply:
        st = res.get("status", "error")
        lines = [STATUS_FR.get(st, st)]
        ans = res.get("answer") or {}
        if ans.get("visual_observations"):
            lines.append("📷 Photo : " + " ; ".join(ans["visual_observations"][:3]))
        if ans.get("answer"):
            lines.append(ans["answer"])
        if ans.get("clarification_question"):
            lines.append(f"❓ {ans['clarification_question']}")
        for c in (ans.get("citations") or [])[:5]:
            printed = f" (p. imprimée {c['printed_page']})" if c.get("printed_page") else ""
            lines.append(f"[{c['ref']}] {c['document_name']} — page {c['page']}{printed}")
        if res.get("history"):
            last = (res["history"].get("interventions") or [])[:2]
            if last:
                lines.append("🔧 Dernières interventions : " + " ; ".join(f"{i['date']} {i['kind']}" for i in last))
        if res.get("open_tickets"):
            n = len(res["open_tickets"].get("tickets", []))
            lines.append(f"📋 Tickets ouverts : {n}")
        buttons = []
        if res.get("draft") and st == "pending_approval":
            d = res["draft"]
            lines += ["", f"📝 Brouillon ({d['equipment_id']}) — id {res['thread_id']}", f"Titre : {d['title']}",
                      d["description"], "Un chef d'atelier doit l'approuver : /approve " + res["thread_id"]]
        if res.get("ticket") and res["ticket"].get("ticket"):
            t = res["ticket"]["ticket"]
            lines.append(f"🛠️ Ticket n°{t['ticket_id']} — {t['title']} ({'créé' if res['ticket'].get('created') else 'déjà existant'})")
        for u in (ans.get("uncertainties") or [])[:2]:
            lines.append(f"⚠️ {u}")
        return Reply("\n".join(lines)[:4000], buttons)

    # ------------------------------------------------------------------ commands
    def start(self, tg: int) -> Reply:
        with self._client(tg) as c:
            r = c.get("/me")
        if r.status_code != 200:
            return self._error(r)
        me = r.json()
        return Reply(f"Bonjour {me['display_name']} ({me['role']}).\n\n{HELP}")

    def ask(self, tg: int, question: str, *, image: bytes | None = None, equipment_id: str | None = None,
            request_ticket: bool = False) -> Reply:
        if len(question.strip()) < 3:
            return Reply("Écrivez votre question après la commande, par exemple : /ask Que signifie le voyant d'huile ?")
        data = {"question": question.strip(), "request_ticket": str(request_ticket).lower()}
        if equipment_id:
            data["equipment_id"] = equipment_id
        files = {"image": ("photo.jpg", image, "image/jpeg")} if image else None
        with self._client(tg) as c:
            r = c.post("/agent/requests", data=data, files=files)
        return self.format_agent(r.json()) if r.status_code == 200 else self._error(r)

    def history(self, tg: int, args: str) -> Reply:
        m = PLATE_RE.search(args or "")
        if not m:
            return Reply("Usage : /history AA-123-AA")
        with self._client(tg) as c:
            r = c.get(f"/maintenance/{m.group(1).upper()}/history")
        if r.status_code != 200:
            return self._error(r)
        h = r.json()
        v = h["vehicle"]
        lines = [f"🚗 {v['equipment_id']} — {v['brand']} {v['model']} ({v['year']}, {v['mileage_km']} km)"]
        lines += [f"• {i['date']} — {i['kind']} ({i['mileage_km']} km) : {i['notes']}" for i in h["interventions"]]
        return Reply("\n".join(lines))

    def tickets(self, tg: int, args: str) -> Reply:
        m = PLATE_RE.search(args or "")
        if not m:
            return Reply("Usage : /tickets AA-123-AA")
        with self._client(tg) as c:
            r = c.get(f"/maintenance/{m.group(1).upper()}/tickets")
        if r.status_code != 200:
            return self._error(r)
        ts = r.json()["tickets"]
        if not ts:
            return Reply("Aucun ordre de réparation ouvert.")
        return Reply("\n".join(f"• n°{t['ticket_id']} [{t['status']}] {t['title']}" for t in ts))

    def create_ticket(self, tg: int, args: str, image: bytes | None = None) -> Reply:
        m = PLATE_RE.search(args or "")
        if not m:
            return Reply("Usage : /create_ticket AA-123-AA <constat ou question>")
        question = (args[:m.start()] + args[m.end():]).strip() or "Préparer un ordre de réparation"
        return self.ask(tg, question, image=image, equipment_id=m.group(1).upper(), request_ticket=True)

    def show_for_approval(self, tg: int, thread_id: str) -> Reply:
        thread_id = thread_id.strip()
        if not thread_id:
            return Reply("Usage : /approve <id> (l'id est donné avec le brouillon)")
        with self._client(tg) as c:
            r = c.get(f"/agent/requests/{thread_id}")
        if r.status_code != 200:
            return self._error(r)
        res = r.json()
        if res.get("status") != "pending_approval":
            return Reply(f"Rien à approuver (statut : {STATUS_FR.get(res.get('status'), res.get('status'))}).")
        d = res["draft"]
        text = (f"📝 Brouillon à approuver — {d['equipment_id']}\nTitre : {d['title']}\n{d['description']}\n\n"
                f"Empreinte du contenu : {d['content_sha256'][:12]}")
        # the callback carries the content fingerprint: what is approved is exactly what was shown
        return Reply(text, [("✅ Approuver ce contenu", f"ap:{thread_id}:{d['content_sha256'][:16]}"),
                            ("⛔ Refuser", f"rj:{thread_id}")])

    def on_button(self, tg: int, data: str) -> Reply:
        parts = data.split(":")
        if parts[0] == "ap" and len(parts) == 3:
            thread_id, prefix = parts[1], parts[2]
            with self._client(tg) as c:
                r = c.get(f"/agent/requests/{thread_id}")
                if r.status_code != 200:
                    return self._error(r)
                draft = r.json().get("draft") or {}
                if not draft.get("content_sha256", "").startswith(prefix):
                    return Reply("⚠️ Le brouillon a changé depuis son affichage : relancez /approve pour le relire.")
                r = c.post(f"/agent/approvals/{thread_id}/approve", json={"content_sha256": draft["content_sha256"]})
            return self.format_agent(r.json()) if r.status_code == 200 else self._error(r)
        if parts[0] == "rj" and len(parts) == 2:
            with self._client(tg) as c:
                r = c.post(f"/agent/approvals/{parts[1]}/reject", json={"reason": "refusé depuis Telegram"})
            return self.format_agent(r.json()) if r.status_code == 200 else self._error(r)
        return Reply("Action inconnue.")

    def cancel(self, tg: int, thread_id: str) -> Reply:
        if not thread_id.strip():
            return Reply("Usage : /cancel <id>")
        with self._client(tg) as c:
            r = c.post(f"/agent/requests/{thread_id.strip()}/cancel")
        return self.format_agent(r.json()) if r.status_code == 200 else self._error(r)
