"""AutoDoc — web client (Streamlit): dashboard, multimodal chat, vehicle history, tickets, approvals.

    streamlit run frontend/streamlit_app.py

The UI only calls the FastAPI backend; every permission and approval rule is enforced there
(and by the MCP server for tickets).
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.environ.get("AUTODOC_API_URL", "http://localhost:8000")
TIMEOUT = httpx.Timeout(300.0, connect=5.0)

STATUS_LABELS = {
    "answered": ("Réponse sourcée", "success"),
    "no_source": ("Aucune source disponible", "warning"),
    "insufficient_evidence": ("Informations insuffisantes dans les notices", "warning"),
    "needs_clarification": ("Précision nécessaire", "info"),
    "pending_approval": ("Brouillon d'ordre de réparation en attente d'approbation", "info"),
    "ticket_created": ("Ordre de réparation créé", "success"),
    "rejected": ("Brouillon refusé", "warning"),
    "cancelled": ("Demande annulée", "warning"),
    "expired": ("Approbation expirée", "warning"),
    "error": ("Erreur", "error"),
}
ELEMENT_LABELS = {"picto": "pictogramme", "figure": "figure", "text": "passage"}

st.set_page_config(page_title="AutoDoc", page_icon="🔧", layout="wide")


# --------------------------------------------------------------------- helpers
def api(method: str, path: str, **kw) -> httpx.Response:
    headers = kw.pop("headers", {})
    if st.session_state.get("token"):
        headers["Authorization"] = f"Bearer {st.session_state.token}"
    return httpx.request(method, f"{API_URL}{path}", headers=headers, timeout=TIMEOUT, **kw)


def error_text(r: httpx.Response) -> str:
    try:
        return str(r.json().get("detail", r.text))
    except Exception:
        return r.text


@st.cache_data(ttl=600, show_spinner=False)
def page_image(token: str, document_id: str, page: int, element_id: str | None) -> bytes | None:
    params = {"element_id": element_id} if element_id else {}
    r = httpx.get(f"{API_URL}/documents/{document_id}/pages/{page}/image", params=params,
                  headers={"Authorization": f"Bearer {token}"}, timeout=TIMEOUT)
    return r.content if r.status_code == 200 else None


@st.cache_data(ttl=600, show_spinner=False)
def figure_image(token: str, element_id: str) -> bytes | None:
    r = httpx.get(f"{API_URL}/figures/{element_id}/image", headers={"Authorization": f"Bearer {token}"}, timeout=TIMEOUT)
    return r.content if r.status_code == 200 else None


def render_answer(resp: dict, key: str) -> None:
    label, kind = STATUS_LABELS.get(resp["status"], (resp["status"], "info"))
    getattr(st, kind)(label)
    if resp.get("visual_observations"):
        with st.container(border=True):
            st.markdown("**Ce que montre la photo** *(observations, pas une information de la notice)*")
            for o in resp["visual_observations"]:
                st.markdown(f"- {o}")
    st.markdown(resp.get("answer", ""))
    if resp.get("proposed_action"):
        st.markdown(f"🛠️ **Action recommandée par la notice :** {resp['proposed_action']['description']}")
    if resp.get("clarification_question"):
        st.info(f"❓ {resp['clarification_question']}")
    if resp.get("uncertainties"):
        st.markdown("**Ce qui reste incertain**")
        for u in resp["uncertainties"]:
            st.caption(f"⚠️ {u}")
    figs = resp.get("retrieved_figures") or []
    if figs:
        st.markdown("**Figures et pictogrammes des notices retrouvés**")
        cols = st.columns(min(4, len(figs)))
        for col, f in zip(cols, figs):
            img = figure_image(st.session_state.token, f["element_id"])
            with col:
                if img:
                    st.image(img, width=110)
                st.caption(f"{ELEMENT_LABELS.get(f['element_type'], f['element_type'])} · {f['document_id']} "
                           f"p.{f['page']} — {(f['excerpt'] or '')[:80]}")
    for c in resp.get("citations") or []:
        printed = f" (p. imprimée {c['printed_page']})" if c.get("printed_page") else ""
        with st.expander(f"[{c['ref']}] {c['document_name']} — page {c['page']}{printed}"):
            if c.get("section"):
                st.caption(c["section"])
            st.write(c["excerpt"])
            if st.checkbox("Afficher la page avec le passage encadré", key=f"{key}-{c['ref']}"):
                img = page_image(st.session_state.token, c["document_id"], c["page"], c["element_id"])
                st.image(img) if img else st.error("Page inaccessible.")
    v = resp.get("versions") or {}
    st.caption(f"modèle {v.get('model')} · prompt {v.get('prompt')} · reranker {v.get('reranker') or 'aucun'} · "
               f"index {v.get('index')} · {resp.get('latency_ms')} ms")


def render_agent(res: dict, key: str) -> None:
    if res.get("answer"):
        render_answer({**res["answer"], "status": res["answer"].get("status", res["status"])}, key)
    if res["status"] not in ("answered", "needs_clarification", "insufficient_evidence") or res.get("draft"):
        label, kind = STATUS_LABELS.get(res["status"], (res["status"], "info"))
        getattr(st, kind)(label)
    if res.get("history"):
        with st.expander(f"🔧 Historique du véhicule {res.get('equipment_id')} (via MCP)"):
            render_history(res["history"])
    if res.get("open_tickets"):
        with st.expander(f"📋 Ordres de réparation ouverts ({len(res['open_tickets'].get('tickets', []))})"):
            render_tickets(res["open_tickets"])
    if res.get("draft"):
        d = res["draft"]
        with st.container(border=True):
            st.markdown(f"**📝 Brouillon d'ordre de réparation — {d['equipment_id']}** (révision {d['revision']})")
            st.markdown(f"**{d['title']}**")
            st.write(d["description"])
            st.caption(f"Empreinte du contenu : {d['content_sha256'][:16]} · expire le {d['expires_at']} · "
                       f"à approuver par un chef d'atelier · demande {res['thread_id']}")
    if res.get("ticket") and res["ticket"].get("ticket"):
        t = res["ticket"]["ticket"]
        st.success(f"Ticket n°{t['ticket_id']} — {t['title']} "
                   f"({'créé' if res['ticket'].get('created') else 'déjà existant : aucun doublon créé'})")
    for e in res.get("errors") or []:
        st.caption(f"⚠️ {e}")
    st.caption(f"étapes : {' → '.join(res.get('trace', []))} · appels modèle {res.get('model_calls')} · "
               f"appels MCP {len(res.get('mcp_calls', []))} · traitement automatique {res.get('auto_seconds')} s")


def render_history(h: dict) -> None:
    v = h["vehicle"]
    st.markdown(f"**{v['equipment_id']}** — {v['brand']} {v['model']} ({v['year']}, {v['mileage_km']} km)")
    st.dataframe([{"date": i["date"], "km": i["mileage_km"], "intervention": i["kind"], "notes": i["notes"]}
                  for i in h["interventions"]], hide_index=True, width="stretch")


def render_tickets(t: dict) -> None:
    if not t.get("tickets"):
        st.caption("Aucun ordre de réparation ouvert.")
        return
    st.dataframe([{"n°": x["ticket_id"], "statut": x["status"], "titre": x["title"], "créé par": x["created_by"],
                   "approuvé par": x["approved_by"], "date": x["created_at"]} for x in t["tickets"]],
                 hide_index=True, width="stretch")


# ---------------------------------------------------------------------- login
with st.sidebar:
    st.title("🔧 AutoDoc")
    st.caption("Assistant documentaire et agentique — Dacia / Renault")
    if "user" not in st.session_state:
        token = st.text_input("Jeton d'accès", type="password", help="Fourni par scripts/create_users.py")
        if st.button("Se connecter", width="stretch") and token:
            st.session_state.token = token.strip()
            try:
                r = api("GET", "/me")
            except httpx.HTTPError as exc:
                st.error(f"API injoignable ({API_URL}) : {exc}")
                st.session_state.pop("token", None)
            else:
                if r.status_code == 200:
                    st.session_state.user = r.json()
                    st.session_state.history = []
                    st.rerun()
                else:
                    st.session_state.pop("token", None)
                    st.error("Jeton invalide.")
        st.stop()
    user = st.session_state.user
    st.success(f"{user['display_name']}\n\nrôle : {user['role']} · groupes : {', '.join(user['groups'])}")
    if st.button("Se déconnecter", width="stretch"):
        for k in ("user", "token", "history"):
            st.session_state.pop(k, None)
        st.rerun()
    try:
        h = httpx.get(f"{API_URL}/health", timeout=5).json()
        st.caption(f"API {h['status']} · {h['indexed_points']} passages · {h.get('indexed_figures')} figures · "
                   f"VLM {h.get('vlm_model')} ({'ok' if h.get('vlm_available') else 'indisponible'}) · "
                   f"reranker {h.get('reranker')}")
    except Exception:
        st.caption("API injoignable")

user = st.session_state.user
is_chef = user["role"] == "chef_atelier"
try:
    vehicles = api("GET", "/maintenance/vehicles").json()
except Exception:
    vehicles = []
plates = [v["equipment_id"] for v in vehicles]
plate_label = {v["equipment_id"]: f"{v['equipment_id']} — {v['brand']} {v['model']}" for v in vehicles}

tabs = st.tabs(["🏠 Tableau de bord", "💬 Assistant", "🚗 Véhicules", "✅ Approbations", "🕘 Mes demandes", "📚 Notices"])

# ------------------------------------------------------------------ dashboard
with tabs[0]:
    reqs = api("GET", "/agent/requests").json() if True else []
    pending = [r for r in reqs if r["status"] == "pending_approval"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Véhicules accessibles", len(vehicles))
    c2.metric("Demandes récentes", len(reqs))
    c3.metric("Brouillons en attente", len(pending))
    if is_chef and pending:
        st.info(f"{len(pending)} brouillon(s) attendent votre approbation (onglet Approbations).")
    st.markdown("Posez une question (avec ou sans photo) dans **Assistant** ; indiquez l'immatriculation pour "
                "consulter l'historique et préparer un ordre de réparation, qui ne sera créé qu'après approbation "
                "d'un chef d'atelier.")

# ------------------------------------------------------------------ assistant
with tabs[1]:
    for i, turn in enumerate(st.session_state.history):
        with st.chat_message("user"):
            st.markdown(turn["question"])
            if turn.get("photo"):
                st.image(turn["photo"], width=220)
        with st.chat_message("assistant"):
            render_agent(turn["response"], key=f"h{i}") if "response" in turn else st.error(turn["error"])
    c1, c2 = st.columns([2, 1])
    plate = c1.selectbox("Véhicule (immatriculation)", ["(aucun)"] + plates, format_func=lambda p: plate_label.get(p, p))
    want_ticket = c2.checkbox("Préparer un ordre de réparation", disabled=plate == "(aucun)")
    with st.expander("📷 Joindre une photo du tableau de bord (optionnel)"):
        photo = st.file_uploader("Photo (JPEG, PNG ou WebP, 8 Mo max)", type=["jpg", "jpeg", "png", "webp"],
                                 key=f"photo-{st.session_state.get('photo_key', 0)}")
        if photo is not None:
            st.image(photo.getvalue(), caption="Aperçu", width=260)
    question = st.chat_input("Ex. : Que signifie ce voyant ? / Le voyant de pression d'huile s'allume, que faire ?")
    if question:
        form = {"question": question, "request_ticket": str(bool(want_ticket)).lower()}
        if plate != "(aucun)":
            form["equipment_id"] = plate
        files = {"image": (photo.name, photo.getvalue(), photo.type or "image/jpeg")} if photo is not None else None
        with st.spinner("Analyse et recherche en cours (jusqu'à quelques minutes avec une photo)…"):
            try:
                r = api("POST", "/agent/requests", data=form, files=files)
                turn = {"question": question, "photo": photo.getvalue() if photo else None}
                turn.update({"response": r.json()} if r.status_code == 200 else {"error": f"Erreur {r.status_code} : {error_text(r)}"})
            except httpx.HTTPError as exc:
                turn = {"question": question, "error": f"API injoignable : {exc}"}
        st.session_state.history.append(turn)
        st.session_state.photo_key = st.session_state.get("photo_key", 0) + 1
        st.rerun()

# ------------------------------------------------------------------ vehicles
with tabs[2]:
    if not plates:
        st.info("Aucun véhicule accessible.")
    else:
        sel = st.selectbox("Véhicule", plates, format_func=lambda p: plate_label.get(p, p), key="veh")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Historique")
            r = api("GET", f"/maintenance/{sel}/history")
            render_history(r.json()) if r.status_code == 200 else st.error(error_text(r))
        with c2:
            st.subheader("Ordres de réparation ouverts")
            r = api("GET", f"/maintenance/{sel}/tickets")
            render_tickets(r.json()) if r.status_code == 200 else st.error(error_text(r))

# ------------------------------------------------------------------ approvals
with tabs[3]:
    pend = api("GET", "/agent/approvals").json()
    if not pend:
        st.info("Aucun brouillon en attente.")
    for p in pend:
        res = api("GET", f"/agent/requests/{p['thread_id']}").json()
        d = res.get("draft") or {}
        with st.container(border=True):
            st.markdown(f"**{d.get('equipment_id')} — {d.get('title')}** (demandé par {p['requester']}, révision {d.get('revision')})")
            st.write(d.get("description"))
            st.caption(f"Question d'origine : {res.get('question')} · empreinte {d.get('content_sha256', '')[:16]} · "
                       f"expire le {d.get('expires_at')}")
            if is_chef:
                c1, c2, c3 = st.columns(3)
                if c1.button("✅ Approuver ce contenu exact", key=f"ap-{p['thread_id']}"):
                    r = api("POST", f"/agent/approvals/{p['thread_id']}/approve", json={"content_sha256": d["content_sha256"]})
                    st.success("Ordre de réparation créé.") if r.status_code == 200 else st.error(error_text(r))
                    st.rerun()
                if c2.button("⛔ Refuser", key=f"rj-{p['thread_id']}"):
                    r = api("POST", f"/agent/approvals/{p['thread_id']}/reject", json={"reason": "refusé depuis l'interface web"})
                    st.rerun()
                if c3.button("🚫 Annuler", key=f"cn-{p['thread_id']}"):
                    api("POST", f"/agent/requests/{p['thread_id']}/cancel")
                    st.rerun()
                with st.expander("Modifier le brouillon (une nouvelle approbation sera nécessaire)"):
                    t = st.text_input("Titre", d.get("title", ""), key=f"t-{p['thread_id']}")
                    desc = st.text_area("Description", d.get("description", ""), key=f"d-{p['thread_id']}")
                    if st.button("Enregistrer la modification", key=f"ed-{p['thread_id']}"):
                        r = api("POST", f"/agent/approvals/{p['thread_id']}/edit", json={"title": t, "description": desc})
                        st.rerun() if r.status_code == 200 else st.error(error_text(r))
            else:
                st.caption("En attente de l'approbation d'un chef d'atelier.")
                if st.button("🚫 Annuler ma demande", key=f"cn-{p['thread_id']}"):
                    api("POST", f"/agent/requests/{p['thread_id']}/cancel")
                    st.rerun()

# ------------------------------------------------------------------ my requests
with tabs[4]:
    rows = api("GET", "/agent/requests").json()
    if rows:
        st.dataframe([{"demande": r["thread_id"][:8], "statut": STATUS_LABELS.get(r["status"], (r["status"],))[0],
                       "véhicule": r["equipment_id"], "brouillon": r["title"], "mise à jour": r["updated_at"],
                       "demandeur": r["requester"]} for r in rows], hide_index=True, width="stretch")
    else:
        st.info("Aucune demande.")

# ------------------------------------------------------------------ documents
with tabs[5]:
    r = api("GET", "/documents")
    docs = r.json() if r.status_code == 200 else []
    if docs:
        st.dataframe([{"id": d["document_id"], "notice": d["document_name"], "modèle": d["vehicle_model"],
                       "famille": d["equipment_type"], "groupes": ", ".join(d["access_permissions"]),
                       "pages": d["page_count"], "passages": d["chunk_count"], "figures": d.get("figure_count", 0),
                       "statut": d["status"]} for d in docs], hide_index=True, width="stretch")
    if is_chef:
        st.caption("Ajout / réindexation des notices : API `POST /documents/upload` puis `POST /documents/{id}/ingest`.")
