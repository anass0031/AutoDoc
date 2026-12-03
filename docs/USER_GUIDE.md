# User guide

## Mechanic (web)

1. Open http://localhost:8501 and log in with your token.
2. **Assistant** tab: choose the vehicle (registration) if you want its history or a repair order, optionally
   attach a photo of the dashboard (*Joindre une photo*), and type your question.
3. The answer shows separately: what the photo shows (observations), what the manuals say (with the manual,
   the page and the framed passage), what remains uncertain, and the manual figures found.
4. Tick *Préparer un ordre de réparation* to get a draft; it is created only after a workshop manager approves
   it. Follow it in *Mes demandes*; you can cancel it while it is pending.
5. **Véhicules** tab: history and open repair orders of the vehicles of your group.

## Workshop manager

* **Approbations** tab: read the exact draft (title, description, fingerprint), then *Approuver ce contenu
  exact*, *Refuser*, *Annuler* or *Modifier* (a modified draft must be approved again).
* Notices: upload / re-index manuals through the API (`/documents/upload`, `/documents/{id}/ingest`).

## Telegram

| Command | Use |
|---|---|
| `/start` | check that your Telegram account is linked |
| `/ask <question>` | documentary question |
| photo + caption | analysis of the photo (caption = question; `/create_ticket AA-123-AA` in the caption prepares a draft) |
| `/history AA-123-AA`, `/tickets AA-123-AA` | vehicle history, open repair orders |
| `/create_ticket AA-123-AA <constat>` | prepare a draft |
| `/approve <id>` | (manager) shows the exact draft with *Approuver ce contenu* / *Refuser* buttons |
| `/cancel <id>` | cancel a pending request |

AutoDoc never guarantees a diagnosis and never replaces a qualified technician; when the manuals do not contain
the answer it says so.
