"""Response validation (EF-12, EF-13, EF-15).

The LLM output is never trusted as-is:
* citations are only kept if they point to a passage that was actually
  retrieved and shown to the model (no invented document / page);
* markers ``[n]`` that do not correspond to a retrieved passage are removed
  from the answer text and reported as an uncertainty;
* an "answered" status without any valid citation is downgraded to
  "no_source" — an unsourced answer is never returned as an answer.
"""

from __future__ import annotations

import re

from autodoc.schemas import AnswerResponse, Citation, LLMAnswer, RetrievedChunk, Versions

NO_SOURCE_MESSAGE = (
    "Je n'ai pas trouvé cette information dans les notices auxquelles vous avez accès. "
    "Je préfère ne pas répondre plutôt que d'inventer une information technique."
)
_MARKER_RE = re.compile(r"\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]")


def _markers(text: str) -> list[int]:
    out: list[int] = []
    for m in _MARKER_RE.finditer(text):
        out += [int(x) for x in m.group(1).split(",")]
    return out


def _strip_invalid_markers(text: str, valid: set[int]) -> str:
    def repl(m: re.Match) -> str:
        nums = [int(x) for x in m.group(1).split(",") if int(x) in valid]
        return "[" + ", ".join(map(str, nums)) + "]" if nums else ""

    return re.sub(r"\s+([.,;:])", r"\1", _MARKER_RE.sub(repl, text)).strip()


def make_citation(ref: int, r: RetrievedChunk, excerpt_chars: int = 400) -> Citation:
    c = r.chunk
    return Citation(
        ref=ref,
        document_id=c.document_id,
        document_name=c.document_name,
        document_version=c.document_version,
        page=c.page_number,
        printed_page=c.printed_page,
        element_id=c.element_id,
        section=c.section,
        excerpt=c.text[:excerpt_chars],
        score=round(r.score, 4),
    )


def validate_answer(
    raw: LLMAnswer,
    passages: list[RetrievedChunk],
    versions: Versions,
    *,
    vehicle_filter: str | None = None,
) -> AnswerResponse:
    valid_refs = set(range(1, len(passages) + 1))
    uncertainties = [u.strip() for u in raw.uncertainties if u and u.strip()]

    used = _markers(raw.answer)
    invalid = sorted({n for n in used + list(raw.cited_sources) if n not in valid_refs})
    answer = _strip_invalid_markers(raw.answer, valid_refs)
    if invalid:
        uncertainties.append(f"Références invalides retirées : {invalid} (aucun extrait correspondant).")

    answer = re.sub(r"\[n\]\s*", "", answer)  # literal placeholder copied from the instructions
    answer = re.sub(r"^\s*(\[pictogramme\]\s*)+", "", answer)

    # Citations = markers present in the answer text (in order of appearance). If the model
    # listed valid sources but forgot the inline markers, the markers are appended so every
    # returned citation stays visible in the text.
    cited = [n for n in dict.fromkeys(_markers(answer)) if n in valid_refs]
    if not cited:
        declared = [n for n in dict.fromkeys(raw.cited_sources) if n in valid_refs]
        if declared and answer:
            answer = f"{answer.rstrip()} " + "".join(f"[{n}]" for n in declared)
            cited = declared
    citations = [make_citation(n, passages[n - 1]) for n in cited]

    status = raw.status
    clarification = (raw.clarification_question or "").strip() or None

    if status == "answered" and not citations:
        status = "no_source"
        uncertainties.append("La réponse générée ne s'appuyait sur aucun extrait cité ; elle a été écartée.")
    if status == "no_source":
        return AnswerResponse(
            status="no_source", answer=NO_SOURCE_MESSAGE, citations=[], uncertainties=uncertainties,
            vehicle_filter=vehicle_filter, versions=versions,
        )
    if status == "needs_clarification" and not clarification:
        clarification = "Pouvez-vous préciser le modèle exact du véhicule ?"
    if not answer:
        answer = clarification or NO_SOURCE_MESSAGE
    return AnswerResponse(
        status=status, answer=answer, citations=citations, uncertainties=uncertainties,
        clarification_question=clarification if status == "needs_clarification" else None,
        vehicle_filter=vehicle_filter, versions=versions,
    )


# ---------------------------------------------------------------------------
# V2 — multimodal answers
# ---------------------------------------------------------------------------
INSUFFICIENT_MESSAGE = (
    "Les notices auxquelles vous avez accès ne permettent pas de répondre avec certitude. "
    "Je préfère ne pas répondre plutôt que d'inventer une information technique."
)


def validate_answer_v2(raw, passages: list[RetrievedChunk], versions: Versions, *, vehicle_filter: str | None = None):
    """Validate an LLMAnswerV2 against the passages actually shown to the model."""
    from autodoc.schemas import MultimodalAnswer, ProposedAction

    valid_refs = set(range(1, len(passages) + 1))
    uncertainties = [u.strip() for u in raw.uncertainties if u and u.strip()]
    used = _markers(raw.answer) + _markers(raw.proposed_action or "")
    invalid = sorted({n for n in used + list(raw.cited_sources) if n not in valid_refs})
    if invalid:
        uncertainties.append(f"Références invalides retirées : {invalid} (aucun extrait correspondant).")

    answer = _strip_invalid_markers(raw.answer, valid_refs)
    answer = re.sub(r"\[n\]\s*", "", answer)
    answer = re.sub(r"^\s*(\[pictogramme\]\s*)+", "", answer)
    cited = [n for n in dict.fromkeys(_markers(answer)) if n in valid_refs]
    if not cited:
        declared = [n for n in dict.fromkeys(raw.cited_sources) if n in valid_refs]
        if declared and answer:
            answer = f"{answer.rstrip()} " + "".join(f"[{n}]" for n in declared)
            cited = declared

    action = None
    if raw.proposed_action and raw.proposed_action.strip():
        text = _strip_invalid_markers(raw.proposed_action, valid_refs)
        refs = [n for n in dict.fromkeys(_markers(text)) if n in valid_refs]
        if refs:
            action = ProposedAction(description=text, citation_refs=refs)
            cited += [n for n in refs if n not in cited]
        else:
            uncertainties.append("Action proposée sans source retirée.")

    citations = [make_citation(n, passages[n - 1]) for n in cited]
    status = raw.status
    clarification = (raw.clarification_question or "").strip() or None

    if status == "answered" and not citations:
        status = "insufficient_evidence"
        uncertainties.append("La réponse générée ne s'appuyait sur aucun extrait cité ; elle a été écartée.")
    if status == "insufficient_evidence":
        return MultimodalAnswer(status="insufficient_evidence", answer=INSUFFICIENT_MESSAGE, citations=[],
                                uncertainties=uncertainties, vehicle_filter=vehicle_filter, versions=versions)
    if status == "needs_clarification" and not clarification:
        clarification = "Pouvez-vous préciser le modèle du véhicule ou envoyer une photo plus nette du témoin ?"
    return MultimodalAnswer(
        status=status, answer=answer or (clarification or INSUFFICIENT_MESSAGE), citations=citations,
        uncertainties=uncertainties, proposed_action=action if status == "answered" else None,
        clarification_question=clarification if status == "needs_clarification" else None,
        vehicle_filter=vehicle_filter, versions=versions,
    )
