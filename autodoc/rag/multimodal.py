"""V2 multimodal RAG pipeline (promptV2 §4).

    1. question (+ optional photo)  — photo validated and resized
    2. VLM analysis of the photo     — observations only (model call #1)
       illegible / off-topic photo   -> needs_clarification (ask for a new photo, EF-10)
    3. vehicle: menu > question > vehicle readable on the photo (EF-07)
    4. text retrieval      BGE-M3 on question + visual description     (20 passages)
    5. visual retrieval    caption search (BGE-M3 on figure captions)  (10 figures)
                           CLIP text -> image                          (10 figures)
                           CLIP photo -> image                         (10 figures)
       every search is filtered by the user's groups and the vehicle, inside Qdrant
    6. RRF fusion: figures vote for the passage of their page that surrounds them
    7. context = 5 best passages; relevance gate -> insufficient_evidence
    8. answer generation (model call #2), answer_v2 prompt
    9. validation: citations ⊆ retrieved passages, statuses, proposed action sourced

Only metadata is logged (user, status, counts, latency).
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field

from autodoc.config import Settings, get_settings
from autodoc.figures.store import CAPTION_VEC, IMAGE_VEC, FigureStore
from autodoc.rag.fusion import rrf
from autodoc.rag.pipeline import RAGPipeline
from autodoc.rag.prompts import format_sources, load_prompt, sanitize_untrusted
from autodoc.rag.validation import INSUFFICIENT_MESSAGE, validate_answer_v2
from autodoc.rag.vehicle import resolve_vehicle
from autodoc.schemas import (
    AskRequest, Chunk, Citation, MultimodalAnswer, RetrievedChunk, RetrievedFigure, User, Versions, VisualAnalysis,
)
from autodoc.vision.image_input import PreparedImage, prepare_image

log = logging.getLogger("autodoc.rag.v2")

@dataclass
class AnalysisStep:
    t0: float
    prepared: PreparedImage | None = None
    analysis: VisualAnalysis | None = None
    observations: list[str] = field(default_factory=list)
    extra_unc: list[str] = field(default_factory=list)
    calls: int = 0
    versions: Versions | None = None
    early: MultimodalAnswer | None = None


@dataclass
class RetrievalStep:
    context: list[RetrievedChunk] = field(default_factory=list)
    figures_shown: list[Citation] = field(default_factory=list)
    vehicle_label: str | None = None
    n_candidates: int = 0
    early: MultimodalAnswer | None = None


ILLEGIBLE_QUESTION = ("La photo ne permet pas d'identifier le témoin. Pouvez-vous reprendre une photo nette du "
                      "tableau de bord, témoin allumé, de face et sans reflet ?")


# The VLM sometimes adds a meaning to what it sees ("... ce qui signifie que le niveau d'huile est bas").
# Meanings must come from the manuals only: such interpretive clauses are cut from the observations.
_INTERPRETIVE = re.compile(r"[,;]?\s*(ce qui|cela|qui)?\s*(signifi|indiqu|veut dire|signal|alert|nécessit|il faut|"
                           r"vous devez|probablement|risque)\w*.*$", re.IGNORECASE)


def _visual_only(text: str) -> str:
    return _INTERPRETIVE.sub("", text).strip(" ,;.")


def describe_observations(a: VisualAnalysis) -> list[str]:
    out = []
    for v in a.voyants:
        s = f"Témoin {v.couleur} : {v.forme}"
        if v.symbole_probable:
            s += f" (ressemble à : {v.symbole_probable})"
        s += f" — netteté {v.certitude}"
        out.append(s)
    out += [f"Texte lisible : {t}" for t in a.texte_lisible if t.strip()]
    if a.vehicule_visible:
        out.append(f"Véhicule lisible sur la photo : {a.vehicule_visible}")
    out += [o for o in (_visual_only(x) for x in a.observations) if len(o) > 3]
    return out


def visual_query(question: str, a: VisualAnalysis | None) -> str:
    if a is None or not a.voyants:
        return question
    parts = [f"témoin {v.couleur} {v.symbole_probable or ''} {v.forme}".strip() for v in a.voyants[:3]]
    return f"{question} — " + " ; ".join(parts)


def merge_fused_and_reranked(fused: list, reranked: list, n: int, keep_fused: int = 2) -> list:
    """Context for photo questions: the best fused passages (photo + text signals) are always kept,
    the reranker fills the rest. The cross-encoder is trained on text questions and can demote the
    passage found through the photo (observed in the V4 acceptance test)."""
    out, seen = [], set()
    for r in fused[:keep_fused] + reranked:
        if r.chunk.element_id not in seen:
            seen.add(r.chunk.element_id)
            out.append(r)
        if len(out) == n:
            break
    return out


def _contains(bbox: tuple, point: tuple[float, float]) -> bool:
    return bbox[0] - 2 <= point[0] <= bbox[2] + 2 and bbox[1] - 2 <= point[1] <= bbox[3] + 2


def figure_citation(i: int, rf: RetrievedFigure) -> Citation:
    f = rf.figure
    return Citation(ref=i, document_id=f.document_id, document_name=f.document_name,
                    document_version=f.document_version, page=f.page_number, printed_page=f.printed_page,
                    element_id=f.element_id, element_type=f.element_type, section=f.section,
                    excerpt=f.caption or (f.section or ""), score=round(rf.score, 4))


class MultimodalRAGPipeline:
    def __init__(self, text: RAGPipeline, figures: FigureStore, clip, analyzer, generator,
                 settings: Settings | None = None):
        self.text = text
        self.figures = figures
        self.clip = clip
        self.analyzer = analyzer
        self.generator = generator
        self.settings = settings or get_settings()
        self.prompt = load_prompt(self.settings.prompts_dir, self.settings.answer_prompt_v2)

    def versions(self, with_image: bool) -> Versions:
        model = self.generator.model_name
        prompt = self.prompt.version
        if with_image:
            model = f"{self.analyzer.model_name} (analyse) + {model} (réponse)"
            prompt = f"{self.analyzer.prompt_version} + {prompt}"
        from autodoc.rerank import reranker_label

        return Versions(model=model, prompt=prompt, reranker=reranker_label(self.text.reranker), index="v2",
                        embedding=f"{self.settings.embedding_model} + CLIP ViT-B/32")

    # ----------------------------------------------------------------- retrieval
    def _chunk_for_figure(self, f, cache: dict) -> Chunk | None:
        key = (f.document_id, f.page_number)
        if key not in cache:
            cache[key] = self.text.store.chunks_on_page(*key)
        chunks = cache[key]
        if not chunks:
            return None
        cx, cy = (f.bbox[0] + f.bbox[2]) / 2, (f.bbox[1] + f.bbox[3]) / 2
        inside = [c for c in chunks if _contains(c.bbox, (cx, cy))]
        if inside:
            return min(inside, key=lambda c: (c.bbox[2] - c.bbox[0]) * (c.bbox[3] - c.bbox[1]))
        return min(chunks, key=lambda c: abs((c.bbox[1] + c.bbox[3]) / 2 - cy) + abs((c.bbox[0] + c.bbox[2]) / 2 - cx))

    def retrieve(self, question: str, user: User, analysis: VisualAnalysis | None, prepared: PreparedImage | None,
                 vehicle_tags: list[str] | None, vehicle_brand: str | None):
        s = self.settings
        query = visual_query(question, analysis)
        qvec = self.text.embedder.embed_query(query)
        text_hits = self.text.store.search(qvec, user.groups, limit=s.retrieval_top_k,
                                           vehicle_tags=vehicle_tags, vehicle_brand=vehicle_brand)
        fig_lists: dict[str, list[RetrievedFigure]] = {
            "caption": self.figures.search(qvec, user.groups, using=CAPTION_VEC, limit=s.figure_top_k,
                                           vehicle_tags=vehicle_tags, vehicle_brand=vehicle_brand),
            "clip_text": self.figures.search(self.clip.embed_texts([query])[0], user.groups, using=IMAGE_VEC,
                                             limit=s.figure_top_k, vehicle_tags=vehicle_tags, vehicle_brand=vehicle_brand),
        }
        if prepared is not None:
            # whole photo + each lit light cropped and normalised to the manuals' style (vision/localize.py)
            from autodoc.vision.localize import pictogram_queries

            queries = [prepared.image] + pictogram_queries(prepared.image)
            best: dict[str, RetrievedFigure] = {}
            for vec in self.clip.embed_images(queries):
                for h in self.figures.search(vec, user.groups, using=IMAGE_VEC, limit=s.figure_top_k,
                                             vehicle_tags=vehicle_tags, vehicle_brand=vehicle_brand):
                    if h.figure.element_id not in best or h.score > best[h.figure.element_id].score:
                        best[h.figure.element_id] = h
            fig_lists["image"] = sorted(best.values(), key=lambda h: -h.score)[: s.figure_top_k]
        # figures vote for the passage that surrounds them on their page
        cache: dict = {}
        chunk_by_id: dict[str, Chunk] = {h.chunk.element_id: h.chunk for h in text_hits}
        bge_score = {h.chunk.element_id: h.score for h in text_hits}
        mapped: dict[str, list[str]] = {}
        for name, hits in fig_lists.items():
            ids = []
            for h in hits:
                c = self._chunk_for_figure(h.figure, cache)
                if c is not None:
                    chunk_by_id.setdefault(c.element_id, c)
                    ids.append(c.element_id)
            mapped[name] = ids
        rankings = [[h.chunk.element_id for h in text_hits], mapped["caption"], mapped["clip_text"]]
        weights = [1.0, 1.0, 0.5]  # CLIP text->pictogram measured weak (docs/V2_MODEL_BENCHMARK.md)
        if "image" in mapped:
            rankings.append(mapped["image"])
            weights.append(1.0)
        fused = rrf(rankings, k=s.rrf_k, weights=weights)
        passages = [RetrievedChunk(chunk=chunk_by_id[k], score=round(sc, 5)) for k, sc in fused]
        return passages, text_hits, fig_lists, bge_score

    # -------------------------------------------------------------------- steps
    # The workflow is split in three steps so the LangGraph agent (V3/V4) can run them as separate
    # nodes; ``answer()`` chains them for the /v2/ask endpoint (unchanged behaviour).
    def step_analyze(self, req: AskRequest, user: User, image: bytes | None) -> "AnalysisStep":
        s = self.settings
        st = AnalysisStep(t0=time.perf_counter())
        st.prepared = prepare_image(image, max_mb=s.max_image_mb, stored_max_side=s.stored_image_max_side,
                                    vlm_max_side=s.vlm_image_max_side) if image else None
        st.versions = self.versions(st.prepared is not None)
        if st.prepared is not None:
            st.analysis = self.analyzer.analyze(st.prepared.vlm_jpeg, req.question)
            st.calls += 1
            st.observations = describe_observations(st.analysis)
            if st.prepared.degraded_reasons:
                st.extra_unc.append("Photo de qualité dégradée : " + ", ".join(st.prepared.degraded_reasons) + ".")
            a = st.analysis
            if not a.lisible or (not a.voyants and a.type_image in ("illisible", "autre")):
                reason = a.raison_illisible or "témoin non identifiable sur la photo"
                st.early = self._finish(MultimodalAnswer(
                    status="needs_clarification", answer=ILLEGIBLE_QUESTION, clarification_question=ILLEGIBLE_QUESTION,
                    visual_observations=st.observations, visual_analysis=a, image=st.prepared.info,
                    uncertainties=st.extra_unc + [f"Photo inexploitable : {reason}."], versions=st.versions,
                ), user, st.t0, st.calls, 0)
        return st

    def step_retrieve(self, req: AskRequest, user: User, a: "AnalysisStep") -> "RetrievalStep":
        s = self.settings
        r = RetrievalStep()
        analysis, prepared = a.analysis, a.prepared
        hint = req.question + (f" {analysis.vehicule_visible}" if analysis and analysis.vehicule_visible else "")
        vehicle = resolve_vehicle(hint, self.text.readable_vehicle_tags(user), req.vehicle_model, req.vehicle_brand)
        r.vehicle_label = vehicle.label
        if vehicle.unknown_models and not vehicle.tags:
            r.early = self._finish(MultimodalAnswer(
                status="insufficient_evidence", answer=INSUFFICIENT_MESSAGE, visual_observations=a.observations,
                visual_analysis=analysis, image=prepared.info if prepared else None, vehicle_filter=vehicle.label,
                uncertainties=a.extra_unc + [f"Aucune notice accessible pour : {', '.join(vehicle.unknown_models)}."],
                versions=a.versions), user, a.t0, a.calls, 0)
            return r
        brand = vehicle.brand.capitalize() if vehicle.brand and not vehicle.tags else None
        passages, text_hits, fig_lists, _ = self.retrieve(req.question, user, analysis, prepared, vehicle.tags or None, brand)
        r.n_candidates = len(passages)
        best_text = text_hits[0].score if text_hits else 0.0
        best_image = fig_lists["image"][0].score if fig_lists.get("image") else 0.0
        r.figures_shown = self._figures_to_show(fig_lists)
        if not passages or (best_text < s.min_relevance_score and best_image < s.min_figure_score):
            r.early = self._finish(MultimodalAnswer(
                status="insufficient_evidence", answer=INSUFFICIENT_MESSAGE, visual_observations=a.observations,
                visual_analysis=analysis, image=prepared.info if prepared else None, vehicle_filter=vehicle.label,
                retrieved_figures=r.figures_shown,
                uncertainties=a.extra_unc + [f"Aucun élément suffisamment pertinent (texte {best_text:.2f} / "
                                             f"seuil {s.min_relevance_score}, image {best_image:.2f} / seuil {s.min_figure_score})."],
                versions=a.versions), user, a.t0, a.calls, len(passages))
            return r
        reranked = self.text.reranker.rerank(visual_query(req.question, analysis), passages[: s.rerank_top_k])
        n_ctx = req.top_n or s.context_top_n
        r.context = (merge_fused_and_reranked(passages, reranked, n_ctx) if prepared is not None
                     else reranked[:n_ctx])
        return r

    def step_generate(self, req: AskRequest, user: User, a: "AnalysisStep", r: "RetrievalStep") -> MultimodalAnswer:
        prepared = a.prepared
        raw = self.generator.generate(self.prompt, {
            "sources": format_sources(r.context),
            "observations": "\n".join(f"- {sanitize_untrusted(o)}" for o in a.observations) or "aucune photo fournie",
            "question": req.question,
            "vehicle": r.vehicle_label or "non précisé",
        }, image_jpeg=prepared.vlm_jpeg if prepared else None)
        calls = a.calls + 1
        resp = validate_answer_v2(raw, r.context, a.versions, vehicle_filter=r.vehicle_label)
        resp.visual_observations = a.observations
        resp.visual_analysis = a.analysis
        resp.image = prepared.info if prepared else None
        resp.retrieved_figures = self._prioritise_cited_pages(r.figures_shown, resp.citations)
        resp.uncertainties = a.extra_unc + resp.uncertainties
        if prepared is not None and resp.status == "answered":
            resp.uncertainties.append("Identification du témoin fondée sur l'analyse visuelle de la photo : "
                                      "à confirmer sur le véhicule.")
        return self._finish(resp, user, a.t0, calls, r.n_candidates)

    # -------------------------------------------------------------------- answer
    def answer(self, req: AskRequest, user: User, image: bytes | None = None) -> MultimodalAnswer:
        a = self.step_analyze(req, user, image)
        if a.early is not None:
            return a.early
        r = self.step_retrieve(req, user, a)
        if r.early is not None:
            return r.early
        return self.step_generate(req, user, a, r)

    def _figures_to_show(self, fig_lists: dict[str, list[RetrievedFigure]], n: int = 4) -> list[Citation]:
        order = fig_lists.get("image", []) + fig_lists.get("caption", [])
        seen, out = set(), []
        for rf in order:
            if rf.figure.element_id in seen:
                continue
            seen.add(rf.figure.element_id)
            out.append(figure_citation(len(out) + 1, rf))
            if len(out) == n:
                break
        return out

    @staticmethod
    def _prioritise_cited_pages(figs: list[Citation], cites: list[Citation]) -> list[Citation]:
        pages = {(c.document_id, c.page) for c in cites}
        return sorted(figs, key=lambda f: (0 if (f.document_id, f.page) in pages else 1, f.ref))

    def _finish(self, resp: MultimodalAnswer, user: User, t0: float, calls: int, n_candidates: int) -> MultimodalAnswer:
        resp.model_calls = calls
        resp.latency_ms = int((time.perf_counter() - t0) * 1000)
        if calls > self.settings.max_model_calls:  # defensive: V2 makes at most 2
            raise RuntimeError("model call budget exceeded")
        if resp.latency_ms > self.settings.max_processing_s * 1000:
            resp.uncertainties.append(f"Traitement plus long que le budget de {int(self.settings.max_processing_s)} s "
                                      f"({resp.latency_ms / 1000:.0f} s).")
        log.info("ask_v2 user=%s status=%s image=%s citations=%d figures=%d candidates=%d calls=%d latency_ms=%d",
                 user.user_id, resp.status, resp.image is not None, len(resp.citations), len(resp.retrieved_figures),
                 n_candidates, calls, resp.latency_ms)
        return resp
