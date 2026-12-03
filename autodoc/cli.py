"""Command line entry points.

    python -m autodoc.cli ingest [--manifest config/manuals.yaml] [--only ID] [--force]
    python -m autodoc.cli list
    python -m autodoc.cli ask "Que signifie le voyant de pression d'huile sur une Dacia ?" --user chef

With embedded Qdrant (no AUTODOC_QDRANT_URL), the index can only be opened by
one process at a time: stop the API before running ingestion from the CLI,
or ingest through the API endpoint instead.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from autodoc.config import PROJECT_ROOT, get_settings


def _services():
    from autodoc.embeddings import get_embedder
    from autodoc.ingestion.pipeline import IngestionService
    from autodoc.registry import DocumentRegistry
    from autodoc.vectorstore import QdrantStore

    s = get_settings()
    registry = DocumentRegistry(s.registry_path)
    store = QdrantStore(s)
    return s, registry, store, IngestionService(registry, store, get_embedder(), s)


def cmd_ingest(args) -> int:
    from autodoc.ingestion.pipeline import load_manifest

    s, registry, store, svc = _services()
    items = load_manifest(PROJECT_ROOT / args.manifest, s.manuals_dir)
    rc = 0
    for path, meta in items:
        if args.only and meta.document_id not in args.only:
            continue
        svc.register(path, meta)
        try:
            r = svc.ingest(meta.document_id, force=args.force)
            print(f"[ok] {r.document_id}: {r.pages} pages, {r.chunks} chunks, OCR {r.ocr_pages} "
                  f"(skipped {r.ocr_skipped_pages}), {r.seconds}s", flush=True)
        except Exception as exc:
            print(f"[failed] {meta.document_id}: {exc}", flush=True)
            rc = 1
    print(f"collection {s.qdrant_collection}: {store.count()} points")
    store.close()
    return rc


def cmd_ingest_figures(args) -> int:
    """V2: extract figures & pictograms of indexed manuals, index them with CLIP + captions."""
    from autodoc.embeddings import get_clip
    from autodoc.figures.pipeline import FigureIngestionService
    from autodoc.figures.store import FigureStore
    from autodoc.storage import LocalObjectStore

    s, registry, store, svc = _services()
    figs = FigureStore(store.client, s.qdrant_figures_collection)
    fsvc = FigureIngestionService(registry, figs, LocalObjectStore(s.figures_dir), get_clip(), svc.embedder, s)
    rc = 0
    for rec in registry.list():
        if args.only and rec.document_id not in args.only:
            continue
        if not args.force and rec.figure_count and figs.count(rec.document_id) == rec.figure_count:
            print(f"[skip] {rec.document_id}: {rec.figure_count} figures already indexed", flush=True)
            continue
        try:
            r = fsvc.ingest(rec.document_id)
            print(f"[ok] {r.document_id}: {r.figures} figures ({r.pictos} pictogrammes, "
                  f"{r.with_caption} avec légende), {r.seconds}s", flush=True)
        except Exception as exc:
            print(f"[failed] {rec.document_id}: {exc}", flush=True)
            rc = 1
    print(f"collection {s.qdrant_figures_collection}: {figs.count()} figures")
    store.close()
    return rc


def cmd_ask_v2(args) -> int:
    from pathlib import Path

    from autodoc.api.services import Services
    from autodoc.schemas import AskRequest

    svc = Services.build()
    users = {u.user_id: u for u in svc.auth._users.values()}
    if args.user not in users:
        print(f"unknown user {args.user}", file=sys.stderr)
        return 2
    image = Path(args.image).read_bytes() if args.image else None
    resp = svc.multimodal.answer(AskRequest(question=args.question, vehicle_model=args.vehicle), users[args.user], image)
    print(json.dumps(resp.model_dump(mode="json", exclude={"visual_analysis"}), ensure_ascii=False, indent=2))
    svc.store.close()
    return 0


def cmd_list(args) -> int:
    s, registry, store, _ = _services()
    for r in registry.list():
        print(f"{r.document_id:40s} {r.status.value:9s} pages={r.page_count} chunks={r.chunk_count} "
              f"figures={r.figure_count} "
              f"groups={','.join(r.access_permissions)} points={store.count(r.document_id)}")
    store.close()
    return 0


def cmd_ask(args) -> int:
    from autodoc.rag.pipeline import build_default_pipeline
    from autodoc.schemas import AskRequest
    from autodoc.security import load_users

    users = {u.user_id: u for u in load_users(get_settings().users_file).values()}
    if args.user not in users:
        print(f"unknown user {args.user}; known: {', '.join(users)}", file=sys.stderr)
        return 2
    pipe = build_default_pipeline()
    resp = pipe.answer(AskRequest(question=args.question, vehicle_model=args.vehicle), users[args.user])
    print(json.dumps(resp.model_dump(mode="json"), ensure_ascii=False, indent=2))
    pipe.store.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "sentence_transformers", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(prog="autodoc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest", help="index the manuals listed in a manifest")
    p.add_argument("--manifest", default="config/manuals.yaml")
    p.add_argument("--only", nargs="*", help="document ids to ingest")
    p.add_argument("--force", action="store_true", help="re-index even if unchanged")
    p.set_defaults(func=cmd_ingest)
    p = sub.add_parser("ingest-figures", help="V2: index figures and pictograms of the registered manuals")
    p.add_argument("--only", nargs="*")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_ingest_figures)
    p = sub.add_parser("ask-v2", help="V2: multimodal question (optional photo)")
    p.add_argument("question")
    p.add_argument("--image", default=None)
    p.add_argument("--user", default="chef")
    p.add_argument("--vehicle", default=None)
    p.set_defaults(func=cmd_ask_v2)
    p = sub.add_parser("list", help="list registered documents")
    p.set_defaults(func=cmd_list)
    p = sub.add_parser("ask", help="ask a question from the command line")
    p.add_argument("question")
    p.add_argument("--user", default="chef")
    p.add_argument("--vehicle", default=None)
    p.set_defaults(func=cmd_ask)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
