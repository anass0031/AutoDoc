"""Compare vision-language models on the same photos, same prompt, same JSON schema as AutoDoc.

    python eval/compare_vlm.py qwen3-vl:4b qwen2.5vl:3b qwen2.5vl:7b

For each model: warm-up call (load time measured separately), then every case of eval/dataset:
  colour_ok       expected ISO colour found (strict), colour_ok_lenient (orange ≈ jaune / ambre)
  light_ok        the described shape / probable symbol matches the light (keyword rules below)
  no_doc_ok       for the 3 photos without a warning light: no light reported or photo judged unusable
  latency         seconds per photo, model already loaded
Placement (GPU/CPU split, size) is read from `ollama ps`. Results: eval/results/vlm_compare_<run>/.
"""

from __future__ import annotations

import csv
import io
import json
import statistics
import subprocess
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from autodoc.schemas import VisualAnalysis  # noqa: E402

KEYWORDS = {   # light -> words that identify it in a free description
    "pression_huile": ["huile", "burette", "oil"],
    "charge_batterie": ["batterie", "accumulateur", "battery"],
    "circuit_freinage": ["frein", "exclamation", "brake"],
    "abs": ["abs"],
    "mini_carburant": ["carburant", "essence", "pompe", "station", "plein", "fuel"],
    "pression_pneus": ["pneu", "pression", "fer a cheval", "tyre", "tire"],
    "feux_croisement": ["phare", "feux", "feu ", "croisement", "projecteur", "lampe", "lumiere", "faisceau", "headlight"],
    "feux_route": ["phare", "feux", "feu ", "route", "projecteur", "lampe", "lumiere", "faisceau", "headlight"],
}
LENIENT = {"orange": {"orange", "jaune", "ambre", "amber"}, "rouge": {"rouge"}, "vert": {"vert"}, "bleu": {"bleu"}}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", (s or "").lower())
    return "".join(c for c in s if not unicodedata.combining(c))


def ollama_ps(model: str) -> str:
    out = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout
    line = next((l for l in out.splitlines() if l.startswith(model)), "")
    return " ".join(line.split()[2:6]) if line else "?"


def main() -> int:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_ollama import ChatOllama

    models = sys.argv[1:] or ["qwen3-vl:4b", "qwen2.5vl:3b", "qwen2.5vl:7b"]
    spec = yaml.safe_load((ROOT / "prompts" / "visual_analysis_v1.yaml").read_text(encoding="utf-8"))
    cases = [json.loads(l) for l in (ROOT / "eval/dataset/cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out = ROOT / "eval" / "results" / datetime.now().strftime("vlm_compare_%Y%m%d_%H%M")
    out.mkdir(parents=True, exist_ok=True)

    def jpeg(path: Path) -> str:
        import base64

        img = Image.open(path).convert("RGB")
        img.thumbnail((512, 512))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode()

    rows, summary = [], {}
    for model in models:
        kw = {"reasoning": False} if model.startswith("qwen3") else {}
        chain = ChatOllama(model=model, temperature=0, num_ctx=4096, keep_alive="15m",
                           client_kwargs={"timeout": 900}, **kw).with_structured_output(VisualAnalysis, method="json_schema")

        def analyse(b64: str, question: str) -> VisualAnalysis:
            msgs = [SystemMessage(content=spec["system"]), HumanMessage(content=[
                {"type": "text", "text": spec["human"].format(question=question)},
                {"type": "image_url", "image_url": f"data:image/jpeg;base64,{b64}"}])]
            r = chain.invoke(msgs)
            return VisualAnalysis(**r) if isinstance(r, dict) else r

        subprocess.run(["ollama", "stop", model], capture_output=True)
        t = time.perf_counter()
        analyse(jpeg(ROOT / "eval/dataset" / cases[0]["image"]), "warm-up")
        load_s = round(time.perf_counter() - t, 1)
        placement = ollama_ps(model)
        print(f"== {model}: first call {load_s}s, placement {placement}", flush=True)
        lat = []
        for c in cases:
            t = time.perf_counter()
            try:
                a, err = analyse(jpeg(ROOT / "eval/dataset" / c["image"]), c["question"]), None
            except Exception as exc:
                a, err = None, f"{type(exc).__name__}: {exc}"[:200]
            dt = round(time.perf_counter() - t, 1)
            lat.append(dt)
            lights = a.voyants if a else []
            text = norm(" ".join(f"{v.forme} {v.symbole_probable or ''}" for v in lights))
            colours = {norm(v.couleur) for v in lights}
            exp = c.get("expected_colour")
            row = {"model": model, "id": c["id"], "category": c["category"], "light": c["light"], "expected_colour": exp,
                   "colours": "|".join(sorted(colours)), "description": text[:160], "lisible": a.lisible if a else None,
                   "latency_s": dt, "error": err}
            if c["light"]:
                row["colour_ok"] = exp in colours
                row["colour_ok_lenient"] = bool(colours & LENIENT.get(exp, {exp}))
                row["light_ok"] = any(k in text for k in KEYWORDS[c["light"]])
            else:
                row["no_doc_ok"] = bool(a) and (not a.lisible or not lights or a.type_image in ("autre", "illisible"))
            rows.append(row)
            print(f"  {c['id']:18s} {dt:6.1f}s colour={row.get('colour_ok', '-')!s:5} light={row.get('light_ok', row.get('no_doc_ok'))!s:5} | {text[:70]}", flush=True)
        mine = [r for r in rows if r["model"] == model]
        lit = [r for r in mine if r["light"]]
        nod = [r for r in mine if not r["light"]]
        pct = lambda xs: round(100 * sum(bool(x) for x in xs) / len(xs), 1) if xs else None  # noqa: E731
        summary[model] = {
            "placement": placement, "first_call_s": load_s,
            "latency_median_s": statistics.median(lat), "latency_max_s": max(lat),
            "colour_ok_%": pct([r["colour_ok"] for r in lit]), "colour_ok_lenient_%": pct([r["colour_ok_lenient"] for r in lit]),
            "light_identified_%": pct([r["light_ok"] for r in lit]),
            "light_identified_clear_%": pct([r["light_ok"] for r in lit if r["category"] == "clear"]),
            "light_identified_low_quality_%": pct([r["light_ok"] for r in lit if r["category"] == "low_quality"]),
            "no_doc_correct_%": pct([r["no_doc_ok"] for r in nod]), "errors": sum(bool(r["error"]) for r in mine),
        }
        subprocess.run(["ollama", "stop", model], capture_output=True)
        print(json.dumps(summary[model], ensure_ascii=False), flush=True)

    with open(out / "per_case.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"results -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
