// Pipeline / model selector: each entry is a real backend pipeline with its models and live status.
import { AnimatePresence, motion } from "framer-motion";
import clsx from "clsx";
import { Bot, Check, ChevronDown, FileText, Images } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useStore } from "../lib/store";
import type { Mode } from "../lib/types";

export const MODES: Record<Mode, { name: string; icon: typeof Bot; endpoint: string; desc: string }> = {
  agent: { name: "Agent AutoDoc", icon: Bot, endpoint: "POST /agent/requests",
    desc: "Photo, notices, historique et tickets via MCP, brouillon d'ordre de réparation soumis à approbation." },
  multimodal: { name: "RAG multimodal", icon: Images, endpoint: "POST /v2/ask",
    desc: "Question avec ou sans photo : analyse visuelle, texte + pictogrammes, fusion RRF et reranking." },
  text: { name: "RAG texte", icon: FileText, endpoint: "POST /ask",
    desc: "Question documentaire rapide, réponse sourcée à partir des notices (V1)." },
};

export function ModelSelector() {
  const { settings, setSettings, health } = useStore();
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const close = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);
  const current = MODES[settings.mode];
  const vlmOk = health?.vlm_available ?? false;
  const llmOk = health?.llm_available ?? false;
  const models: Record<Mode, { label: string; ok: boolean }[]> = {
    agent: [{ label: health?.vlm_model?.replace("ollama:", "") ?? "qwen2.5vl:3b", ok: vlmOk },
            { label: "qwen2.5:7b", ok: llmOk }],
    multimodal: [{ label: health?.vlm_model?.replace("ollama:", "") ?? "qwen2.5vl:3b", ok: vlmOk }],
    text: [{ label: health?.llm_model?.replace("ollama:", "") ?? "qwen2.5:7b", ok: llmOk }],
  };
  const statusOk = models[settings.mode].every((m) => m.ok);

  return (
    <div className="relative" ref={ref}>
      <button onClick={() => setOpen((o) => !o)} aria-haspopup="listbox" aria-expanded={open}
        className="glow-border flex items-center gap-2.5 rounded-xl bg-ink-850/80 px-3 py-2 text-sm hairline transition-colors hover:bg-ink-800"
        data-active={open}>
        <current.icon className="h-4 w-4 text-violet-400" />
        <span className="font-medium">{current.name}</span>
        <span className={clsx("h-2 w-2 rounded-full", statusOk ? "bg-ok shadow-[0_0_8px] shadow-ok" : "bg-warn")} />
        <ChevronDown className={clsx("h-4 w-4 text-fg-subtle transition-transform", open && "rotate-180")} />
      </button>
      <AnimatePresence>
        {open && (
          <motion.div role="listbox" initial={{ opacity: 0, y: -6, scale: 0.98 }} animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -6, scale: 0.98 }} transition={{ duration: 0.16 }}
            className="glass absolute right-0 top-full z-50 mt-2 w-[min(400px,calc(100vw-2rem))] rounded-2xl p-2 shadow-card">
            {(Object.keys(MODES) as Mode[]).map((m) => {
              const d = MODES[m];
              const sel = settings.mode === m;
              return (
                <button key={m} role="option" aria-selected={sel} onClick={() => { setSettings({ mode: m }); setOpen(false); }}
                  className={clsx("flex w-full gap-3 rounded-xl p-3 text-left transition-colors", sel ? "bg-ink-800" : "hover:bg-ink-800/60")}>
                  <div className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-ink-850 hairline">
                    <d.icon className="h-4 w-4 text-violet-400" />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2 text-sm font-semibold">{d.name}
                      {sel && <Check className="h-4 w-4 text-violet-400" />}</div>
                    <p className="mt-0.5 text-xs leading-5 text-fg-muted">{d.desc}</p>
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {models[m].map((x) => (
                        <span key={x.label} className="inline-flex items-center gap-1.5 rounded-md bg-ink-850 px-2 py-0.5 font-mono text-[11px] text-fg-muted hairline">
                          <span className={clsx("h-1.5 w-1.5 rounded-full", x.ok ? "bg-ok" : "bg-warn")} />Ollama · {x.label}
                        </span>
                      ))}
                      <span className="rounded-md bg-ink-850 px-2 py-0.5 font-mono text-[11px] text-fg-subtle hairline">{d.endpoint}</span>
                    </div>
                  </div>
                </button>
              );
            })}
            <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1 px-3 pb-1.5 pt-2 text-[11px] text-fg-subtle hairline-t">
              <span>Index : {health?.indexed_points ?? "?"} passages · {health?.indexed_figures ?? "?"} figures</span>
              <span>Reranker : {health?.reranker ?? "?"}</span>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
