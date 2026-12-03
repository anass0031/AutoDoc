import { AnimatePresence, motion } from "framer-motion";
import clsx from "clsx";
import {
  AlertTriangle, Camera, Car, Check, ChevronDown, Copy, Eye, FileText, History, Loader2, MoreHorizontal,
  RefreshCw, Share2, ShieldCheck, ThumbsDown, ThumbsUp, Volume2, VolumeX, Wrench, XCircle,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import remarkGfm from "remark-gfm";
import { api } from "../lib/api";
import { useStore } from "../lib/store";
import type { AgentResponse, Answer, ChatMessage, Citation } from "../lib/types";
import { AuthImage, Modal, StatusPill } from "./Overlays";

const fmtTime = (t: number) => new Date(t).toLocaleTimeString("fr-FR", { hour: "2-digit", minute: "2-digit" });

export function UserMessage({ m }: { m: ChatMessage }) {
  return (
    <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.3 }}
      className="flex justify-end">
      <div className="max-w-[85%] space-y-2 md:max-w-[70%]">
        {m.photo && <img src={m.photo} alt="Photo envoyée" className="ml-auto max-h-56 rounded-2xl object-cover hairline" />}
        <div className="rounded-3xl rounded-tr-lg bg-gradient-to-br from-violet-600/90 to-indigo-600/90 px-4 py-3 text-[15px] leading-6 text-white shadow-glow">
          {m.text}
        </div>
        <div className="flex items-center justify-end gap-2 text-[11px] text-fg-subtle">
          {m.plate && <span className="inline-flex items-center gap-1"><Car className="h-3 w-3" />{m.plate}</span>}
          {m.ticket && <span className="inline-flex items-center gap-1 text-violet-400"><Wrench className="h-3 w-3" />ordre de réparation</span>}
          <span>{fmtTime(m.createdAt)}</span>
        </div>
      </div>
    </motion.div>
  );
}

const STEPS: Record<string, string[]> = {
  agent: ["Vérification des droits", "Analyse de la photo", "Consultation du véhicule (MCP)", "Recherche dans les notices",
          "Reranking des passages", "Rédaction de la réponse", "Vérification des citations"],
  multimodal: ["Analyse de la photo", "Recherche texte et pictogrammes", "Fusion RRF et reranking", "Rédaction de la réponse"],
  text: ["Recherche dans les notices", "Rédaction de la réponse sourcée"],
};

export function Thinking({ mode, hasPhoto }: { mode: string; hasPhoto: boolean }) {
  const steps = (STEPS[mode] ?? STEPS.text).filter((s) => hasPhoto || !s.includes("photo"));
  const [i, setI] = useState(0);
  useEffect(() => {
    const t = setInterval(() => setI((x) => Math.min(x + 1, steps.length - 1)), hasPhoto ? 9000 : 3500);
    return () => clearInterval(t);
  }, [steps.length, hasPhoto]);
  return (
    <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} className="flex gap-3">
      <AssistantAvatar thinking />
      <div className="rounded-3xl rounded-tl-lg bg-ink-900/80 px-4 py-3 hairline">
        <div className="flex items-center gap-2.5">
          <span className="flex gap-1">
            {[0, 1, 2].map((d) => (
              <motion.span key={d} className="h-1.5 w-1.5 rounded-full bg-gradient-to-r from-violet-400 to-cyan-300"
                animate={{ y: [0, -4, 0], opacity: [0.4, 1, 0.4] }} transition={{ duration: 0.9, repeat: Infinity, delay: d * 0.15 }} />
            ))}
          </span>
          <AnimatePresence mode="wait">
            <motion.span key={i} initial={{ opacity: 0, y: 4 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -4 }}
              className="bg-gradient-to-r from-fg-muted via-fg to-fg-muted bg-[length:200%_100%] bg-clip-text text-sm text-transparent animate-shimmer">
              {steps[i]}…
            </motion.span>
          </AnimatePresence>
        </div>
        {hasPhoto && <p className="mt-1.5 text-[11px] text-fg-subtle">L'analyse d'une photo prend environ une minute sur ce serveur.</p>}
      </div>
    </motion.div>
  );
}

function AssistantAvatar({ thinking = false }: { thinking?: boolean }) {
  return (
    <div className="relative mt-0.5 grid h-8 w-8 shrink-0 place-items-center rounded-xl bg-ink-850 hairline">
      {thinking && <span className="absolute inset-0 rounded-xl border border-violet-400/60 animate-pulse-ring" />}
      <svg viewBox="0 0 64 64" className="h-5 w-5">
        <defs><linearGradient id="av" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#8b5cf6" /><stop offset="1" stopColor="#22d3ee" /></linearGradient></defs>
        <circle cx="32" cy="32" r="18" fill="none" stroke="url(#av)" strokeWidth="6" />
        <circle cx="32" cy="32" r="6" fill="url(#av)" />
      </svg>
    </div>
  );
}

/** Progressive reveal of an answer that arrived complete (the API is not streamed). */
function useReveal(text: string, enabled: boolean, done: () => void) {
  const [n, setN] = useState(enabled ? 0 : text.length);
  useEffect(() => {
    if (!enabled) { setN(text.length); return; }
    let i = 0;
    const step = Math.max(2, Math.round(text.length / 90));
    const t = setInterval(() => {
      i = Math.min(text.length, i + step);
      setN(i);
      if (i >= text.length) { clearInterval(t); done(); }
    }, 16);
    return () => clearInterval(t);
  }, [text, enabled]); // eslint-disable-line react-hooks/exhaustive-deps
  return text.slice(0, n);
}

export function AssistantMessage({ m, onRegenerate, onUpdate }: {
  m: ChatMessage; onRegenerate: () => void; onUpdate: (patch: Partial<ChatMessage>) => void;
}) {
  const { settings, toast } = useStore();
  const ans = m.answer;
  const agent = m.agent;
  const [citation, setCitation] = useState<Citation | null>(null);
  const [speaking, setSpeaking] = useState(false);
  const [menu, setMenu] = useState(false);
  const [details, setDetails] = useState(false);
  const shown = useReveal(ans?.answer ?? "", settings.progressiveText && !m.revealed && !!ans, () => onUpdate({ revealed: true }));
  const status = agent?.status ?? ans?.status ?? "error";

  const md = useMemo(() => shown.replace(/\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]/g, (_, g: string) =>
    g.split(",").map((n) => `[${n.trim()}](#cite-${n.trim()})`).join("")), [shown]);
  const cites = ans?.citations ?? [];
  const plain = useMemo(() => {
    if (!ans) return m.error ?? "";
    const src = cites.map((c) => `[${c.ref}] ${c.document_name}, page ${c.page}`).join("\n");
    return `${ans.answer}${src ? "\n\nSources :\n" + src : ""}`;
  }, [ans, cites, m.error]);

  const copy = async () => { await navigator.clipboard.writeText(plain); toast("Réponse copiée.", "ok"); };
  const share = async () => {
    if (navigator.share) { try { await navigator.share({ title: "AutoDoc", text: plain }); } catch { /* cancelled */ } }
    else { await navigator.clipboard.writeText(plain); toast("Réponse copiée pour le partage.", "ok"); }
  };
  const speak = () => {
    if (speaking) { speechSynthesis.cancel(); setSpeaking(false); return; }
    const u = new SpeechSynthesisUtterance((ans?.answer ?? "").replace(/\[\d+\]/g, ""));
    u.lang = "fr-FR"; u.rate = settings.voiceRate;
    u.onend = () => setSpeaking(false);
    speechSynthesis.speak(u); setSpeaking(true);
  };
  useEffect(() => () => speechSynthesis.cancel(), []);
  const autoRead = useRef(false);
  useEffect(() => {
    if (settings.autoRead && ans && !autoRead.current && !m.revealed) { autoRead.current = true; speak(); }
  }, [ans]); // eslint-disable-line react-hooks/exhaustive-deps

  if (m.error) {
    return (
      <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} className="flex gap-3">
        <AssistantAvatar />
        <div className="flex items-start gap-3 rounded-3xl rounded-tl-lg border border-bad/30 bg-bad/10 px-4 py-3">
          <XCircle className="mt-0.5 h-5 w-5 shrink-0 text-bad" />
          <div><p className="text-sm text-fg">{m.error}</p>
            <button className="mt-2 text-xs font-medium text-violet-400 hover:underline" onClick={onRegenerate}>Réessayer</button></div>
        </div>
      </motion.div>
    );
  }

  return (
    <motion.div initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35, ease: [0.16, 1, 0.3, 1] }}
      className="group flex gap-3">
      <AssistantAvatar />
      <div className="min-w-0 flex-1 space-y-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-display text-sm font-semibold">AutoDoc</span>
          <StatusPill status={status} />
          <span className="text-[11px] text-fg-subtle">{fmtTime(m.createdAt)}</span>
        </div>

        {!!ans?.visual_observations?.length && (
          <div className="rounded-2xl bg-cyan-400/[.06] p-3.5 hairline">
            <div className="mb-1.5 flex items-center gap-2 text-xs font-semibold text-cyan-300">
              <Camera className="h-3.5 w-3.5" /> Ce que montre la photo <span className="font-normal text-fg-subtle">— observation, pas une information de la notice</span>
            </div>
            <ul className="space-y-1 text-sm text-fg-muted">{ans.visual_observations.map((o, i) => <li key={i}>• {o}</li>)}</ul>
          </div>
        )}

        {ans && (
          <div className="prose-ai">
            <ReactMarkdown remarkPlugins={[remarkGfm]} rehypePlugins={[rehypeHighlight]}
              components={{
                a: ({ href, children }) => {
                  const ref = href?.startsWith("#cite-") ? Number(href.slice(6)) : null;
                  if (ref) {
                    const c = cites.find((x) => x.ref === ref);
                    return <button className="cite" onClick={() => c && setCitation(c)}
                      aria-label={`Source ${ref}`} title={c ? `${c.document_name} — p. ${c.page}` : undefined}>{children}</button>;
                  }
                  return <a href={href} className="text-violet-400 underline" target="_blank" rel="noreferrer">{children}</a>;
                },
                pre: ({ children }) => <CodeBlock>{children}</CodeBlock>,
              }}>{md}</ReactMarkdown>
          </div>
        )}

        {ans?.proposed_action && (
          <div className="flex gap-3 rounded-2xl bg-violet-500/[.08] p-3.5 hairline">
            <Wrench className="mt-0.5 h-4 w-4 shrink-0 text-violet-400" />
            <div className="text-sm"><span className="font-semibold">Action recommandée par la notice : </span>
              <span className="text-fg-muted">{ans.proposed_action.description}</span></div>
          </div>
        )}
        {ans?.clarification_question && (
          <div className="rounded-2xl bg-cyan-400/[.07] p-3.5 text-sm hairline">❓ {ans.clarification_question}</div>
        )}

        {cites.length > 0 && (
          <div className="flex flex-wrap gap-2">
            {cites.map((c) => (
              <motion.button key={c.ref} whileHover={{ y: -2 }} onClick={() => setCitation(c)}
                className="glow-border flex max-w-full items-center gap-2.5 rounded-xl bg-ink-850 px-3 py-2 text-left hairline">
                <span className="grid h-6 w-6 shrink-0 place-items-center rounded-lg bg-violet-500/15 font-mono text-[11px] font-semibold text-violet-400">{c.ref}</span>
                <span className="min-w-0">
                  <span className="block truncate text-xs font-medium">{c.document_name.replace("Notice d'utilisation ", "")}</span>
                  <span className="block text-[11px] text-fg-subtle">page {c.page}{c.printed_page ? ` · imprimée ${c.printed_page}` : ""}</span>
                </span>
                <Eye className="h-3.5 w-3.5 shrink-0 text-fg-subtle" />
              </motion.button>
            ))}
          </div>
        )}

        {!!ans?.retrieved_figures?.length && (
          <div>
            <div className="label mb-2">Pictogrammes et figures des notices</div>
            <div className="flex gap-2 overflow-x-auto pb-1">
              {ans.retrieved_figures.map((f) => (
                <figure key={f.element_id} className="w-28 shrink-0 overflow-hidden rounded-xl bg-white/95 hairline">
                  <AuthImage path={`/figures/${encodeURIComponent(f.element_id)}/image`} alt={f.excerpt || "figure"} className="h-20 w-full object-contain p-1.5" />
                  <figcaption className="truncate bg-ink-850 px-2 py-1 text-[10px] text-fg-muted" title={f.excerpt}>
                    p.{f.page} · {f.excerpt || f.element_type}</figcaption>
                </figure>
              ))}
            </div>
          </div>
        )}

        {agent && <AgentExtras res={agent} onUpdate={(a) => onUpdate({ agent: a })} />}

        {!!ans?.uncertainties?.length && (
          <details className="group/u rounded-2xl bg-warn/[.05] px-3.5 py-2.5 hairline">
            <summary className="flex cursor-pointer list-none items-center gap-2 text-xs font-medium text-warn">
              <AlertTriangle className="h-3.5 w-3.5" /> Ce qui reste incertain ({ans.uncertainties.length})
              <ChevronDown className="ml-auto h-3.5 w-3.5 transition-transform group-open/u:rotate-180" />
            </summary>
            <ul className="mt-2 space-y-1 text-xs text-fg-muted">{ans.uncertainties.map((u, i) => <li key={i}>• {u}</li>)}</ul>
          </details>
        )}

        {settings.showTrace && agent && (
          <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-fg-subtle">
            {agent.trace.map((t, i) => (
              <span key={i} className="inline-flex items-center gap-1.5">
                <span className="rounded-md bg-ink-850 px-1.5 py-0.5 font-mono hairline">{t}</span>
                {i < agent.trace.length - 1 && <span className="text-ink-600">›</span>}
              </span>
            ))}
            <span className="ml-1">· {agent.model_calls} appels modèle · {agent.mcp_calls.length} MCP · {agent.auto_seconds}s</span>
          </div>
        )}

        <div className="flex items-center gap-0.5 opacity-100 transition-opacity md:opacity-0 md:group-hover:opacity-100 md:focus-within:opacity-100">
          <ActionBtn label="Copier" onClick={copy}><Copy className="h-4 w-4" /></ActionBtn>
          <ActionBtn label="Régénérer" onClick={onRegenerate}><RefreshCw className="h-4 w-4" /></ActionBtn>
          <ActionBtn label="Utile" active={m.feedback === "up"} onClick={() => onUpdate({ feedback: m.feedback === "up" ? undefined : "up" })}>
            <ThumbsUp className="h-4 w-4" /></ActionBtn>
          <ActionBtn label="Pas utile" active={m.feedback === "down"} onClick={() => onUpdate({ feedback: m.feedback === "down" ? undefined : "down" })}>
            <ThumbsDown className="h-4 w-4" /></ActionBtn>
          <ActionBtn label="Partager" onClick={share}><Share2 className="h-4 w-4" /></ActionBtn>
          <ActionBtn label={speaking ? "Arrêter la lecture" : "Lire à voix haute"} active={speaking} onClick={speak}>
            {speaking ? <VolumeX className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}</ActionBtn>
          <div className="relative">
            <ActionBtn label="Plus d'actions" onClick={() => setMenu((x) => !x)}><MoreHorizontal className="h-4 w-4" /></ActionBtn>
            <AnimatePresence>
              {menu && (
                <motion.div initial={{ opacity: 0, y: 4 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 4 }}
                  className="glass absolute bottom-10 left-0 z-20 w-56 rounded-xl p-1.5 shadow-card" onMouseLeave={() => setMenu(false)}>
                  <MenuItem onClick={() => { setDetails(true); setMenu(false); }}>Détails techniques</MenuItem>
                  <MenuItem onClick={async () => { await navigator.clipboard.writeText(cites.map((c) => `[${c.ref}] ${c.document_name} p.${c.page} (${c.element_id})`).join("\n")); toast("Sources copiées.", "ok"); setMenu(false); }}>Copier les sources</MenuItem>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
          {ans?.versions && <span className="ml-2 hidden truncate text-[11px] text-fg-subtle lg:inline">
            {ans.versions.reranker ? `reranker ${ans.versions.reranker.split(":")[0]} · ` : ""}{ans.latency_ms ? `${(ans.latency_ms / 1000).toFixed(1)} s` : ""}</span>}
        </div>
      </div>

      <Modal open={!!citation} onClose={() => setCitation(null)} wide
        title={citation ? `[${citation.ref}] ${citation.document_name} — page ${citation.page}` : ""}>
        {citation && (
          <div className="grid gap-5 md:grid-cols-[1fr_280px]">
            <AuthImage path={`/documents/${citation.document_id}/pages/${citation.page}/image?element_id=${encodeURIComponent(citation.element_id)}`}
              alt={`Page ${citation.page}`} className="min-h-[300px] w-full rounded-2xl bg-white object-contain" />
            <div className="space-y-3 text-sm">
              {citation.section && <div><div className="label mb-1">Section</div><p className="text-fg-muted">{citation.section}</p></div>}
              <div><div className="label mb-1">Passage cité</div><p className="leading-6 text-fg-muted">{citation.excerpt}</p></div>
              <div className="text-xs text-fg-subtle">Élément {citation.element_id}{citation.printed_page ? ` · page imprimée ${citation.printed_page}` : ""}</div>
            </div>
          </div>
        )}
      </Modal>
      <Modal open={details} onClose={() => setDetails(false)} title="Détails techniques" wide>
        <pre className="overflow-x-auto rounded-2xl bg-ink-950 p-4 font-mono text-xs text-fg-muted hairline">
          {JSON.stringify({ status, versions: ans?.versions, model_calls: ans?.model_calls ?? agent?.model_calls,
            mcp_calls: agent?.mcp_calls, trace: agent?.trace, errors: agent?.errors, latency_ms: ans?.latency_ms,
            auto_seconds: agent?.auto_seconds, vehicle_filter: ans?.vehicle_filter }, null, 2)}
        </pre>
      </Modal>
    </motion.div>
  );
}

function AgentExtras({ res, onUpdate }: { res: AgentResponse; onUpdate: (a: AgentResponse) => void }) {
  const { me, toast } = useStore();
  const [busy, setBusy] = useState<string | null>(null);
  const act = async (kind: "approve" | "reject" | "cancel") => {
    setBusy(kind);
    try {
      const r = kind === "approve" ? await api.approve(res.thread_id, res.draft!.content_sha256)
        : kind === "reject" ? await api.reject(res.thread_id, "refusé depuis l'assistant") : await api.cancel(res.thread_id);
      onUpdate(r);
      toast(kind === "approve" ? "Ordre de réparation créé." : kind === "reject" ? "Brouillon refusé." : "Demande annulée.", "ok");
    } catch (e) { toast((e as Error).message, "error"); } finally { setBusy(null); }
  };
  return (
    <div className="space-y-2.5">
      {res.history && (
        <Collapse icon={<History className="h-4 w-4 text-cyan-300" />}
          title={`${res.history.vehicle.equipment_id} · ${res.history.vehicle.brand} ${res.history.vehicle.model} — historique (MCP)`}>
          <ul className="space-y-1.5">
            {res.history.interventions.map((i, k) => (
              <li key={k} className="flex gap-3 text-xs"><span className="w-20 shrink-0 font-mono text-fg-subtle">{i.date}</span>
                <span className="text-fg-muted"><span className="font-medium text-fg">{i.kind}</span> · {i.mileage_km.toLocaleString("fr-FR")} km — {i.notes}</span></li>
            ))}
          </ul>
        </Collapse>
      )}
      {res.open_tickets && (
        <Collapse icon={<FileText className="h-4 w-4 text-cyan-300" />} title={`Ordres de réparation ouverts : ${res.open_tickets.tickets.length}`}>
          {res.open_tickets.tickets.length === 0 ? <p className="text-xs text-fg-subtle">Aucun.</p> : (
            <ul className="space-y-1.5">{res.open_tickets.tickets.map((t) => (
              <li key={t.ticket_id} className="text-xs text-fg-muted"><span className="font-mono text-fg-subtle">n°{t.ticket_id}</span> · {t.title}</li>))}</ul>
          )}
        </Collapse>
      )}
      {res.draft && res.status === "pending_approval" && (
        <motion.div initial={{ opacity: 0, scale: 0.98 }} animate={{ opacity: 1, scale: 1 }}
          className="glow-border rounded-2xl bg-ink-850 p-4 hairline" data-active="true">
          <div className="mb-2 flex items-center gap-2 text-xs font-semibold text-violet-400">
            <Wrench className="h-4 w-4" /> Brouillon d'ordre de réparation — {res.draft.equipment_id} · révision {res.draft.revision}
          </div>
          <p className="font-medium">{res.draft.title}</p>
          <p className="mt-1.5 whitespace-pre-line text-sm leading-6 text-fg-muted">{res.draft.description}</p>
          <div className="mt-3 flex flex-wrap items-center gap-2">
            {me?.role === "chef_atelier" ? (
              <>
                <button className="btn-primary" disabled={!!busy} onClick={() => act("approve")}>
                  {busy === "approve" ? <Loader2 className="h-4 w-4 animate-spin" /> : <ShieldCheck className="h-4 w-4" />} Approuver ce contenu exact</button>
                <button className="btn-soft" disabled={!!busy} onClick={() => act("reject")}>Refuser</button>
              </>
            ) : <span className="text-xs text-fg-subtle">En attente de l'approbation d'un chef d'atelier.</span>}
            <button className="btn-ghost" disabled={!!busy} onClick={() => act("cancel")}>Annuler</button>
            <span className="ml-auto font-mono text-[10px] text-fg-subtle">empreinte {res.draft.content_sha256.slice(0, 12)}</span>
          </div>
        </motion.div>
      )}
      {res.ticket?.ticket && (
        <div className="flex items-center gap-2.5 rounded-2xl bg-ok/10 p-3.5 text-sm hairline">
          <Check className="h-4 w-4 text-ok" /> Ticket n°{res.ticket.ticket.ticket_id} — {res.ticket.ticket.title}
          <span className="text-xs text-fg-subtle">({res.ticket.created ? "créé via MCP" : "déjà existant : aucun doublon"})</span>
        </div>
      )}
      {res.errors.length > 0 && <p className="text-xs text-warn">⚠ {res.errors.join(" · ")}</p>}
    </div>
  );
}

function Collapse({ icon, title, children }: { icon: React.ReactNode; title: string; children: React.ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="rounded-2xl bg-ink-850/70 hairline">
      <button onClick={() => setOpen((o) => !o)} aria-expanded={open} className="flex w-full items-center gap-2.5 px-3.5 py-2.5 text-left text-sm">
        {icon}<span className="flex-1 truncate font-medium">{title}</span>
        <ChevronDown className={clsx("h-4 w-4 text-fg-subtle transition-transform", open && "rotate-180")} />
      </button>
      <AnimatePresence initial={false}>
        {open && <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }} exit={{ height: 0, opacity: 0 }}
          className="overflow-hidden"><div className="px-3.5 pb-3">{children}</div></motion.div>}
      </AnimatePresence>
    </div>
  );
}

function ActionBtn({ label, onClick, active, children }: { label: string; onClick: () => void; active?: boolean; children: React.ReactNode }) {
  return <button onClick={onClick} aria-label={label} title={label}
    className={clsx("icon-btn h-8 w-8", active && "bg-violet-500/15 text-violet-400")}>{children}</button>;
}
function MenuItem({ onClick, children }: { onClick: () => void; children: React.ReactNode }) {
  return <button onClick={onClick} className="w-full rounded-lg px-3 py-2 text-left text-sm text-fg-muted hover:bg-ink-800 hover:text-fg">{children}</button>;
}

function CodeBlock({ children }: { children: React.ReactNode }) {
  const ref = useRef<HTMLPreElement>(null);
  const [ok, setOk] = useState(false);
  return (
    <div className="relative my-3">
      <button onClick={async () => { await navigator.clipboard.writeText(ref.current?.innerText ?? ""); setOk(true); setTimeout(() => setOk(false), 1500); }}
        className="absolute right-2 top-2 rounded-lg bg-ink-700 px-2 py-1 text-[11px] text-fg-muted hover:text-fg" aria-label="Copier le code">
        {ok ? "Copié" : "Copier"}</button>
      <pre ref={ref} className="overflow-x-auto rounded-2xl bg-ink-950 p-4 font-mono text-[13px] hairline">{children}</pre>
    </div>
  );
}

export type { Answer };
