import { AnimatePresence, motion } from "framer-motion";
import { Bell, Car, ClipboardList, ImagePlus, Menu, Moon, Sparkles, Sun, Wrench } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError } from "../lib/api";
import { uid, useStore } from "../lib/store";
import type { ChatMessage, Conversation, Mode, Vehicle } from "../lib/types";
import { Composer, type ComposerHandle } from "./Composer";
import { AssistantMessage, Thinking, UserMessage } from "./Message";
import { ModelSelector } from "./ModelSelector";
import { Orb } from "./Orb";

async function thumbnail(file: File, max = 360): Promise<string> {
  const url = URL.createObjectURL(file);
  try {
    const img = await new Promise<HTMLImageElement>((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = url; });
    const k = Math.min(1, max / Math.max(img.width, img.height));
    const c = document.createElement("canvas");
    c.width = Math.round(img.width * k); c.height = Math.round(img.height * k);
    c.getContext("2d")!.drawImage(img, 0, 0, c.width, c.height);
    return c.toDataURL("image/jpeg", 0.8);
  } finally { URL.revokeObjectURL(url); }
}

export function ChatView({ onOpenMenu, pending, openApprovals, vehicles }: {
  onOpenMenu: () => void; pending: number; openApprovals: () => void; vehicles: Vehicle[];
}) {
  const { me, conversations, activeId, setActive, upsert, settings, setSettings, toast } = useStore();
  const conv = conversations.find((c) => c.id === activeId) ?? null;
  const [busy, setBusy] = useState(false);
  const abort = useRef<AbortController | null>(null);
  const files = useRef<Map<string, File>>(new Map());     // photos of this session (for regenerate)
  const composer = useRef<ComposerHandle>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const convRef = useRef<Conversation | null>(conv);
  convRef.current = conv;

  useEffect(() => {
    if (!conv?.messages.length) { scroller.current?.scrollTo({ top: 0 }); return; }   // welcome screen: stay on top
    scroller.current?.scrollTo({ top: scroller.current.scrollHeight, behavior: "smooth" });
  }, [conv?.messages.length, busy]); // eslint-disable-line react-hooks/exhaustive-deps

  const save = useCallback((c: Conversation) => { convRef.current = c; upsert(c); }, [upsert]);

  const patchMessage = useCallback((cid: string, mid: string, patch: Partial<ChatMessage>) => {
    const c = convRef.current?.id === cid ? convRef.current : conversations.find((x) => x.id === cid);
    if (!c) return;
    save({ ...c, messages: c.messages.map((m) => (m.id === mid ? { ...m, ...patch } : m)) });
  }, [conversations, save]);

  const run = useCallback(async (c: Conversation, user: ChatMessage, image: File | null, mode: Mode) => {
    const pendingMsg: ChatMessage = { id: uid(), role: "assistant", createdAt: Date.now(), pending: true, mode };
    let cur: Conversation = { ...c, messages: [...c.messages, pendingMsg], updatedAt: Date.now() };
    save(cur);
    setBusy(true);
    const ctl = new AbortController();
    abort.current = ctl;
    try {
      const r = await api.ask(mode, { question: user.text!, image, plate: user.plate, ticket: user.ticket }, ctl.signal);
      cur = { ...convRef.current!, messages: convRef.current!.messages.map((m) => m.id === pendingMsg.id
        ? { ...m, pending: false, answer: r.answer, agent: r.agent, createdAt: Date.now() } : m) };
      save(cur);
      if (r.agent?.status === "pending_approval") toast("Brouillon d'ordre de réparation créé : en attente d'approbation.", "info");
    } catch (e) {
      const aborted = (e as Error).name === "AbortError";
      const msg = aborted ? "Génération interrompue."
        : e instanceof ApiError ? (e.status === 429 ? e.message : e.status === 503 ? "Le modèle est indisponible (Ollama)." : `Erreur ${e.status} : ${e.message}`)
        : "API injoignable.";
      save({ ...convRef.current!, messages: convRef.current!.messages.map((m) => m.id === pendingMsg.id
        ? { ...m, pending: false, error: msg } : m) });
    } finally {
      setBusy(false);
      abort.current = null;
    }
  }, [save, toast]);

  const send = useCallback(async ({ text, image, plate, ticket }: { text: string; image: File | null; plate: string | null; ticket: boolean }) => {
    const photo = image ? await thumbnail(image) : undefined;
    const user: ChatMessage = { id: uid(), role: "user", createdAt: Date.now(), text, photo, plate, ticket, mode: settings.mode };
    if (image) files.current.set(user.id, image);
    const base: Conversation = convRef.current ?? {
      id: uid(), title: text.length > 52 ? text.slice(0, 50) + "…" : text, createdAt: Date.now(), updatedAt: Date.now(), messages: [],
    };
    const c = { ...base, messages: [...base.messages, user], updatedAt: Date.now() };
    save(c);
    setActive(c.id);
    run(c, user, image, settings.mode);
  }, [run, save, setActive, settings.mode]);

  const regenerate = useCallback((assistantId: string) => {
    const c = convRef.current;
    if (!c || busy) return;
    const idx = c.messages.findIndex((m) => m.id === assistantId);
    const user = [...c.messages.slice(0, idx)].reverse().find((m) => m.role === "user");
    if (!user) return;
    const image = files.current.get(user.id) ?? null;
    if (user.photo && !image) toast("La photo d'origine n'est plus disponible : la question est relancée sans photo.", "info");
    const trimmed = { ...c, messages: c.messages.filter((m) => m.id !== assistantId) };
    save(trimmed);
    run(trimmed, user, image, (user.mode ?? settings.mode) as Mode);
  }, [busy, run, save, settings.mode, toast]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === "o") { e.preventDefault(); setActive(null); composer.current?.focus(); }
      if (e.key === "Escape" && busy) abort.current?.abort();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [busy, setActive]);

  const firstName = (me?.display_name ?? "").split(/\s+/)[0];
  const empty = !conv || conv.messages.length === 0;
  const suggestions = [
    { icon: ImagePlus, tone: "from-violet-500/25 to-violet-500/0 text-violet-300", title: "Identifier un voyant",
      text: "Photo du tableau de bord → réponse sourcée", action: () => { if (settings.mode === "text") setSettings({ mode: "agent" }); composer.current?.pickImage(); } },
    { icon: Sparkles, tone: "from-sky-500/25 to-sky-500/0 text-sky-300", title: "Comprendre une procédure",
      text: "Pression des pneus, vidange, roue de secours…", action: () => composer.current?.setText("Comment changer une roue sur un Dacia Duster ?") },
    { icon: Car, tone: "from-cyan-400/25 to-cyan-400/0 text-cyan-300", title: "Historique d'un véhicule",
      text: "Interventions et tickets ouverts via MCP", action: () => { setSettings({ mode: "agent" }); composer.current?.setText("Résume l'historique de ce véhicule et ses ordres de réparation ouverts."); } },
    { icon: Wrench, tone: "from-fuchsia-500/25 to-fuchsia-500/0 text-fuchsia-300", title: "Préparer un ordre de réparation",
      text: "Brouillon soumis au chef d'atelier", action: () => { setSettings({ mode: "agent" }); composer.current?.setText("Le témoin de pression d'huile s'allume en roulant, prépare un ordre de réparation."); } },
  ];
  const chips = ["Témoin de pression d'huile", "Témoin de charge batterie Dokker", "Pression des pneus Clio", "Témoin ABS Kangoo"];

  return (
    <div className="relative flex h-full min-w-0 flex-1 flex-col">
      <header className="relative z-20 flex items-center gap-2 px-4 py-3 md:px-6">
        <button className="icon-btn md:hidden" onClick={onOpenMenu} aria-label="Ouvrir le menu"><Menu className="h-5 w-5" /></button>
        <div className="min-w-0 flex-1 truncate text-sm text-fg-muted">{conv?.title ?? ""}</div>
        <ModelSelector />
        <button className="icon-btn relative" onClick={openApprovals} aria-label={`Approbations en attente : ${pending}`}>
          <Bell className="h-[18px] w-[18px]" />
          {pending > 0 && <span className="absolute right-1.5 top-1.5 h-2 w-2 rounded-full bg-violet-500 shadow-[0_0_8px] shadow-violet-500" />}
        </button>
        <button className="icon-btn hidden sm:inline-flex" aria-label="Changer de thème"
          onClick={() => setSettings({ theme: settings.theme === "dark" ? "light" : "dark" })}>
          {settings.theme === "dark" ? <Sun className="h-[18px] w-[18px]" /> : <Moon className="h-[18px] w-[18px]" />}
        </button>
      </header>

      <div ref={scroller} className="relative z-10 min-h-0 flex-1 overflow-y-auto scroll-smooth">
        <AnimatePresence mode="wait">
          {empty ? (
            <motion.section key="welcome" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0, y: -8 }}
              className="mx-auto flex min-h-full max-w-4xl flex-col items-center justify-center px-4 pb-8 pt-2 text-center md:px-6">
              <div className="scale-75 sm:scale-100"><Orb size={150} state={busy ? "thinking" : "idle"} /></div>
              <motion.h1 initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.15, duration: 0.6 }}
                className="mt-2 font-display text-3xl font-extrabold sm:mt-6 tracking-tight sm:text-[42px] sm:leading-[1.1]">
                Bonjour, <span className="text-gradient">{firstName}</span>
              </motion.h1>
              <motion.p initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.25, duration: 0.6 }}
                className="mt-2 font-display text-xl font-semibold text-fg sm:text-2xl">Quel voyant ou quelle procédure aujourd'hui ?</motion.p>
              <motion.p initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.35 }}
                className="mt-3 max-w-xl text-sm text-fg-muted">
                Réponses tirées des notices officielles Dacia et Renault, avec la page exacte.
                Envoyez une photo du tableau de bord ou posez votre question.
              </motion.p>
              <div className="mt-6 grid w-full grid-cols-2 gap-2.5 sm:mt-8 sm:gap-3 lg:grid-cols-4">
                {suggestions.map((s, i) => (
                  <motion.button key={s.title} onClick={s.action}
                    initial={{ opacity: 0, y: 18 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.4 + i * 0.07, duration: 0.5 }}
                    whileHover={{ y: -4 }} whileTap={{ scale: 0.98 }}
                    className="glow-border group relative overflow-hidden rounded-2xl bg-ink-900/70 p-3 text-left hairline backdrop-blur sm:p-4">
                    <div className={`pointer-events-none absolute inset-x-0 top-0 h-24 bg-gradient-to-b ${s.tone.split(" ").slice(0, 2).join(" ")} opacity-60`} />
                    <div className={`relative grid h-10 w-10 place-items-center rounded-xl bg-ink-850 hairline ${s.tone.split(" ")[2]}`}>
                      <s.icon className="h-5 w-5" />
                    </div>
                    <div className="relative mt-3 font-display text-[13px] font-semibold leading-5 sm:mt-4 sm:text-[15px]">{s.title}</div>
                    <div className="relative mt-1 hidden text-xs leading-5 text-fg-muted sm:block">{s.text}</div>
                  </motion.button>
                ))}
              </div>
              <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.75 }} className="mt-5 hidden flex-wrap justify-center gap-2 sm:flex">
                {chips.map((c) => <button key={c} className="chip" onClick={() => composer.current?.setText(`Que signifie le ${c.toLowerCase()} ?`)}>
                  <ClipboardList className="h-3.5 w-3.5" />{c}</button>)}
              </motion.div>
            </motion.section>
          ) : (
            <motion.div key="thread" initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="mx-auto max-w-3xl space-y-7 px-4 pb-8 pt-2 md:px-6">
              {conv!.messages.map((m, i) => m.role === "user" ? <UserMessage key={m.id} m={m} />
                : m.pending ? <Thinking key={m.id} mode={m.mode ?? "agent"} hasPhoto={!!conv!.messages[i - 1]?.photo} />
                : <AssistantMessage key={m.id} m={m} onRegenerate={() => regenerate(m.id)}
                    onUpdate={(p) => patchMessage(conv!.id, m.id, p)} />)}
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      <div className="relative z-20 px-3 pb-3 pt-1 md:px-6 md:pb-5">
        <div className="mx-auto max-w-3xl">
          <Composer ref={composer} busy={busy} vehicles={vehicles} onSend={send} onStop={() => abort.current?.abort()} />
          <p className="mt-2 text-center text-[11px] text-fg-subtle">
            AutoDoc cite les notices et ne garantit aucun diagnostic. Aucun ordre de réparation n'est créé sans l'approbation d'un chef d'atelier.
          </p>
        </div>
      </div>
    </div>
  );
}
