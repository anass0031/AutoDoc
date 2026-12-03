// Secondary views: vehicles (MCP), approvals (human-in-the-loop), manuals, settings.
import { AnimatePresence, motion } from "framer-motion";
import clsx from "clsx";
import {
  BookOpen, Car, CheckCircle2, FileText, Gauge, History, Loader2, Menu, Monitor, Palette, Pencil, ShieldCheck,
  SlidersHorizontal, User, Volume2, XCircle,
} from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { api } from "../lib/api";
import { useStore } from "../lib/store";
import type { AgentResponse, DocumentRecord, History as Hist, RequestRow, Ticket, Vehicle } from "../lib/types";
import { MODES } from "../components/ModelSelector";
import { EmptyState, StatusPill } from "../components/Overlays";

function Page({ title, subtitle, icon, onOpenMenu, children, actions }: {
  title: string; subtitle: string; icon: ReactNode; onOpenMenu: () => void; children: ReactNode; actions?: ReactNode;
}) {
  return (
    <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35 }}
      className="relative z-10 h-full overflow-y-auto">
      <div className="mx-auto max-w-6xl px-4 py-5 md:px-8 md:py-8">
        <div className="mb-7 flex items-start gap-3">
          <button className="icon-btn md:hidden" onClick={onOpenMenu} aria-label="Ouvrir le menu"><Menu className="h-5 w-5" /></button>
          <div className="grid h-11 w-11 shrink-0 place-items-center rounded-2xl bg-ink-850 text-violet-400 hairline shadow-glow">{icon}</div>
          <div className="min-w-0 flex-1">
            <h1 className="font-display text-2xl font-bold tracking-tight">{title}</h1>
            <p className="mt-0.5 text-sm text-fg-muted">{subtitle}</p>
          </div>
          {actions}
        </div>
        {children}
      </div>
    </motion.div>
  );
}

const card = "rounded-2xl bg-ink-900/80 hairline backdrop-blur";

// ------------------------------------------------------------------ vehicles
export function VehiclesPage({ onOpenMenu, vehicles }: { onOpenMenu: () => void; vehicles: Vehicle[] }) {
  const [sel, setSel] = useState<string | null>(vehicles[0]?.equipment_id ?? null);
  const [hist, setHist] = useState<Hist | null>(null);
  const [tickets, setTickets] = useState<Ticket[] | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { if (!sel && vehicles[0]) setSel(vehicles[0].equipment_id); }, [vehicles, sel]);
  useEffect(() => {
    if (!sel) return;
    setHist(null); setTickets(null); setErr(null);
    api.history(sel).then(setHist).catch((e) => setErr(e.message));
    api.tickets(sel).then((t) => setTickets(t.tickets)).catch((e) => setErr(e.message));
  }, [sel]);
  return (
    <Page title="Véhicules" subtitle="Parc de démonstration (données fictives) — consultation via le serveur MCP" icon={<Car className="h-5 w-5" />} onOpenMenu={onOpenMenu}>
      {vehicles.length === 0 ? <EmptyState icon={<Car className="h-6 w-6" />} title="Aucun véhicule" text="Aucun véhicule n'est accessible à vos groupes." /> : (
        <div className="grid gap-5 lg:grid-cols-[300px_1fr]">
          <div className="space-y-2">
            {vehicles.map((v) => (
              <motion.button key={v.equipment_id} whileHover={{ x: 2 }} onClick={() => setSel(v.equipment_id)}
                className={clsx("glow-border flex w-full items-center gap-3 rounded-2xl p-3 text-left hairline transition-colors",
                  sel === v.equipment_id ? "bg-ink-800" : "bg-ink-900/70 hover:bg-ink-850")} data-active={sel === v.equipment_id}>
                <div className="grid h-10 w-10 place-items-center rounded-xl bg-ink-850 hairline"><Car className="h-5 w-5 text-cyan-300" /></div>
                <div className="min-w-0"><div className="font-mono text-sm font-semibold">{v.equipment_id}</div>
                  <div className="truncate text-xs text-fg-muted">{v.brand} {v.model} · {v.year}</div></div>
              </motion.button>
            ))}
          </div>
          <div className="space-y-5">
            {err && <p className="text-sm text-bad">{err}</p>}
            {hist && (
              <div className={clsx(card, "p-5")}>
                <div className="flex flex-wrap items-end justify-between gap-3">
                  <div><div className="label">Véhicule</div>
                    <div className="mt-1 font-display text-xl font-bold">{hist.vehicle.brand} {hist.vehicle.model}</div>
                    <div className="text-sm text-fg-muted">{hist.vehicle.equipment_id} · {hist.vehicle.year}</div></div>
                  <div className="flex items-center gap-2 rounded-xl bg-ink-850 px-3 py-2 hairline"><Gauge className="h-4 w-4 text-violet-400" />
                    <span className="font-mono text-sm">{hist.vehicle.mileage_km.toLocaleString("fr-FR")} km</span></div>
                </div>
                <div className="label mb-3 mt-6 flex items-center gap-2"><History className="h-3.5 w-3.5" />Historique d'entretien</div>
                <ol className="relative ml-2 space-y-4 border-l border-ink-600 pl-5">
                  {hist.interventions.map((i, k) => (
                    <motion.li key={k} initial={{ opacity: 0, x: -6 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: k * 0.05 }} className="relative">
                      <span className="absolute -left-[27px] top-1 h-3 w-3 rounded-full border-2 border-ink-900 bg-gradient-to-br from-violet-400 to-cyan-300" />
                      <div className="flex flex-wrap items-baseline gap-x-3"><span className="font-medium">{i.kind}</span>
                        <span className="font-mono text-xs text-fg-subtle">{i.date} · {i.mileage_km.toLocaleString("fr-FR")} km</span></div>
                      <p className="mt-0.5 text-sm text-fg-muted">{i.notes}</p>
                    </motion.li>
                  ))}
                </ol>
              </div>
            )}
            {!hist && !err && <div className={clsx(card, "skeleton h-64")} />}
            <div className={clsx(card, "p-5")}>
              <div className="label mb-3 flex items-center gap-2"><FileText className="h-3.5 w-3.5" />Ordres de réparation ouverts</div>
              {tickets === null ? <div className="skeleton h-12 rounded-xl" /> : tickets.length === 0 ? <p className="text-sm text-fg-subtle">Aucun ordre ouvert.</p> : (
                <ul className="space-y-2">{tickets.map((t) => (
                  <li key={t.ticket_id} className="rounded-xl bg-ink-850 p-3 hairline">
                    <div className="flex items-center gap-2"><span className="font-mono text-xs text-fg-subtle">n°{t.ticket_id}</span>
                      <span className="font-medium">{t.title}</span><span className="ml-auto text-xs text-fg-subtle">approuvé par {t.approved_by}</span></div>
                    <p className="mt-1 whitespace-pre-line text-sm text-fg-muted">{t.description}</p>
                  </li>))}</ul>
              )}
            </div>
          </div>
        </div>
      )}
    </Page>
  );
}

// ------------------------------------------------------------------ approvals
export function ApprovalsPage({ onOpenMenu, onChange }: { onOpenMenu: () => void; onChange: () => void }) {
  const { me, toast } = useStore();
  const [rows, setRows] = useState<RequestRow[] | null>(null);
  const [details, setDetails] = useState<Record<string, AgentResponse>>({});
  const [editing, setEditing] = useState<string | null>(null);
  const [form, setForm] = useState({ title: "", description: "" });
  const [busy, setBusy] = useState<string | null>(null);
  const isChef = me?.role === "chef_atelier";

  const load = () => api.approvals().then(async (r) => {
    setRows(r);
    const d: Record<string, AgentResponse> = {};
    await Promise.all(r.map(async (x) => { d[x.thread_id] = await api.getRequest(x.thread_id); }));
    setDetails(d);
  }).catch((e) => toast(e.message, "error"));
  useEffect(() => { load(); }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const act = async (id: string, kind: "approve" | "reject" | "cancel" | "edit") => {
    setBusy(id + kind);
    try {
      const d = details[id];
      if (kind === "approve") await api.approve(id, d.draft!.content_sha256);
      if (kind === "reject") await api.reject(id, "refusé depuis l'interface web");
      if (kind === "cancel") await api.cancel(id);
      if (kind === "edit") { await api.edit(id, form.title, form.description); setEditing(null); }
      toast({ approve: "Ordre de réparation créé via MCP.", reject: "Brouillon refusé.", cancel: "Demande annulée.",
              edit: "Brouillon modifié : une nouvelle approbation est nécessaire." }[kind], "ok");
      await load(); onChange();
    } catch (e) { toast((e as Error).message, "error"); } finally { setBusy(null); }
  };

  return (
    <Page title="Approbations" subtitle="Aucun ordre de réparation n'est créé sans l'approbation du contenu exact par un chef d'atelier"
      icon={<ShieldCheck className="h-5 w-5" />} onOpenMenu={onOpenMenu}>
      {rows === null ? <div className="space-y-3">{[0, 1].map((i) => <div key={i} className={clsx(card, "skeleton h-40")} />)}</div>
        : rows.length === 0 ? <EmptyState icon={<CheckCircle2 className="h-6 w-6" />} title="Tout est à jour" text="Aucun brouillon d'ordre de réparation n'attend d'approbation." />
        : (
        <div className="space-y-4">
          <AnimatePresence>
            {rows.map((r) => {
              const d = details[r.thread_id];
              const draft = d?.draft;
              return (
                <motion.div key={r.thread_id} layout initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, scale: 0.98 }}
                  className={clsx(card, "glow-border p-5")}>
                  <div className="flex flex-wrap items-center gap-2">
                    <StatusPill status={r.status} />
                    <span className="font-mono text-xs text-fg-subtle">{r.equipment_id}</span>
                    <span className="text-xs text-fg-subtle">· demandé par {r.requester} · {new Date(r.created_at).toLocaleString("fr-FR")}</span>
                  </div>
                  {!draft ? <div className="skeleton mt-4 h-20 rounded-xl" /> : editing === r.thread_id ? (
                    <div className="mt-4 space-y-3">
                      <input className="input" value={form.title} onChange={(e) => setForm({ ...form, title: e.target.value })} aria-label="Titre" />
                      <textarea className="input min-h-32" value={form.description} onChange={(e) => setForm({ ...form, description: e.target.value })} aria-label="Description" />
                      <div className="flex gap-2"><button className="btn-primary" onClick={() => act(r.thread_id, "edit")}>Enregistrer (nouvelle approbation requise)</button>
                        <button className="btn-ghost" onClick={() => setEditing(null)}>Annuler</button></div>
                    </div>
                  ) : (
                    <>
                      <h3 className="mt-3 font-display text-lg font-semibold">{draft.title}</h3>
                      <p className="mt-2 whitespace-pre-line text-sm leading-6 text-fg-muted">{draft.description}</p>
                      {d.question && <p className="mt-3 text-xs text-fg-subtle">Question d'origine : « {d.question} »</p>}
                      <div className="mt-4 flex flex-wrap items-center gap-2">
                        {isChef && <button className="btn-primary" disabled={!!busy} onClick={() => act(r.thread_id, "approve")}>
                          {busy === r.thread_id + "approve" ? <Loader2 className="h-4 w-4 animate-spin" /> : <ShieldCheck className="h-4 w-4" />}Approuver ce contenu exact</button>}
                        {isChef && <button className="btn-soft" disabled={!!busy} onClick={() => act(r.thread_id, "reject")}><XCircle className="h-4 w-4" />Refuser</button>}
                        <button className="btn-ghost" disabled={!!busy} onClick={() => { setForm({ title: draft.title, description: draft.description }); setEditing(r.thread_id); }}>
                          <Pencil className="h-4 w-4" />Modifier</button>
                        <button className="btn-ghost" disabled={!!busy} onClick={() => act(r.thread_id, "cancel")}>Annuler la demande</button>
                        <span className="ml-auto font-mono text-[11px] text-fg-subtle">rév. {draft.revision} · empreinte {draft.content_sha256.slice(0, 12)} · expire {new Date(draft.expires_at).toLocaleTimeString("fr-FR")}</span>
                      </div>
                    </>
                  )}
                </motion.div>
              );
            })}
          </AnimatePresence>
        </div>
      )}
    </Page>
  );
}

// ------------------------------------------------------------------ manuals
export function DocumentsPage({ onOpenMenu }: { onOpenMenu: () => void }) {
  const [docs, setDocs] = useState<DocumentRecord[] | null>(null);
  const { toast } = useStore();
  useEffect(() => { api.documents().then(setDocs).catch((e) => toast(e.message, "error")); }, [toast]);
  const total = (k: keyof DocumentRecord) => (docs ?? []).reduce((s, d) => s + (Number(d[k]) || 0), 0);
  return (
    <Page title="Notices" subtitle="Notices officielles indexées accessibles à vos groupes" icon={<BookOpen className="h-5 w-5" />} onOpenMenu={onOpenMenu}>
      <div className="mb-6 grid grid-cols-2 gap-3 md:grid-cols-4">
        {[["Notices", docs?.length ?? "–"], ["Pages", total("page_count") || "–"], ["Passages", total("chunk_count") || "–"], ["Figures", total("figure_count") || "–"]].map(([k, v], i) => (
          <motion.div key={String(k)} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: i * 0.05 }} className={clsx(card, "p-4")}>
            <div className="label">{k}</div><div className="mt-1 font-display text-2xl font-bold">{typeof v === "number" ? v.toLocaleString("fr-FR") : v}</div>
          </motion.div>
        ))}
      </div>
      {docs === null ? <div className={clsx(card, "skeleton h-72")} /> : (
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {docs.map((d, i) => (
            <motion.div key={d.document_id} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.03 * i }}
              whileHover={{ y: -3 }} className={clsx(card, "glow-border p-4")}>
              <div className="flex items-start justify-between gap-2">
                <span className={clsx("rounded-md px-2 py-0.5 text-[11px] font-semibold", d.vehicle_brand === "Renault" ? "bg-yellow-400/15 text-yellow-300" : "bg-sky-400/15 text-sky-300")}>{d.vehicle_brand}</span>
                <span className="rounded-md bg-ink-850 px-2 py-0.5 text-[11px] text-fg-subtle hairline">{d.equipment_type === "utilitaire" ? "Utilitaire" : "Particulier"}</span>
              </div>
              <div className="mt-3 font-display text-base font-semibold">{d.vehicle_model}</div>
              <div className="mt-0.5 line-clamp-2 text-xs text-fg-muted">{d.document_name}</div>
              <div className="mt-4 grid grid-cols-3 gap-2 text-center">
                {[["pages", d.page_count], ["passages", d.chunk_count], ["figures", d.figure_count]].map(([k, v]) => (
                  <div key={String(k)} className="rounded-lg bg-ink-850 py-1.5 hairline"><div className="font-mono text-sm">{v ?? "–"}</div><div className="text-[10px] text-fg-subtle">{k}</div></div>
                ))}
              </div>
            </motion.div>
          ))}
        </div>
      )}
    </Page>
  );
}

// ------------------------------------------------------------------ settings
export function SettingsPage({ onOpenMenu }: { onOpenMenu: () => void }) {
  const { settings, setSettings, me, health, logout, conversations, remove, toast } = useStore();
  const tabs = [
    { id: "general", label: "Général", icon: SlidersHorizontal }, { id: "appearance", label: "Apparence", icon: Palette },
    { id: "assistant", label: "Assistant", icon: Monitor }, { id: "voice", label: "Voix", icon: Volume2 }, { id: "account", label: "Compte", icon: User },
  ] as const;
  const [tab, setTab] = useState<(typeof tabs)[number]["id"]>("general");
  return (
    <Page title="Paramètres" subtitle="Préférences de l'interface (enregistrées dans ce navigateur)" icon={<SlidersHorizontal className="h-5 w-5" />} onOpenMenu={onOpenMenu}>
      <div className="grid gap-6 md:grid-cols-[210px_1fr]">
        <div className="flex gap-1 overflow-x-auto md:flex-col">
          {tabs.map((t) => (
            <button key={t.id} onClick={() => setTab(t.id)} className={clsx("relative flex items-center gap-2.5 rounded-xl px-3 py-2.5 text-sm",
              tab === t.id ? "text-fg" : "text-fg-muted hover:text-fg")}>
              {tab === t.id && <motion.span layoutId="settings-tab" className="absolute inset-0 rounded-xl bg-ink-800 hairline" />}
              <t.icon className="relative h-4 w-4" /><span className="relative">{t.label}</span>
            </button>
          ))}
        </div>
        <AnimatePresence mode="wait">
          <motion.div key={tab} initial={{ opacity: 0, x: 8 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: -8 }} transition={{ duration: 0.2 }}
            className={clsx(card, "divide-y divide-ink-700/60 p-1")}>
            {tab === "general" && <>
              <Row title="Envoyer avec Entrée" desc="Sinon Ctrl+Entrée.">
                <Switch on={settings.sendOnEnter} onChange={(v) => setSettings({ sendOnEnter: v })} /></Row>
              <Row title="Serveur" desc={`API ${health?.version ?? "?"} · Qdrant ${health?.qdrant_mode ?? "?"} · ${health?.documents ?? "?"} notices`}>
                <span className={clsx("text-xs font-medium", health?.status === "ok" ? "text-ok" : "text-warn")}>{health?.status ?? "injoignable"}</span></Row>
              <Row title="Historique local" desc={`${conversations.length} conversation(s) enregistrée(s) dans ce navigateur.`}>
                <button className="btn-soft" onClick={() => { conversations.forEach((c) => remove(c.id)); toast("Historique effacé.", "ok"); }}>Effacer</button></Row>
            </>}
            {tab === "appearance" && <>
              <Row title="Thème" desc="Sombre ou clair.">
                <div className="flex rounded-xl bg-ink-850 p-1 hairline">{(["dark", "light"] as const).map((t) => (
                  <button key={t} onClick={() => setSettings({ theme: t })} className={clsx("rounded-lg px-3 py-1.5 text-sm", settings.theme === t ? "bg-ink-700 text-fg" : "text-fg-muted")}>
                    {t === "dark" ? "Sombre" : "Clair"}</button>))}</div></Row>
              <Row title="Réduire les animations" desc="Désactive les animations (respecte aussi le réglage du système).">
                <Switch on={settings.reduceMotion} onChange={(v) => setSettings({ reduceMotion: v })} /></Row>
              <Row title="Affichage progressif des réponses" desc="Les réponses apparaissent progressivement à l'écran.">
                <Switch on={settings.progressiveText} onChange={(v) => setSettings({ progressiveText: v })} /></Row>
            </>}
            {tab === "assistant" && <>
              <Row title="Pipeline par défaut" desc={MODES[settings.mode].desc}>
                <select className="input w-auto" value={settings.mode} onChange={(e) => setSettings({ mode: e.target.value as typeof settings.mode })}>
                  {Object.entries(MODES).map(([k, v]) => <option key={k} value={k}>{v.name}</option>)}</select></Row>
              <Row title="Afficher les étapes de l'agent" desc="Trace LangGraph, appels modèle et MCP sous chaque réponse.">
                <Switch on={settings.showTrace} onChange={(v) => setSettings({ showTrace: v })} /></Row>
            </>}
            {tab === "voice" && <>
              <Row title="Lecture automatique" desc="Lit chaque réponse à voix haute (synthèse vocale du navigateur).">
                <Switch on={settings.autoRead} onChange={(v) => setSettings({ autoRead: v })} /></Row>
              <Row title="Vitesse de lecture" desc={`${settings.voiceRate.toFixed(1)}×`}>
                <input type="range" min={0.7} max={1.5} step={0.1} value={settings.voiceRate} aria-label="Vitesse de lecture"
                  onChange={(e) => setSettings({ voiceRate: Number(e.target.value) })} className="w-40 accent-violet-500" /></Row>
              <Row title="Dictée" desc="Reconnaissance vocale du navigateur, en français (Chrome / Edge).">
                <span className="text-xs text-fg-subtle">{"webkitSpeechRecognition" in window || "SpeechRecognition" in window ? "disponible" : "non prise en charge"}</span></Row>
            </>}
            {tab === "account" && <>
              <Row title={me?.display_name ?? ""} desc={`${me?.role === "chef_atelier" ? "Chef d'atelier" : "Mécanicien"} · groupes ${me?.groups.join(", ")}`}>
                <button className="btn-soft" onClick={logout}>Se déconnecter</button></Row>
              <Row title="Droits" desc={me?.role === "chef_atelier" ? "Toutes les notices de vos groupes, approbation des ordres de réparation, gestion des notices."
                : "Notices de votre famille de véhicules, questions, photos, historique, préparation d'ordres de réparation."}><span /></Row>
            </>}
          </motion.div>
        </AnimatePresence>
      </div>
    </Page>
  );
}

function Row({ title, desc, children }: { title: string; desc: string; children: ReactNode }) {
  return <div className="flex items-center justify-between gap-4 px-4 py-4">
    <div className="min-w-0"><div className="text-sm font-medium">{title}</div><div className="mt-0.5 text-xs text-fg-muted">{desc}</div></div>
    <div className="shrink-0">{children}</div></div>;
}

function Switch({ on, onChange }: { on: boolean; onChange: (v: boolean) => void }) {
  return (
    <button role="switch" aria-checked={on} onClick={() => onChange(!on)}
      className={clsx("relative h-6 w-11 rounded-full transition-colors", on ? "bg-brand" : "bg-ink-700")}>
      <motion.span layout transition={{ type: "spring", stiffness: 600, damping: 34 }}
        className={clsx("absolute top-0.5 h-5 w-5 rounded-full bg-white shadow", on ? "right-0.5" : "left-0.5")} />
    </button>
  );
}
