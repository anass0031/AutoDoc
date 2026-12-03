import { AnimatePresence, motion } from "framer-motion";
import clsx from "clsx";
import {
  BookOpen, Car, CheckCircle2, ChevronsLeft, ChevronsRight, LogOut, MessageSquare, Moon, Pin, PinOff,
  Plus, Search, Settings, Sun, Trash2,
} from "lucide-react";
import { useMemo, useState } from "react";
import { useStore } from "../lib/store";
import type { Conversation } from "../lib/types";
import { Logo } from "./Orb";

export type View = "chat" | "vehicles" | "approvals" | "documents" | "settings";

function groupByDate(cs: Conversation[]) {
  const now = new Date();
  const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const day = 86400000;
  const groups: [string, Conversation[]][] = [["Aujourd'hui", []], ["Hier", []], ["7 derniers jours", []], ["Plus ancien", []]];
  for (const c of cs) {
    const t = c.updatedAt;
    const i = t >= startToday ? 0 : t >= startToday - day ? 1 : t >= startToday - 7 * day ? 2 : 3;
    groups[i][1].push(c);
  }
  return groups.filter(([, l]) => l.length);
}

export function Sidebar({ view, setView, collapsed, setCollapsed, pending, onNavigate }: {
  view: View; setView: (v: View) => void; collapsed: boolean; setCollapsed: (b: boolean) => void;
  pending: number; onNavigate?: () => void;
}) {
  const { me, conversations, activeId, setActive, remove, togglePin, settings, setSettings, logout } = useStore();
  const [q, setQ] = useState("");
  const filtered = useMemo(() => {
    const s = q.trim().toLowerCase();
    return s ? conversations.filter((c) => c.title.toLowerCase().includes(s) ||
      c.messages.some((m) => m.text?.toLowerCase().includes(s))) : conversations;
  }, [q, conversations]);
  const pinned = filtered.filter((c) => c.pinned);
  const groups = groupByDate(filtered.filter((c) => !c.pinned));
  const isChef = me?.role === "chef_atelier";

  const nav: { id: View; label: string; icon: typeof Car; badge?: number }[] = [
    { id: "vehicles", label: "Véhicules", icon: Car },
    { id: "approvals", label: "Approbations", icon: CheckCircle2, badge: pending },
    { id: "documents", label: "Notices", icon: BookOpen },
    { id: "settings", label: "Paramètres", icon: Settings },
  ];
  const go = (v: View) => { setView(v); onNavigate?.(); };

  return (
    <motion.aside
      animate={{ width: collapsed ? 76 : 292 }} transition={{ type: "spring", stiffness: 320, damping: 34 }}
      className="relative z-30 flex h-full shrink-0 flex-col bg-ink-900/80 backdrop-blur-xl hairline-r"
      aria-label="Navigation"
    >
      <div className={clsx("flex items-center pt-4 pb-3", collapsed ? "justify-center px-2" : "justify-between px-4")}>
        <Logo compact={collapsed} />
        {!collapsed && (
          <button className="icon-btn hidden md:inline-flex" onClick={() => setCollapsed(true)} aria-label="Réduire le menu">
            <ChevronsLeft className="h-4 w-4" />
          </button>
        )}
      </div>

      <div className={clsx("space-y-2.5", collapsed ? "px-3" : "px-4")}>
        <button onClick={() => { setActive(null); go("chat"); }}
          className={clsx("btn-primary w-full", collapsed && "px-0")} title="Nouvelle conversation (Ctrl+Shift+O)">
          <Plus className="h-4 w-4" />{!collapsed && "Nouvelle conversation"}
        </button>
        {!collapsed ? (
          <label className="relative block">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-fg-subtle" />
            <input id="conv-search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Rechercher…"
              className="input pl-9 pr-12" aria-label="Rechercher dans les conversations" />
            <kbd className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 rounded-md bg-ink-800 px-1.5 py-0.5 font-mono text-[10px] text-fg-subtle hairline">Ctrl K</kbd>
          </label>
        ) : (
          <button className="icon-btn w-full" onClick={() => setCollapsed(false)} aria-label="Rechercher"><Search className="h-4 w-4" /></button>
        )}
      </div>

      <nav className={clsx("mt-4 space-y-0.5", collapsed ? "px-3" : "px-3")}>
        <NavItem active={view === "chat"} collapsed={collapsed} icon={MessageSquare} label="Assistant" onClick={() => go("chat")} />
        {nav.map((n) => (n.id === "approvals" && !isChef && !n.badge) ? null : (
          <NavItem key={n.id} active={view === n.id} collapsed={collapsed} icon={n.icon} label={n.label}
                   badge={n.badge} onClick={() => go(n.id)} />
        ))}
      </nav>

      <div className={clsx("mt-4 min-h-0 flex-1 overflow-y-auto pb-3", collapsed ? "px-2" : "px-3")}>
        {!collapsed && (
          <>
            {pinned.length > 0 && <ConvGroup title="Épinglées" items={pinned} {...{ activeId, setActive, remove, togglePin, go }} />}
            {groups.map(([title, items]) => (
              <ConvGroup key={title} title={title} items={items} {...{ activeId, setActive, remove, togglePin, go }} />
            ))}
            {filtered.length === 0 && (
              <p className="px-3 py-6 text-center text-xs text-fg-subtle">
                {q ? "Aucune conversation trouvée." : "Vos conversations apparaîtront ici."}
              </p>
            )}
          </>
        )}
      </div>

      <div className={clsx("hairline-t p-3", collapsed && "flex flex-col items-center gap-2")}>
        {collapsed && (
          <button className="icon-btn hidden md:inline-flex" onClick={() => setCollapsed(false)} aria-label="Déplier le menu">
            <ChevronsRight className="h-4 w-4" />
          </button>
        )}
        <div className={clsx("flex items-center gap-3 rounded-2xl", !collapsed && "bg-ink-850 p-2.5 hairline")}>
          <div className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-brand text-sm font-semibold text-white">
            {(me?.display_name ?? "?").split(/\s+/).map((w) => w[0]).slice(0, 2).join("").toUpperCase()}
          </div>
          {!collapsed && (
            <>
              <div className="min-w-0 flex-1 leading-tight">
                <div className="truncate text-sm font-semibold">{me?.display_name}</div>
                <div className="truncate text-[11px] text-fg-subtle">
                  {me?.role === "chef_atelier" ? "Chef d'atelier" : "Mécanicien"} · {me?.groups.join(", ").toUpperCase()}
                </div>
              </div>
              <button className="icon-btn h-8 w-8" aria-label="Changer de thème"
                onClick={() => setSettings({ theme: settings.theme === "dark" ? "light" : "dark" })}>
                {settings.theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
              </button>
              <button className="icon-btn h-8 w-8" onClick={logout} aria-label="Se déconnecter"><LogOut className="h-4 w-4" /></button>
            </>
          )}
        </div>
      </div>
    </motion.aside>
  );
}

function NavItem({ active, collapsed, icon: Icon, label, onClick, badge }: {
  active: boolean; collapsed: boolean; icon: typeof Car; label: string; onClick: () => void; badge?: number;
}) {
  return (
    <button onClick={onClick} title={collapsed ? label : undefined} aria-current={active ? "page" : undefined}
      className={clsx("group relative flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-sm transition-colors",
        collapsed && "justify-center px-0",
        active ? "text-fg" : "text-fg-muted hover:bg-ink-800 hover:text-fg")}>
      {active && <motion.span layoutId="nav-active" className="absolute inset-0 rounded-xl bg-ink-800 hairline"
                              transition={{ type: "spring", stiffness: 420, damping: 36 }} />}
      <Icon className={clsx("relative h-[18px] w-[18px]", active && "text-violet-400")} />
      {!collapsed && <span className="relative flex-1 text-left">{label}</span>}
      {!!badge && (
        <span className={clsx("relative grid min-w-5 place-items-center rounded-full bg-violet-500 px-1.5 text-[10px] font-semibold text-white",
          collapsed && "absolute right-2 top-1.5 h-4 min-w-4")}>{badge}</span>
      )}
    </button>
  );
}

function ConvGroup({ title, items, activeId, setActive, remove, togglePin, go }: {
  title: string; items: Conversation[]; activeId: string | null; setActive: (id: string) => void;
  remove: (id: string) => void; togglePin: (id: string) => void; go: (v: View) => void;
}) {
  return (
    <div className="mb-3">
      <div className="label px-3 pb-1.5 pt-2">{title}</div>
      <AnimatePresence initial={false}>
        {items.map((c) => (
          <motion.div key={c.id} layout initial={{ opacity: 0, x: -8 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, height: 0 }}
            className={clsx("group relative flex items-center rounded-xl", c.id === activeId ? "bg-ink-800" : "hover:bg-ink-800/60")}>
            <button className="flex min-w-0 flex-1 items-center gap-2.5 px-3 py-2 text-left" onClick={() => { setActive(c.id); go("chat"); }}>
              <MessageSquare className="h-4 w-4 shrink-0 text-fg-subtle" />
              <span className={clsx("truncate text-[13px]", c.id === activeId ? "text-fg" : "text-fg-muted")}>{c.title}</span>
            </button>
            <div className="absolute right-1 hidden items-center gap-0.5 rounded-lg bg-ink-800 group-hover:flex group-focus-within:flex">
              <button className="icon-btn h-7 w-7" onClick={() => togglePin(c.id)} aria-label={c.pinned ? "Désépingler" : "Épingler"}>
                {c.pinned ? <PinOff className="h-3.5 w-3.5" /> : <Pin className="h-3.5 w-3.5" />}
              </button>
              <button className="icon-btn h-7 w-7 hover:text-bad" onClick={() => remove(c.id)} aria-label="Supprimer">
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          </motion.div>
        ))}
      </AnimatePresence>
    </div>
  );
}
