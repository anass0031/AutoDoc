// App state: session, conversations (kept per user in this browser), settings, toasts.
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { api, setToken } from "./api";
import type { Conversation, Health, Me, Mode } from "./types";

export interface Settings {
  theme: "dark" | "light";
  reduceMotion: boolean;
  mode: Mode;
  showTrace: boolean;
  progressiveText: boolean;
  autoRead: boolean;
  voiceRate: number;
  sendOnEnter: boolean;
}

const DEFAULT_SETTINGS: Settings = {
  theme: "dark", reduceMotion: false, mode: "agent", showTrace: true, progressiveText: true,
  autoRead: false, voiceRate: 1, sendOnEnter: true,
};

export interface Toast { id: number; kind: "ok" | "error" | "info"; text: string }

interface Store {
  me: Me | null;
  health: Health | null;
  login: (token: string) => Promise<void>;
  logout: () => void;
  settings: Settings;
  setSettings: (s: Partial<Settings>) => void;
  conversations: Conversation[];
  activeId: string | null;
  setActive: (id: string | null) => void;
  upsert: (c: Conversation) => void;
  remove: (id: string) => void;
  togglePin: (id: string) => void;
  toasts: Toast[];
  toast: (text: string, kind?: Toast["kind"]) => void;
  refreshHealth: () => void;
}

const Ctx = createContext<Store | null>(null);

function read<T>(key: string, fallback: T): T {
  try {
    const v = localStorage.getItem(key);
    return v ? (JSON.parse(v) as T) : fallback;
  } catch {
    return fallback;
  }
}
function write(key: string, value: unknown) {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* storage full or blocked */ }
}

export function StoreProvider({ children }: { children: ReactNode }) {
  const [me, setMe] = useState<Me | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [settings, setSettingsState] = useState<Settings>(() => ({ ...DEFAULT_SETTINGS, ...read("autodoc.settings", {}) }));
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActive] = useState<string | null>(null);
  const [toasts, setToasts] = useState<Toast[]>([]);
  const toastId = useRef(0);

  const toast = useCallback((text: string, kind: Toast["kind"] = "info") => {
    const id = ++toastId.current;
    setToasts((t) => [...t, { id, kind, text }]);
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), 4200);
  }, []);

  const refreshHealth = useCallback(() => { api.health().then(setHealth).catch(() => setHealth(null)); }, []);

  const login = useCallback(async (token: string) => {
    setToken(token);
    try {
      const m = await api.me();
      setMe(m);
      sessionStorage.setItem("autodoc.token", token);
      setConversations(read(`autodoc.conversations.${m.user_id}`, []));
      refreshHealth();
    } catch (e) {
      setToken(null);
      throw e;
    }
  }, [refreshHealth]);

  const logout = useCallback(() => {
    setToken(null);
    sessionStorage.removeItem("autodoc.token");
    setMe(null);
    setConversations([]);
    setActive(null);
  }, []);

  useEffect(() => {
    const t = sessionStorage.getItem("autodoc.token");
    if (t) login(t).catch(() => sessionStorage.removeItem("autodoc.token"));
    refreshHealth();
  }, [login, refreshHealth]);

  useEffect(() => { if (me) write(`autodoc.conversations.${me.user_id}`, conversations); }, [conversations, me]);

  useEffect(() => {
    write("autodoc.settings", settings);
    document.documentElement.classList.toggle("dark", settings.theme === "dark");
    document.documentElement.classList.toggle("reduce-motion", settings.reduceMotion);
  }, [settings]);

  const value = useMemo<Store>(() => ({
    me, health, login, logout, settings,
    setSettings: (s) => setSettingsState((prev) => ({ ...prev, ...s })),
    conversations, activeId, setActive,
    upsert: (c) => setConversations((cs) => {
      const rest = cs.filter((x) => x.id !== c.id);
      return [c, ...rest].sort((a, b) => b.updatedAt - a.updatedAt);
    }),
    remove: (id) => { setConversations((cs) => cs.filter((x) => x.id !== id)); setActive((a) => (a === id ? null : a)); },
    togglePin: (id) => setConversations((cs) => cs.map((c) => (c.id === id ? { ...c, pinned: !c.pinned } : c))),
    toasts, toast, refreshHealth,
  }), [me, health, login, logout, settings, conversations, activeId, toasts, toast, refreshHealth]);

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useStore(): Store {
  const s = useContext(Ctx);
  if (!s) throw new Error("useStore outside StoreProvider");
  return s;
}

export const uid = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
