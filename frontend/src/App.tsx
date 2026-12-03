import { AnimatePresence, motion } from "framer-motion";
import { useCallback, useEffect, useState } from "react";
import { ChatView } from "./components/ChatView";
import { Login } from "./components/Login";
import { Toasts } from "./components/Overlays";
import { Sidebar, type View } from "./components/Sidebar";
import { api } from "./lib/api";
import { useStore } from "./lib/store";
import type { Vehicle } from "./lib/types";
import { ApprovalsPage, DocumentsPage, SettingsPage, VehiclesPage } from "./pages/Pages";

export default function App() {
  const { me } = useStore();
  return (
    <>
      <AnimatePresence mode="wait">
        {me ? <motion.div key="app" className="h-full" initial={{ opacity: 0 }} animate={{ opacity: 1 }}><Shell /></motion.div>
            : <motion.div key="login" className="h-full" exit={{ opacity: 0 }}><Login /></motion.div>}
      </AnimatePresence>
      <Toasts />
    </>
  );
}

function Shell() {
  const { me } = useStore();
  const [view, setView] = useState<View>("chat");
  const [collapsed, setCollapsed] = useState(false);
  const [drawer, setDrawer] = useState(false);
  const [pending, setPending] = useState(0);
  const [vehicles, setVehicles] = useState<Vehicle[]>([]);

  const refreshPending = useCallback(() => { api.approvals().then((r) => setPending(r.length)).catch(() => setPending(0)); }, []);
  useEffect(() => {
    refreshPending();
    api.vehicles().then(setVehicles).catch(() => setVehicles([]));
    const t = setInterval(refreshPending, 30000);
    return () => clearInterval(t);
  }, [refreshPending, me]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault(); setCollapsed(false); setTimeout(() => document.getElementById("conv-search")?.focus(), 50);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const openMenu = () => setDrawer(true);
  const content = {
    chat: <ChatView onOpenMenu={openMenu} pending={pending} openApprovals={() => setView("approvals")} vehicles={vehicles} />,
    vehicles: <VehiclesPage onOpenMenu={openMenu} vehicles={vehicles} />,
    approvals: <ApprovalsPage onOpenMenu={openMenu} onChange={refreshPending} />,
    documents: <DocumentsPage onOpenMenu={openMenu} />,
    settings: <SettingsPage onOpenMenu={openMenu} />,
  }[view];

  return (
    <div className="aurora relative flex h-full overflow-hidden">
      <div className="grid-fade pointer-events-none absolute inset-0" />
      {/* desktop sidebar */}
      <div className="hidden md:flex">
        <Sidebar view={view} setView={setView} collapsed={collapsed} setCollapsed={setCollapsed} pending={pending} />
      </div>
      {/* mobile drawer */}
      <AnimatePresence>
        {drawer && (
          <motion.div className="fixed inset-0 z-50 md:hidden" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <div className="absolute inset-0 bg-black/60 backdrop-blur-sm" onClick={() => setDrawer(false)} />
            <motion.div className="absolute inset-y-0 left-0 flex" initial={{ x: -300 }} animate={{ x: 0 }} exit={{ x: -300 }}
              transition={{ type: "spring", stiffness: 360, damping: 36 }}>
              <Sidebar view={view} setView={setView} collapsed={false} setCollapsed={() => setDrawer(false)} pending={pending}
                onNavigate={() => setDrawer(false)} />
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
      <main className="relative z-10 flex min-w-0 flex-1 flex-col">
        <AnimatePresence mode="wait">
          <motion.div key={view} className="h-full" initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }} transition={{ duration: 0.22 }}>
            {content}
          </motion.div>
        </AnimatePresence>
      </main>
    </div>
  );
}
