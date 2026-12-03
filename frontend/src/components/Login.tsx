import { motion } from "framer-motion";
import { ArrowRight, KeyRound, Loader2, ShieldCheck } from "lucide-react";
import { useState } from "react";
import { useStore } from "../lib/store";
import { Logo, Orb } from "./Orb";

export function Login() {
  const { login, health } = useStore();
  const [token, setToken] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!token.trim()) return;
    setBusy(true); setError(null);
    try { await login(token.trim()); }
    catch { setError("Jeton invalide ou API injoignable."); }
    finally { setBusy(false); }
  };

  return (
    <div className="aurora relative grid min-h-full place-items-center overflow-hidden px-4 py-10">
      <div className="grid-fade pointer-events-none absolute inset-0" />
      <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6, ease: [0.16, 1, 0.3, 1] }}
        className="glass relative w-full max-w-md rounded-3xl p-8 shadow-card">
        <div className="flex justify-center"><Orb size={110} /></div>
        <div className="mt-6 flex justify-center"><Logo /></div>
        <h1 className="mt-6 text-center font-display text-2xl font-bold">Connexion à l'atelier</h1>
        <p className="mt-2 text-center text-sm text-fg-muted">Votre jeton d'accès vous a été remis par le chef d'atelier.</p>
        <form onSubmit={submit} className="mt-7 space-y-3">
          <label className="relative block">
            <KeyRound className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-fg-subtle" />
            <input type="password" autoFocus value={token} onChange={(e) => setToken(e.target.value)}
              placeholder="Jeton d'accès" aria-label="Jeton d'accès" className="input h-12 pl-10" />
          </label>
          {error && <motion.p initial={{ opacity: 0, y: -4 }} animate={{ opacity: 1, y: 0 }} className="text-sm text-bad">{error}</motion.p>}
          <button className="btn-primary h-12 w-full text-[15px]" disabled={busy || !token.trim()}>
            {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <>Se connecter <ArrowRight className="h-4 w-4" /></>}
          </button>
        </form>
        <div className="mt-6 flex items-center justify-center gap-2 text-[11px] text-fg-subtle">
          <ShieldCheck className="h-3.5 w-3.5" />
          {health ? <>API {health.status} · {health.documents} notices · {health.indexed_points} passages</> : "API injoignable"}
        </div>
      </motion.div>
    </div>
  );
}
