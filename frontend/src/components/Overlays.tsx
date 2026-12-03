// Toasts, modal and small shared UI pieces.
import { AnimatePresence, motion } from "framer-motion";
import { CheckCircle2, Info, X, XCircle } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { api } from "../lib/api";
import { useStore } from "../lib/store";
import clsx from "clsx";

export function Toasts() {
  const { toasts } = useStore();
  return (
    <div className="pointer-events-none fixed bottom-5 right-5 z-[80] flex w-[min(380px,calc(100vw-2.5rem))] flex-col gap-2" aria-live="polite">
      <AnimatePresence>
        {toasts.map((t) => (
          <motion.div key={t.id} layout
            initial={{ opacity: 0, y: 16, scale: 0.96 }} animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, x: 40, transition: { duration: 0.2 } }}
            className="glass pointer-events-auto flex items-start gap-3 rounded-2xl px-4 py-3 shadow-card">
            {t.kind === "ok" ? <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-ok" />
              : t.kind === "error" ? <XCircle className="mt-0.5 h-5 w-5 shrink-0 text-bad" />
              : <Info className="mt-0.5 h-5 w-5 shrink-0 text-cyan-400" />}
            <p className="text-sm text-fg">{t.text}</p>
          </motion.div>
        ))}
      </AnimatePresence>
    </div>
  );
}

export function Modal({ open, onClose, title, children, wide = false }: {
  open: boolean; onClose: () => void; title: string; children: ReactNode; wide?: boolean;
}) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);
  return (
    <AnimatePresence>
      {open && (
        <motion.div className="fixed inset-0 z-[70] grid place-items-center p-4"
          initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
          <div className="absolute inset-0 bg-black/60 backdrop-blur-sm" onClick={onClose} />
          <motion.div role="dialog" aria-modal="true" aria-label={title}
            initial={{ opacity: 0, scale: 0.94, y: 10 }} animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.96, y: 6 }} transition={{ type: "spring", stiffness: 380, damping: 32 }}
            className={clsx("relative max-h-[88vh] w-full overflow-hidden rounded-3xl bg-ink-900 hairline shadow-card",
                            wide ? "max-w-4xl" : "max-w-lg")}>
            <div className="flex items-center justify-between px-5 py-4 hairline-b">
              <h2 className="font-display text-base font-semibold">{title}</h2>
              <button className="icon-btn" onClick={onClose} aria-label="Fermer"><X className="h-4 w-4" /></button>
            </div>
            <div className="max-h-[calc(88vh-64px)] overflow-y-auto p-5">{children}</div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

/** Image served by the API behind authentication (page renders, figures). */
export function AuthImage({ path, alt, className }: { path: string; alt: string; className?: string }) {
  const [url, setUrl] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let revoked: string | null = null;
    let live = true;
    api.blobUrl(path).then((u) => { if (live) { setUrl(u); revoked = u; } }).catch(() => live && setFailed(true));
    return () => { live = false; if (revoked) URL.revokeObjectURL(revoked); };
  }, [path]);
  if (failed) return <div className={clsx("grid place-items-center text-xs text-fg-subtle", className)}>indisponible</div>;
  if (!url) return <div className={clsx("skeleton", className)} />;
  return <img src={url} alt={alt} className={className} loading="lazy" />;
}

export function StatusPill({ status }: { status: string }) {
  const map: Record<string, [string, string]> = {
    answered: ["Réponse sourcée", "bg-ok/15 text-ok"],
    no_source: ["Aucune source", "bg-warn/15 text-warn"],
    insufficient_evidence: ["Sources insuffisantes", "bg-warn/15 text-warn"],
    needs_clarification: ["Précision nécessaire", "bg-cyan-400/15 text-cyan-300"],
    pending_approval: ["En attente d'approbation", "bg-violet-500/15 text-violet-400"],
    ticket_created: ["Ordre de réparation créé", "bg-ok/15 text-ok"],
    rejected: ["Refusé", "bg-bad/15 text-bad"],
    cancelled: ["Annulé", "bg-ink-700 text-fg-muted"],
    expired: ["Expiré", "bg-ink-700 text-fg-muted"],
    error: ["Erreur", "bg-bad/15 text-bad"],
    running: ["En cours", "bg-cyan-400/15 text-cyan-300"],
  };
  const [label, cls] = map[status] ?? [status, "bg-ink-700 text-fg-muted"];
  return <span className={clsx("inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium", cls)}>
    <span className="h-1.5 w-1.5 rounded-full bg-current" />{label}
  </span>;
}

export function EmptyState({ icon, title, text }: { icon: ReactNode; title: string; text: string }) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 py-16 text-center">
      <div className="grid h-14 w-14 place-items-center rounded-2xl bg-ink-850 hairline text-violet-400 shadow-glow">{icon}</div>
      <h3 className="font-display text-base font-semibold">{title}</h3>
      <p className="max-w-sm text-sm text-fg-muted">{text}</p>
    </div>
  );
}
