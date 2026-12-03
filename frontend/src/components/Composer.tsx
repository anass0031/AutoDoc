// Floating message composer: multiline input, photo (button / drag & drop / paste), voice dictation with
// live waveform, vehicle + repair-order options (agent mode), send / stop.
import { AnimatePresence, motion } from "framer-motion";
import clsx from "clsx";
import { ArrowUp, Car, ImagePlus, Mic, Paperclip, Square, Wrench, X } from "lucide-react";
import { forwardRef, useCallback, useEffect, useImperativeHandle, useRef, useState } from "react";
import { useStore } from "../lib/store";
import type { Vehicle } from "../lib/types";

export interface ComposerHandle { focus: () => void; setText: (t: string) => void; pickImage: () => void }

interface Props {
  busy: boolean;
  vehicles: Vehicle[];
  onSend: (p: { text: string; image: File | null; plate: string | null; ticket: boolean }) => void;
  onStop: () => void;
}

const ACCEPT = ["image/jpeg", "image/png", "image/webp"];

export const Composer = forwardRef<ComposerHandle, Props>(function Composer({ busy, vehicles, onSend, onStop }, ref) {
  const { settings, toast } = useStore();
  const [text, setText] = useState("");
  const [image, setImage] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [plate, setPlate] = useState<string>("");
  const [ticket, setTicket] = useState(false);
  const [drag, setDrag] = useState(false);
  const [focused, setFocused] = useState(false);
  const ta = useRef<HTMLTextAreaElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const agent = settings.mode === "agent";
  const imageAllowed = settings.mode !== "text";

  useImperativeHandle(ref, () => ({
    focus: () => ta.current?.focus(),
    setText: (t) => { setText(t); setTimeout(() => ta.current?.focus(), 0); },
    pickImage: () => fileInput.current?.click(),
  }));

  useEffect(() => {
    if (!ta.current) return;
    ta.current.style.height = "0px";
    ta.current.style.height = Math.min(ta.current.scrollHeight, 200) + "px";
  }, [text]);

  const attach = useCallback((f: File | null | undefined) => {
    if (!f) return;
    if (!ACCEPT.includes(f.type)) { toast("Format non pris en charge : JPEG, PNG ou WebP.", "error"); return; }
    if (f.size > 8 * 1024 * 1024) { toast("Photo trop lourde (8 Mo maximum).", "error"); return; }
    if (!imageAllowed) { toast("Le mode « RAG texte » n'accepte pas de photo.", "info"); return; }
    setImage(f);
    setPreview((old) => { if (old) URL.revokeObjectURL(old); return URL.createObjectURL(f); });
  }, [imageAllowed, toast]);

  const clearImage = () => { setImage(null); setPreview((old) => { if (old) URL.revokeObjectURL(old); return null; }); };

  const send = () => {
    const t = text.trim() || (image ? "Que signifie ce voyant ?" : "");
    if (!t || busy) return;
    onSend({ text: t, image, plate: agent && plate ? plate : null, ticket: agent && !!plate && ticket });
    setText("");
    clearImage();
  };

  const voice = useVoice((t) => setText((x) => (x ? x + " " : "") + t));

  return (
    <div
      onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e) => { e.preventDefault(); setDrag(false); attach(e.dataTransfer.files?.[0]); }}
      className={clsx("glow-border relative rounded-3xl bg-ink-900/85 shadow-card backdrop-blur-xl hairline transition-shadow",
                      focused && "shadow-glow")}
      data-active={focused || drag}
    >
      <AnimatePresence>
        {drag && (
          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
            className="absolute inset-0 z-10 grid place-items-center rounded-3xl bg-violet-500/10 text-sm font-medium text-violet-300 backdrop-blur-sm">
            Déposez la photo du tableau de bord
          </motion.div>
        )}
      </AnimatePresence>

      <AnimatePresence>
        {preview && (
          <motion.div initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: "auto" }} exit={{ opacity: 0, height: 0 }}
            className="px-4 pt-4">
            <div className="relative inline-block">
              <img src={preview} alt="Photo jointe" className="h-20 w-28 rounded-xl object-cover hairline" />
              <button onClick={clearImage} aria-label="Retirer la photo"
                className="absolute -right-2 -top-2 grid h-6 w-6 place-items-center rounded-full bg-ink-700 text-fg hover:bg-bad">
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      <div className="flex items-end gap-2 px-3 pb-2 pt-3">
        <button className="icon-btn" onClick={() => fileInput.current?.click()} disabled={!imageAllowed}
          aria-label="Joindre une photo" title="Joindre une photo">
          <Paperclip className="h-[18px] w-[18px]" />
        </button>
        <input ref={fileInput} type="file" accept={ACCEPT.join(",")} hidden onChange={(e) => { attach(e.target.files?.[0]); e.target.value = ""; }} />
        <textarea
          ref={ta} value={text} rows={1} onChange={(e) => setText(e.target.value)}
          onFocus={() => setFocused(true)} onBlur={() => setFocused(false)}
          onPaste={(e) => { const f = [...e.clipboardData.files][0]; if (f) { e.preventDefault(); attach(f); } }}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && settings.sendOnEnter) { e.preventDefault(); send(); }
            if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); send(); }
          }}
          placeholder={voice.listening ? "Je vous écoute…" : "Posez votre question, ou joignez la photo d'un voyant…"}
          aria-label="Votre message"
          className="max-h-[200px] min-h-[28px] flex-1 resize-none bg-transparent py-1.5 text-[15px] leading-6 text-fg outline-none placeholder:text-fg-subtle"
        />
        {voice.supported && (
          <button onClick={voice.listening ? voice.stop : voice.start} aria-pressed={voice.listening}
            aria-label={voice.listening ? "Arrêter la dictée" : "Dicter"}
            className={clsx("icon-btn relative", voice.listening && "bg-cyan-400/15 text-cyan-300")}>
            {voice.listening && <span className="absolute inset-0 rounded-xl border border-cyan-400/60 animate-pulse-ring" />}
            <Mic className="h-[18px] w-[18px]" />
          </button>
        )}
        {busy ? (
          <button onClick={onStop} aria-label="Arrêter la génération"
            className="grid h-10 w-10 place-items-center rounded-xl bg-ink-700 text-fg transition hover:bg-bad/80 active:scale-95">
            <Square className="h-4 w-4 fill-current" />
          </button>
        ) : (
          <motion.button whileTap={{ scale: 0.92 }} onClick={send} disabled={!text.trim() && !image}
            aria-label="Envoyer" className="grid h-10 w-10 place-items-center rounded-xl bg-brand text-white shadow-glow transition disabled:opacity-40 disabled:shadow-none">
            <ArrowUp className="h-[18px] w-[18px]" />
          </motion.button>
        )}
      </div>

      <AnimatePresence>
        {voice.listening && (
          <motion.div initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: 36 }} exit={{ opacity: 0, height: 0 }}
            className="mx-4 mb-2 flex items-center gap-3 overflow-hidden">
            <span className="text-xs font-medium text-cyan-300">Écoute…</span>
            <Waveform levels={voice.levels} />
            <span className="ml-auto truncate text-xs text-fg-subtle">{voice.interim}</span>
          </motion.div>
        )}
      </AnimatePresence>

      <div className="flex flex-wrap items-center gap-2 px-3 pb-3 hairline-t pt-2.5">
        <button className="chip" onClick={() => fileInput.current?.click()} disabled={!imageAllowed}>
          <ImagePlus className="h-3.5 w-3.5" /> Photo
        </button>
        {agent && (
          <>
            <label className="chip cursor-pointer pr-1.5">
              <Car className="h-3.5 w-3.5" />
              <select value={plate} onChange={(e) => { setPlate(e.target.value); if (!e.target.value) setTicket(false); }}
                className="max-w-[190px] cursor-pointer bg-transparent text-xs text-fg outline-none" aria-label="Véhicule">
                <option value="" className="bg-ink-900">Aucun véhicule</option>
                {vehicles.map((v) => (
                  <option key={v.equipment_id} value={v.equipment_id} className="bg-ink-900">
                    {v.equipment_id} · {v.brand} {v.model}
                  </option>
                ))}
              </select>
            </label>
            <button onClick={() => plate && setTicket((t) => !t)} disabled={!plate} aria-pressed={ticket}
              className={clsx("chip", ticket && "border-violet-500/50 bg-violet-500/15 text-violet-300")}
              title={plate ? "Préparer un ordre de réparation (approbation requise)" : "Choisissez d'abord un véhicule"}>
              <Wrench className="h-3.5 w-3.5" /> Ordre de réparation
            </button>
          </>
        )}
        <span className="ml-auto hidden text-[11px] text-fg-subtle sm:block">
          {settings.sendOnEnter ? "Entrée pour envoyer · Maj+Entrée pour un saut de ligne" : "Ctrl+Entrée pour envoyer"}
        </span>
      </div>
    </div>
  );
});

function Waveform({ levels }: { levels: number[] }) {
  return (
    <div className="flex h-7 items-center gap-[3px]" aria-hidden>
      {levels.map((l, i) => (
        <span key={i} className="w-[3px] rounded-full bg-gradient-to-t from-violet-500 to-cyan-300 transition-[height] duration-75"
              style={{ height: `${Math.max(3, l * 28)}px` }} />
      ))}
    </div>
  );
}

// --- voice dictation: Web Speech API (fr-FR) + microphone level meter ---------------------------
type SR = { start: () => void; stop: () => void; lang: string; interimResults: boolean; continuous: boolean;
            onresult: ((e: { resultIndex: number; results: ArrayLike<{ isFinal: boolean; 0: { transcript: string } }> }) => void) | null;
            onend: (() => void) | null; onerror: (() => void) | null };

function useVoice(onFinal: (t: string) => void) {
  const Ctor = (window as unknown as { SpeechRecognition?: new () => SR; webkitSpeechRecognition?: new () => SR })
    .SpeechRecognition ?? (window as unknown as { webkitSpeechRecognition?: new () => SR }).webkitSpeechRecognition;
  const [listening, setListening] = useState(false);
  const [interim, setInterim] = useState("");
  const [levels, setLevels] = useState<number[]>(Array(28).fill(0));
  const rec = useRef<SR | null>(null);
  const media = useRef<{ stream: MediaStream; ctx: AudioContext; raf: number } | null>(null);
  const { toast } = useStore();

  const stopMeter = () => {
    if (!media.current) return;
    cancelAnimationFrame(media.current.raf);
    media.current.stream.getTracks().forEach((t) => t.stop());
    media.current.ctx.close();
    media.current = null;
    setLevels(Array(28).fill(0));
  };

  const stop = () => { rec.current?.stop(); setListening(false); stopMeter(); setInterim(""); };

  const start = async () => {
    if (!Ctor) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = new AudioContext();
      const an = ctx.createAnalyser();
      an.fftSize = 64;
      ctx.createMediaStreamSource(stream).connect(an);
      const buf = new Uint8Array(an.frequencyBinCount);
      const tick = () => {
        an.getByteFrequencyData(buf);
        setLevels(Array.from({ length: 28 }, (_, i) => buf[i % buf.length] / 255));
        if (media.current) media.current.raf = requestAnimationFrame(tick);
      };
      media.current = { stream, ctx, raf: requestAnimationFrame(tick) };
    } catch {
      toast("Microphone inaccessible : autorisez-le dans le navigateur.", "error");
      return;
    }
    const r = new Ctor();
    r.lang = "fr-FR"; r.interimResults = true; r.continuous = false;
    r.onresult = (e) => {
      let fin = "", mid = "";
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const res = e.results[i];
        if (res.isFinal) fin += res[0].transcript; else mid += res[0].transcript;
      }
      setInterim(mid);
      if (fin) onFinal(fin.trim());
    };
    r.onend = () => { setListening(false); stopMeter(); setInterim(""); };
    r.onerror = () => { setListening(false); stopMeter(); };
    rec.current = r;
    r.start();
    setListening(true);
  };

  useEffect(() => () => stop(), []); // eslint-disable-line react-hooks/exhaustive-deps
  return { supported: !!Ctor, listening, interim, levels, start, stop };
}
