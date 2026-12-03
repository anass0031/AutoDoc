// Animated AI orb — pure SVG/CSS (no 3D library): gradient core, orbit rings, floating sparks.
import { motion } from "framer-motion";
import clsx from "clsx";

export function Orb({ size = 168, state = "idle" }: { size?: number; state?: "idle" | "thinking" | "listening" }) {
  const fast = state !== "idle";
  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.85, y: 12 }}
      animate={{ opacity: 1, scale: 1, y: 0 }}
      transition={{ duration: 0.8, ease: [0.16, 1, 0.3, 1] }}
      className="relative animate-float"
      style={{ width: size, height: size }}
      aria-hidden
    >
      {/* halo */}
      <div className="absolute inset-[-30%] rounded-full blur-3xl opacity-70"
           style={{ background: "radial-gradient(circle, rgba(124,58,237,.55), rgba(59,130,246,.25) 45%, transparent 70%)" }} />
      {state === "listening" && (
        <>
          <span className="absolute inset-0 rounded-full border border-cyan-400/50 animate-pulse-ring" />
          <span className="absolute inset-0 rounded-full border border-violet-400/50 animate-pulse-ring [animation-delay:.6s]" />
        </>
      )}
      <svg viewBox="0 0 200 200" className="relative h-full w-full overflow-visible">
        <defs>
          <radialGradient id="orb-core" cx="38%" cy="32%" r="70%">
            <stop offset="0" stopColor="#f5f3ff" />
            <stop offset=".18" stopColor="#c4b5fd" />
            <stop offset=".5" stopColor="#7c3aed" />
            <stop offset=".8" stopColor="#1e3a8a" />
            <stop offset="1" stopColor="#0b1030" />
          </radialGradient>
          <linearGradient id="orb-ring" x1="0" x2="1" y1="0" y2="1">
            <stop offset="0" stopColor="#8b5cf6" />
            <stop offset=".5" stopColor="#3b82f6" />
            <stop offset="1" stopColor="#22d3ee" />
          </linearGradient>
          <filter id="orb-glow"><feGaussianBlur stdDeviation="4" /></filter>
        </defs>
        {/* orbit rings */}
        <g className={clsx("origin-center", fast ? "animate-[spin_slow_5s_linear_infinite]" : "animate-spin-slow")}
           style={{ transformBox: "fill-box" }}>
          <ellipse cx="100" cy="100" rx="94" ry="30" fill="none" stroke="url(#orb-ring)" strokeWidth="2.2"
                   strokeDasharray="160 60" opacity=".85" transform="rotate(-18 100 100)" />
        </g>
        <g className="animate-[spin_slow_26s_linear_infinite_reverse] origin-center" style={{ transformBox: "fill-box" }}>
          <ellipse cx="100" cy="100" rx="84" ry="84" fill="none" stroke="url(#orb-ring)" strokeWidth="1"
                   strokeDasharray="2 10" opacity=".45" />
        </g>
        {/* core */}
        <circle cx="100" cy="100" r="50" fill="url(#orb-core)" />
        <circle cx="100" cy="100" r="50" fill="none" stroke="url(#orb-ring)" strokeWidth="1.5" opacity=".8" />
        <circle cx="84" cy="80" r="14" fill="#fff" opacity=".18" filter="url(#orb-glow)" />
        {/* "eye" of the assistant: a gauge needle, nod to the workshop */}
        <path d="M78 112 A26 26 0 0 1 122 112" fill="none" stroke="#e0e7ff" strokeWidth="3.5" strokeLinecap="round" opacity=".9" />
        <motion.line x1="100" y1="112" x2="100" y2="90" stroke="#67e8f9" strokeWidth="3.5" strokeLinecap="round"
                     style={{ originX: "100px", originY: "112px" }}
                     animate={{ rotate: fast ? [-50, 50, -50] : [-25, 15, -25] }}
                     transition={{ duration: fast ? 1.4 : 5, repeat: Infinity, ease: "easeInOut" }} />
        <circle cx="100" cy="112" r="4" fill="#67e8f9" />
        {/* sparks */}
        {[[30, 40, 0], [170, 56, 1.2], [160, 160, 2.1], [40, 150, 0.6]].map(([x, y, d], i) => (
          <motion.circle key={i} cx={x} cy={y} r="2.2" fill="#c4b5fd"
                         animate={{ opacity: [0, 1, 0], scale: [0.6, 1.3, 0.6] }}
                         transition={{ duration: 2.8, repeat: Infinity, delay: d }} />
        ))}
      </svg>
    </motion.div>
  );
}

export function Logo({ compact = false }: { compact?: boolean }) {
  return (
    <div className="flex items-center gap-3">
      <div className="relative grid h-9 w-9 place-items-center rounded-xl bg-ink-850 hairline shadow-glow">
        <svg viewBox="0 0 64 64" className="h-6 w-6">
          <defs>
            <linearGradient id="lg" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0" stopColor="#8b5cf6" /><stop offset=".55" stopColor="#3b82f6" /><stop offset="1" stopColor="#22d3ee" />
            </linearGradient>
          </defs>
          <circle cx="32" cy="32" r="18" fill="none" stroke="url(#lg)" strokeWidth="6" />
          <circle cx="32" cy="32" r="6" fill="url(#lg)" />
          <path d="M32 7v7M32 50v7M7 32h7M50 32h7" stroke="url(#lg)" strokeWidth="5" strokeLinecap="round" />
        </svg>
      </div>
      {!compact && (
        <div className="leading-tight">
          <div className="font-display text-[15px] font-bold tracking-tight">AutoDoc</div>
          <div className="text-[11px] text-fg-subtle">Assistant atelier Dacia · Renault</div>
        </div>
      )}
    </div>
  );
}
