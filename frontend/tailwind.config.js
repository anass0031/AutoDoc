/** AutoDoc design tokens — dark premium with violet → blue → cyan accents. */
/** @type {import('tailwindcss').Config} */
export default {
  darkMode: ["class"],
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: {
          950: "rgb(var(--ink-950) / <alpha-value>)",
          900: "rgb(var(--ink-900) / <alpha-value>)",
          850: "rgb(var(--ink-850) / <alpha-value>)",
          800: "rgb(var(--ink-800) / <alpha-value>)",
          700: "rgb(var(--ink-700) / <alpha-value>)",
          600: "rgb(var(--ink-600) / <alpha-value>)",
        },
        fg: {
          DEFAULT: "rgb(var(--fg) / <alpha-value>)",
          muted: "rgb(var(--fg-muted) / <alpha-value>)",
          subtle: "rgb(var(--fg-subtle) / <alpha-value>)",
        },
        violet: { 400: "#a78bfa", 500: "#8b5cf6", 600: "#7c3aed" },
        azure: { 400: "#60a5fa", 500: "#3b82f6" },
        cyan: { 300: "#67e8f9", 400: "#22d3ee" },
        ok: "#34d399",
        warn: "#fbbf24",
        bad: "#f87171",
      },
      fontFamily: {
        sans: ["Inter", "ui-sans-serif", "system-ui", "Segoe UI", "sans-serif"],
        display: ["'Plus Jakarta Sans'", "Inter", "sans-serif"],
        mono: ["'JetBrains Mono'", "ui-monospace", "Consolas", "monospace"],
      },
      borderRadius: { xl: "14px", "2xl": "18px", "3xl": "24px" },
      boxShadow: {
        glow: "0 0 0 1px rgb(139 92 246 / .35), 0 8px 40px -8px rgb(139 92 246 / .45)",
        card: "0 1px 0 0 rgb(255 255 255 / .04) inset, 0 12px 40px -16px rgb(0 0 0 / .6)",
      },
      keyframes: {
        float: { "0%,100%": { transform: "translateY(0)" }, "50%": { transform: "translateY(-10px)" } },
        spin_slow: { to: { transform: "rotate(360deg)" } },
        shimmer: { "0%": { backgroundPosition: "-200% 0" }, "100%": { backgroundPosition: "200% 0" } },
        pulse_ring: { "0%": { transform: "scale(.9)", opacity: ".7" }, "100%": { transform: "scale(1.5)", opacity: "0" } },
        gradient: { "0%,100%": { backgroundPosition: "0% 50%" }, "50%": { backgroundPosition: "100% 50%" } },
      },
      animation: {
        float: "float 6s ease-in-out infinite",
        "spin-slow": "spin_slow 18s linear infinite",
        shimmer: "shimmer 2.2s linear infinite",
        "pulse-ring": "pulse_ring 1.6s ease-out infinite",
        gradient: "gradient 8s ease infinite",
      },
    },
  },
  plugins: [],
};
