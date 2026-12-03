// Thin typed client of the AutoDoc API. Every permission is enforced by the backend.
import type {
  AgentResponse, Answer, DocumentRecord, Health, History, Me, Mode, RequestRow, Ticket, Vehicle,
} from "./types";

const BASE = "/api";

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

let token: string | null = null;
export const setToken = (t: string | null) => { token = t; };
export const getToken = () => token;

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const r = await fetch(BASE + path, { ...init, headers });
  if (!r.ok) {
    let detail = r.statusText;
    try {
      const j = await r.json();
      detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch { /* not JSON */ }
    throw new ApiError(r.status, detail || `HTTP ${r.status}`);
  }
  return (r.status === 204 ? undefined : await r.json()) as T;
}

const json = (body: unknown): RequestInit => ({
  method: "POST", body: JSON.stringify(body), headers: { "Content-Type": "application/json" },
});

export const api = {
  health: () => request<Health>("/health"),
  me: () => request<Me>("/me"),
  documents: () => request<DocumentRecord[]>("/documents"),
  vehicles: () => request<Vehicle[]>("/maintenance/vehicles"),
  history: (plate: string) => request<History>(`/maintenance/${encodeURIComponent(plate)}/history`),
  tickets: (plate: string) => request<{ equipment_id: string; tickets: Ticket[] }>(`/maintenance/${encodeURIComponent(plate)}/tickets`),
  requests: (status?: string) => request<RequestRow[]>(`/agent/requests${status ? `?status=${status}` : ""}`),
  approvals: () => request<RequestRow[]>("/agent/approvals"),
  getRequest: (id: string) => request<AgentResponse>(`/agent/requests/${id}`),
  approve: (id: string, sha: string) => request<AgentResponse>(`/agent/approvals/${id}/approve`, json({ content_sha256: sha })),
  reject: (id: string, reason = "") => request<AgentResponse>(`/agent/approvals/${id}/reject`, json({ reason })),
  edit: (id: string, title: string, description: string) => request<AgentResponse>(`/agent/approvals/${id}/edit`, json({ title, description })),
  cancel: (id: string) => request<AgentResponse>(`/agent/requests/${id}/cancel`, { method: "POST" }),

  /** One question through the selected pipeline. */
  async ask(
    mode: Mode, q: { question: string; image?: File | Blob | null; plate?: string | null; ticket?: boolean },
    signal?: AbortSignal,
  ): Promise<{ answer?: Answer; agent?: AgentResponse }> {
    if (mode === "text") {
      const a = await request<Answer>("/ask", { ...json({ question: q.question }), signal });
      return { answer: a };
    }
    const form = new FormData();
    form.set("question", q.question);
    if (q.image) form.set("image", q.image, "photo.jpg");
    if (mode === "multimodal") {
      return { answer: await request<Answer>("/v2/ask", { method: "POST", body: form, signal }) };
    }
    if (q.plate) form.set("equipment_id", q.plate);
    form.set("request_ticket", String(Boolean(q.ticket && q.plate)));
    const res = await request<AgentResponse>("/agent/requests", { method: "POST", body: form, signal });
    return { agent: res, answer: res.answer ?? undefined };
  },

  /** Authenticated binary resources (page renders, figure images) as object URLs. */
  async blobUrl(path: string): Promise<string> {
    const r = await fetch(BASE + path, { headers: token ? { Authorization: `Bearer ${token}` } : {} });
    if (!r.ok) throw new ApiError(r.status, "image inaccessible");
    return URL.createObjectURL(await r.blob());
  },
};
