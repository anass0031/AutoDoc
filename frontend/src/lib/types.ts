// Contracts of the AutoDoc API (autodoc/schemas.py, autodoc/api/*).

export type Role = "mecanicien" | "chef_atelier";
export interface Me { user_id: string; display_name: string; role: Role; groups: string[] }

export interface Citation {
  ref: number; document_id: string; document_name: string; document_version?: string | null;
  page: number; printed_page?: string | null; element_id: string; element_type: "text" | "picto" | "figure";
  section?: string | null; excerpt: string; score: number;
}

export interface Versions { model: string; prompt: string; reranker?: string | null; index: string; embedding: string }

export type AnswerStatus = "answered" | "no_source" | "needs_clarification" | "insufficient_evidence";

export interface Answer {
  status: AnswerStatus; answer: string; citations: Citation[]; uncertainties: string[];
  clarification_question?: string | null; visual_observations?: string[];
  proposed_action?: { description: string; citation_refs: number[] } | null;
  retrieved_figures?: Citation[]; vehicle_filter?: string | null; versions?: Versions; latency_ms?: number | null;
  model_calls?: number; evidence_checked?: boolean;
}

export interface Intervention { date: string; mileage_km: number; kind: string; notes: string }
export interface Vehicle { equipment_id: string; brand: string; model: string; year: number; mileage_km: number }
export interface History { vehicle: Vehicle; interventions: Intervention[] }
export interface Ticket {
  ticket_id: number; equipment_id: string; title: string; description: string; status: string;
  created_by: string; approved_by: string; created_at?: string | null;
}
export interface Draft {
  equipment_id: string; title: string; description: string; content_sha256: string; idempotency_key: string;
  requested_by: string; revision: number; created_at: string; expires_at: string;
}

export type AgentStatus = AnswerStatus | "pending_approval" | "ticket_created" | "rejected" | "cancelled" | "expired" | "error" | "running";

export interface AgentResponse {
  thread_id: string; status: AgentStatus; question?: string; equipment_id?: string | null;
  answer?: Answer | null; history?: History | null; open_tickets?: { equipment_id: string; tickets: Ticket[] } | null;
  draft?: Draft | null; approval?: Record<string, unknown> | null;
  ticket?: { created: boolean; duplicate: boolean; ticket: Ticket } | null;
  errors: string[]; trace: string[]; model_calls: number; mcp_calls: string[]; auto_seconds: number;
}

export interface RequestRow {
  thread_id: string; requester: string; status: AgentStatus; equipment_id?: string | null;
  vehicle_group?: string | null; title?: string | null; created_at: string; updated_at: string;
}

export interface DocumentRecord {
  document_id: string; document_name: string; vehicle_brand: string; vehicle_model: string;
  vehicle_year?: number | null; document_version?: string | null; equipment_type: string;
  access_permissions: string[]; page_count?: number | null; chunk_count: number; figure_count?: number;
  picto_count?: number; status: string; source_url?: string | null;
}

export interface Health {
  status: string; version: string; qdrant_mode: string; indexed_points: number | null; documents: number;
  llm_model: string; llm_available: boolean; indexed_figures?: number | null; vlm_model?: string | null;
  vlm_available?: boolean | null; reranker?: string | null;
}

/* ------------------------------------------------------------ client side */
export type Mode = "agent" | "multimodal" | "text";

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  createdAt: number;
  text?: string;
  photo?: string;            // small data URL thumbnail (kept locally)
  plate?: string | null;
  ticket?: boolean;
  mode?: Mode;
  pending?: boolean;
  error?: string;
  answer?: Answer;
  agent?: AgentResponse;
  feedback?: "up" | "down";
  revealed?: boolean;        // progressive display already played
}

export interface Conversation {
  id: string; title: string; createdAt: number; updatedAt: number; pinned?: boolean; messages: ChatMessage[];
}
