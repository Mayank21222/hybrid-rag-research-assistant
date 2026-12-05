import type {
  AnswerResponse,
  ChunkOut,
  Config,
  DemoInfo,
  DocumentOut,
  Evaluation,
  Health,
  SearchMode,
  SearchResponse,
  Stats,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(init?.headers ?? {}),
    },
  });
  if (!response.ok) {
    let detail = `Request failed with HTTP ${response.status}`;
    try {
      const body = await response.json();
      detail = body.detail ?? detail;
    } catch {
      /* keep default */
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export const api = {
  health: () => request<Health>("/api/health"),
  config: () => request<Config>("/api/config"),
  demo: () => request<DemoInfo>("/api/demo"),
  stats: () => request<Stats>("/api/stats"),
  documents: () => request<{ documents: DocumentOut[]; total: number }>("/api/documents"),
  chunks: (id: string) =>
    request<{ document: DocumentOut; chunks: ChunkOut[]; total: number }>(
      `/api/documents/${id}/chunks`,
    ),
  search: (query: string, mode: SearchMode, top_k: number) =>
    request<SearchResponse>("/api/search", {
      method: "POST",
      body: JSON.stringify({ query, mode, top_k }),
    }),
  ask: (query: string, mode: SearchMode, top_k: number) =>
    request<AnswerResponse>("/api/ask", {
      method: "POST",
      body: JSON.stringify({ query, mode, top_k }),
    }),
  upload: (form: FormData) =>
    request<DocumentOut>("/api/documents/upload", { method: "POST", body: form }),
  deleteDocument: (id: string) =>
    request<{ deleted: boolean }>(`/api/documents/${id}`, { method: "DELETE" }),
  reindex: (id: string) =>
    request<DocumentOut>(`/api/documents/${id}/reindex?wait=false`, { method: "POST" }),
  evaluation: () => request<Evaluation>("/api/evaluation"),
};

export function formatBytes(bytes: number): string {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  return `${(bytes / 1024 ** index).toFixed(index === 0 ? 0 : 1)} ${units[index]}`;
}

export function formatDate(value?: string | null): string {
  if (!value) return "—";
  return new Date(value).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function percent(value: number, digits = 1): string {
  return `${(value * 100).toFixed(digits)}%`;
}

export function modeLabel(mode: string): string {
  return (
    {
      bm25: "BM25",
      dense: "Dense",
      hybrid: "Hybrid",
      hybrid_rerank: "Hybrid + rerank",
    }[mode] ?? mode
  );
}
