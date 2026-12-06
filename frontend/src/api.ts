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
const SESSION_KEY = "rag.session.id";
const SESSION_RE = /^[A-Za-z0-9_-]{20,100}$/;

export class ApiError extends Error {
  status: number;
  code?: string;

  constructor(message: string, status = 0, code?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

/** True when retrying the same request later is reasonable. */
export function isTransientError(error: unknown): boolean {
  if (!(error instanceof ApiError)) return false;
  if (error.code === "cancelled") return false;
  return error.status === 0 || error.status === 429 || error.status >= 500;
}

/* -------------------------------------------------------------------------- */
/* Session                                                                    */
/* -------------------------------------------------------------------------- */

function randomId(): string {
  const cryptoApi = globalThis.crypto;
  if (cryptoApi?.randomUUID) return cryptoApi.randomUUID().replace(/-/g, "");
  // randomUUID needs a secure context. Fall back to a CSPRNG if there is one
  // and to Math.random only as a last resort, so the header always matches the
  // server's ^[A-Za-z0-9_-]{20,100}$ rule.
  if (cryptoApi?.getRandomValues) {
    const bytes = cryptoApi.getRandomValues(new Uint8Array(16));
    return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
  }
  return `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 14)}`;
}

function sessionId(): string {
  // A full page reload starts a fresh session: the previous uploads are
  // no longer shown (they remain server-side until the TTL garbage
  // collector removes them), while an in-tab refresh of the Corpus list
  // keeps the current session and only re-reads it.
  let isReload = false;
  try {
    const nav = performance.getEntriesByType("navigation")[0] as
      | PerformanceNavigationTiming
      | undefined;
    isReload = nav?.type === "reload";
  } catch {
    /* performance API unavailable */
  }
  if (!isReload) {
    try {
      const existing = window.sessionStorage.getItem(SESSION_KEY);
      if (existing && SESSION_RE.test(existing)) return existing;
    } catch {
      /* storage can be blocked in private browsing */
    }
  }
  const created = randomId();
  try {
    window.sessionStorage.setItem(SESSION_KEY, created);
  } catch {
    /* keep the in-memory value for this page load */
  }
  return created;
}

// A stable id sent on every request means parallel first calls cannot race the
// session cookie: the server sees one identity from the first byte, so the
// corpus counts and uploads belong to the same session even before a cookie is
// stored.
const SESSION = sessionId();

/* -------------------------------------------------------------------------- */
/* Cache                                                                      */
/* -------------------------------------------------------------------------- */

type CacheEntry = { at: number; value?: unknown; promise?: Promise<unknown> };

const cache = new Map<string, CacheEntry>();

function invalidate(...prefixes: string[]) {
  for (const key of cache.keys()) {
    if (prefixes.some((prefix) => key.startsWith(prefix))) cache.delete(key);
  }
}

export function cachedGet<T>(path: string): T | undefined {
  const entry = cache.get(path);
  return entry?.value as T | undefined;
}

/* -------------------------------------------------------------------------- */
/* Requests                                                                   */
/* -------------------------------------------------------------------------- */

type RequestOptions = {
  /** Abort after this many milliseconds. Defaults to 30s. */
  timeoutMs?: number;
  /** Serve a cached GET response newer than this. `0` disables caching. */
  cacheMs?: number;
  /** Skip the cached value and refetch (still deduped against a live request). */
  force?: boolean;
  signal?: AbortSignal;
};

function timeoutSignal(ms: number, external?: AbortSignal) {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), ms);
  const forward = () => controller.abort();
  if (external) {
    if (external.aborted) controller.abort();
    else external.addEventListener("abort", forward, { once: true });
  }
  return {
    signal: controller.signal,
    done() {
      window.clearTimeout(timer);
      external?.removeEventListener("abort", forward);
    },
  };
}

async function send<T>(path: string, init: RequestInit, options: RequestOptions): Promise<T> {
  const { signal, done } = timeoutSignal(options.timeoutMs ?? 30_000, options.signal);
  try {
    const response = await fetch(`${API_BASE}${path}`, {
      ...init,
      signal,
      headers: {
        "X-Session-Id": SESSION,
        ...(init.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
        ...(init.headers ?? {}),
      },
    });
    if (!response.ok) {
      let detail = `Request failed with HTTP ${response.status}`;
      let code: string | undefined;
      try {
        const body = (await response.json()) as { detail?: unknown; code?: unknown };
        if (typeof body.detail === "string") detail = body.detail;
        if (typeof body.code === "string") code = body.code;
      } catch {
        /* keep the default message */
      }
      if (response.status === 429) {
        detail = detail || "The demo is rate limited. Wait a minute and retry.";
      }
      throw new ApiError(detail, response.status, code);
    }
    if (response.status === 204) return undefined as T;
    return (await response.json()) as T;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (error instanceof DOMException && error.name === "AbortError") {
      if (options.signal?.aborted) throw new ApiError("Request cancelled.", 0, "cancelled");
      throw new ApiError("The request timed out. The server may still be warming up — retry.", 0, "timeout");
    }
    throw new ApiError(
      "Could not reach the API. Check your connection and retry.",
      0,
      "network",
    );
  } finally {
    done();
  }
}

async function request<T>(
  path: string,
  init: RequestInit = {},
  options: RequestOptions = {},
): Promise<T> {
  const method = (init.method ?? "GET").toUpperCase();
  const canCache = method === "GET" && options.cacheMs !== 0;
  const key = path;

  if (canCache && !options.force) {
    const entry = cache.get(key);
    if (entry) {
      if (entry.promise) return entry.promise as Promise<T>;
      if (options.cacheMs === undefined || Date.now() - entry.at < options.cacheMs) {
        return entry.value as T;
      }
    }
  } else if (method === "GET") {
    const pending = cache.get(key)?.promise;
    if (pending) return pending as Promise<T>;
  }

  const promise = send<T>(path, init, options);
  if (method === "GET") {
    cache.set(key, { at: Date.now(), promise });
  }
  try {
    const value = await promise;
    if (method === "GET" && options.cacheMs !== 0) {
      cache.set(key, { at: Date.now(), value });
    }
    return value;
  } catch (error) {
    if (method === "GET") cache.delete(key);
    throw error;
  }
}

const META_TTL = 30_000;
const CONTENT_TTL = 5 * 60_000;

export const api = {
  health: (force = false) =>
    request<Health>("/api/health", {}, { cacheMs: META_TTL, force }),
  config: (force = false) =>
    request<Config>("/api/config", {}, { cacheMs: CONTENT_TTL, force }),
  demo: (force = false) =>
    request<DemoInfo>("/api/demo", {}, { cacheMs: CONTENT_TTL, force }),
  stats: (force = false) =>
    request<Stats>("/api/stats", {}, { cacheMs: META_TTL, force }),
  documents: (force = false) =>
    request<{ documents: DocumentOut[]; total: number }>(
      "/api/documents",
      {},
      { cacheMs: 5_000, force },
    ),
  chunks: (id: string) =>
    request<{ document: DocumentOut; chunks: ChunkOut[]; total: number }>(
      `/api/documents/${encodeURIComponent(id)}/chunks`,
      {},
      { cacheMs: 10_000 },
    ),
  search: (query: string, mode: SearchMode, top_k: number, signal?: AbortSignal) =>
    request<SearchResponse>(
      "/api/search",
      { method: "POST", body: JSON.stringify({ query, mode, top_k }), signal },
      { timeoutMs: 90_000, cacheMs: 0 },
    ),
  ask: (query: string, mode: SearchMode, top_k: number, signal?: AbortSignal) =>
    request<AnswerResponse>(
      "/api/ask",
      { method: "POST", body: JSON.stringify({ query, mode, top_k }), signal },
      { timeoutMs: 120_000, cacheMs: 0 },
    ),
  upload: async (form: FormData) => {
    const result = await request<DocumentOut>(
      "/api/documents/upload",
      { method: "POST", body: form },
      { timeoutMs: 120_000, cacheMs: 0 },
    );
    invalidate("/api/documents", "/api/stats", "/api/health", "/api/demo");
    return result;
  },
  deleteDocument: async (id: string) => {
    const result = await request<{ deleted: boolean }>(
      `/api/documents/${encodeURIComponent(id)}`,
      { method: "DELETE" },
      { timeoutMs: 60_000, cacheMs: 0 },
    );
    invalidate("/api/documents", "/api/stats", "/api/health", "/api/demo");
    return result;
  },
  reindex: async (id: string) => {
    // Index synchronously: on Vercel a post-response background task can be
    // dropped when the function instance is recycled, which is exactly the
    // stuck "queued" state this button exists to fix.
    const result = await request<DocumentOut>(
      `/api/documents/${encodeURIComponent(id)}/reindex?wait=true`,
      { method: "POST" },
      { timeoutMs: 120_000, cacheMs: 0 },
    );
    invalidate("/api/documents", "/api/stats", "/api/health", "/api/demo");
    return result;
  },
  evaluation: (force = false) =>
    request<Evaluation>("/api/evaluation", {}, { cacheMs: CONTENT_TTL, force }),
  /** Warm the pages that are likely to be opened next. */
  prefetch: () => {
    void api.evaluation().catch(() => undefined);
    void api.documents().catch(() => undefined);
  },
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
