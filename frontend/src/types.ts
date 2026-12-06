export type SearchMode = "bm25" | "dense" | "hybrid" | "hybrid_rerank";

export interface Health {
  status: "ok" | "degraded" | "error";
  version: string;
  environment: string;
  uptime_seconds: number;
  database: boolean;
  bm25_ready: boolean;
  vector_store: boolean;
  embedding_provider: string;
  embedding_model: string;
  llm_provider: string;
  llm_model: string | null;
  llm_configured: boolean;
  documents: number;
  chunks: number;
  vector_chunks: number;
  checks: Record<string, unknown>;
}

export interface Config {
  app_name: string;
  version: string;
  environment: string;
  embedding_provider: string;
  embedding_model: string;
  llm_provider: string;
  llm_model: string | null;
  default_top_k: number;
  max_top_k: number;
  default_chunk_size: number;
  default_chunk_overlap: number;
  enable_reranker: boolean;
  modes: SearchMode[];
  max_upload_mb: number;
  llm_ready: boolean;
  answer_mode: string;
  reranker_model: string;
  rrf_k: number;
  retrieval_candidates: number;
  upload_modes: string[];
  notes: string[];
  persistence: {
    snapshot_configured: boolean;
    upload_ttl_hours: number;
    rate_limit_backend: string;
    redis_configured: boolean;
  };
}

export interface DemoInfo {
  documents: number;
  chunks: number;
  example_questions: string[];
  mode_descriptions: Record<SearchMode, string>;
  disclaimer: string;
}

export interface Stats {
  documents: number;
  indexed_documents: number;
  failed_documents: number;
  chunks: number;
  demo_documents: number;
  total_bytes: number;
  modes: SearchMode[];
  embedding_model: string;
  embedding_provider: string;
  llm_provider: string;
  llm_model: string | null;
  reranker_enabled: boolean;
  latest_evaluation: {
    generated_at: string;
    dataset_size: number;
    corpus_type: string;
    best_mode: string;
    modes: EvaluationMode[];
  } | null;
  limits: Record<string, unknown>;
}

export interface DocumentOut {
  id: string;
  title: string;
  filename: string;
  file_type: string;
  sha256: string;
  size_bytes: number;
  page_count: number | null;
  chunk_count: number;
  status: string;
  error: string | null;
  is_demo: boolean;
  created_at: string;
  indexed_at: string | null;
  chunk_size: number | null;
  chunk_overlap: number | null;
  extraction_notes: string | null;
  progress: number;
  duplicate: boolean;
}

export interface ChunkOut {
  id: string;
  document_id: string;
  document_title: string;
  chunk_index: number;
  page: number | null;
  section: string | null;
  text: string;
  contextual_text: string;
  token_count: number;
  injection_suspected: boolean;
}

export interface RetrievalResult {
  chunk_id: string;
  document_id: string;
  document_title: string;
  filename: string;
  page: number | null;
  section: string | null;
  text: string;
  contextual_text: string;
  score: number;
  bm25_score: number | null;
  dense_score: number | null;
  rerank_score: number | null;
  bm25_rank: number | null;
  dense_rank: number | null;
  rrf_score: number | null;
  exact_identifier_match: boolean;
  injection_suspected: boolean;
  metadata: Record<string, unknown>;
}

export interface SearchResponse {
  query: string;
  mode: SearchMode;
  results: RetrievalResult[];
  timings_ms: Record<string, number>;
  total_results: number;
  notes: string[];
}

export interface Citation {
  index: number;
  source_id: string;
  chunk_id: string;
  document_id: string;
  document_title: string;
  filename: string;
  page: number | null;
  section: string | null;
  quote: string;
  verified: boolean;
  verification_method: string;
  match_score: number;
  location: string;
}

export interface AnswerResponse {
  question: string;
  answer: string;
  answer_kind: "llm" | "extractive" | "abstention";
  answerable: boolean;
  abstained: boolean;
  abstention_reason: string | null;
  model: string;
  citations: Citation[];
  citation_verification_rate: number;
  unverified_citations: Array<Record<string, unknown>>;
  retrieved: RetrievalResult[];
  mode: SearchMode;
  injection_warnings: Array<{
    chunk_id: string;
    document_title: string;
    patterns: string | null;
    message: string;
  }>;
  context_used: string[];
  timings_ms: Record<string, number>;
  notes: string[];
}

export interface EvaluationMode {
  mode: string;
  label: string;
  recall_at_5: number;
  hit_rate_at_5: number;
  mrr: number;
  citation_verification_rate: number;
  answer_accuracy: number;
  abstention_rate_unanswerable: number;
  false_abstention_rate: number;
  mean_latency_ms: number;
  p95_latency_ms: number;
  queries: number;
}

export interface Evaluation {
  available: boolean;
  corpus_type: string;
  dataset_name?: string;
  generated_at?: string;
  dataset_size: number;
  answerable_questions?: number;
  unanswerable_questions?: number;
  chunk_size?: number;
  chunk_overlap?: number;
  embedding_model?: string;
  answer_mode?: string;
  reranker_model?: string | null;
  best_mode?: string;
  modes: EvaluationMode[];
  metadata?: Record<string, unknown>;
  notes: string[];
  per_question?: Array<Record<string, unknown>>;
}
