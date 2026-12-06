import { expect, test } from "@playwright/test";
import type { Page, Route } from "@playwright/test";

/* -------------------------------------------------------------------------- */
/* Fixtures                                                                   */
/* -------------------------------------------------------------------------- */

const HEALTH = {
  status: "ok",
  version: "1.0.0",
  environment: "test",
  uptime_seconds: 42,
  database: true,
  bm25_ready: true,
  vector_store: true,
  embedding_provider: "hashing",
  embedding_model: "fixture-embedding",
  llm_provider: "extractive",
  llm_model: null,
  llm_configured: false,
  documents: 1,
  chunks: 3,
  vector_chunks: 3,
  checks: { database: true, bm25: true, vector_store: true },
};

const CONFIG = {
  app_name: "Hybrid RAG Research Assistant",
  version: "1.0.0",
  environment: "test",
  embedding_provider: "hashing",
  embedding_model: "fixture-embedding",
  llm_provider: "extractive",
  llm_model: null,
  default_top_k: 5,
  max_top_k: 15,
  default_chunk_size: 900,
  default_chunk_overlap: 150,
  enable_reranker: false,
  modes: ["bm25", "dense", "hybrid", "hybrid_rerank"],
  max_upload_mb: 15,
  llm_ready: false,
  answer_mode: "extractive",
  reranker_model: "fixture-reranker",
  rrf_k: 60,
  retrieval_candidates: 30,
  upload_modes: ["pdf", "txt", "md"],
  notes: [],
  persistence: {
    snapshot_configured: false,
    upload_ttl_hours: 168,
    rate_limit_backend: "memory",
    redis_configured: false,
  },
};

const DEMO = {
  documents: 1,
  chunks: 3,
  example_questions: ["What is the detection range?"],
  mode_descriptions: {
    bm25: "Keyword search.",
    dense: "Semantic search.",
    hybrid: "Rank fusion.",
    hybrid_rerank: "Fusion plus a reranker.",
  },
  disclaimer: "Synthetic corpus.",
};

const STATS = {
  documents: 1,
  indexed_documents: 1,
  failed_documents: 0,
  chunks: 3,
  demo_documents: 1,
  total_bytes: 1200,
  modes: ["bm25", "dense", "hybrid", "hybrid_rerank"],
  embedding_model: "fixture-embedding",
  embedding_provider: "hashing",
  llm_provider: "extractive",
  llm_model: null,
  reranker_enabled: false,
  latest_evaluation: null,
  limits: { rate_limit_per_minute: 40, rate_limit_backend: "memory" },
};

const DOCUMENT = {
  id: "demo-doc",
  title: "Fixture Datasheet",
  filename: "fixture.md",
  file_type: "md",
  sha256: "0".repeat(64),
  size_bytes: 1200,
  page_count: null,
  chunk_count: 3,
  status: "indexed",
  error: null,
  is_demo: true,
  created_at: "2026-12-06T00:00:00+00:00",
  indexed_at: "2026-12-06T00:00:01+00:00",
  chunk_size: 900,
  chunk_overlap: 150,
  extraction_notes: null,
  progress: 100,
  duplicate: false,
};

const ANSWER = {
  question: "What is the detection range?",
  answer: "The detection range is 900 metres. [S1]",
  answer_kind: "extractive",
  answerable: true,
  abstained: false,
  abstention_reason: null,
  model: "extractive",
  citations: [],
  citation_verification_rate: 1,
  unverified_citations: [],
  retrieved: [],
  mode: "hybrid",
  injection_warnings: [],
  context_used: [],
  timings_ms: { total_ms: 4 },
  notes: [],
};

const EVALUATION = {
  available: false,
  corpus_type: "synthetic public demo corpus",
  dataset_size: 48,
  modes: [],
  notes: ["Fixture evaluation."],
};

/* -------------------------------------------------------------------------- */
/* Mock server                                                                */
/* -------------------------------------------------------------------------- */

type Options = {
  documentsDelayMs?: number;
  failAskTimes?: number;
  failUploadTimes?: number;
};

function createApiMock(page: Page, options: Options = {}) {
  const calls: Record<string, number> = {};
  let askFailures = options.failAskTimes ?? 0;
  let uploadFailures = options.failUploadTimes ?? 0;

  const count = (key: string) => calls[key] ?? 0;

  const handler = async (route: Route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    const key = `${request.method()} ${path}`;
    calls[key] = (calls[key] ?? 0) + 1;

    const json = (body: unknown, status = 200) =>
      route.fulfill({
        status,
        contentType: "application/json",
        body: JSON.stringify(body),
      });

    if (path === "/api/health") return json(HEALTH);
    if (path === "/api/config") return json(CONFIG);
    if (path === "/api/demo") return json(DEMO);
    if (path === "/api/stats") return json(STATS);
    if (path === "/api/evaluation") return json(EVALUATION);
    if (path === "/api/documents" && request.method() === "GET") {
      if (options.documentsDelayMs) {
        await new Promise((resolve) => setTimeout(resolve, options.documentsDelayMs));
      }
      return json({ documents: [DOCUMENT], total: 1 });
    }
    if (path === "/api/ask" && request.method() === "POST") {
      if (askFailures > 0) {
        askFailures -= 1;
        // A dropped connection is what the offline queue is for.
        return route.abort("connectionreset");
      }
      return json(ANSWER);
    }
    if (path === "/api/documents/upload" && request.method() === "POST") {
      if (uploadFailures > 0) {
        uploadFailures -= 1;
        return route.abort("connectionreset");
      }
      return json({ ...DOCUMENT, id: "uploaded-doc", title: "notes", is_demo: false });
    }
    if (path === "/api/documents/uploaded-doc" && request.method() === "DELETE") {
      return json({ deleted: true, document_id: "uploaded-doc" });
    }
    return json({ detail: `No fixture for ${key}` }, 404);
  };

  return { handler, count };
}

async function mockApi(page: Page, options: Options = {}) {
  const mock = createApiMock(page, options);
  await page.route("**/api/**", mock.handler);
  return mock;
}

/* -------------------------------------------------------------------------- */
/* Tests                                                                      */
/* -------------------------------------------------------------------------- */

test("tabs switch without remounting and keep the draft question", async ({ page }) => {
  const api = await mockApi(page);
  await page.goto("/");
  await expect(page.locator(".hero h1")).toBeVisible();

  await page.fill("#question", "draft question in progress");
  await page.click('.nav-link:text-is("Corpus")');
  await expect(page.locator(".document-card")).toHaveCount(1);

  await page.click('.nav-link:text-is("Ask")');
  await expect(page.locator("#question")).toHaveValue("draft question in progress");

  // Returning to a visited page must not re-download its data.
  await page.click('.nav-link:text-is("Corpus")');
  await expect(page.locator(".document-card")).toHaveCount(1);
  const documentCalls = api.count("GET /api/documents");
  expect(documentCalls).toBe(1);
});

test("corpus refresh makes a live request and reports when it finished", async ({ page }) => {
  const api = await mockApi(page, { documentsDelayMs: 300 });
  await page.goto("/");
  await page.click('.nav-link:text-is("Corpus")');
  await expect(page.locator(".document-card")).toHaveCount(1);

  const before = api.count("GET /api/documents");
  const button = page.locator(".document-panel-actions button");
  await button.click();
  await expect(button).toHaveAttribute("aria-busy", "true");
  await expect(button).toHaveText(/Refresh/);
  await expect(page.locator(".refresh-stamp")).toContainText("updated");
  expect(api.count("GET /api/documents")).toBeGreaterThan(before);
});

test("API panel refresh re-reads health and exposes the endpoint list", async ({ page }) => {
  const api = await mockApi(page);
  await page.goto("/");
  await page.click(".status-pill");
  await expect(page.locator("#api-panel-title")).toHaveText("API health");
  await expect(page.locator(".panel-status .mono")).toContainText("checked");

  const before = api.count("GET /api/health");
  await page.click('.panel-actions button:has-text("Refresh")');
  await expect(page.locator(".panel-status .mono")).toContainText("checked");
  expect(api.count("GET /api/health")).toBeGreaterThan(before);

  await page.click('.panel-tab:text-is("Endpoints")');
  await expect(page.locator(".panel-endpoints .endpoint-row").first()).toBeVisible();
  await expect(page.locator(".panel-endpoints")).toContainText("/api/evaluation/dataset");
});

test("a failed question is saved and retried automatically", async ({ page }) => {
  const api = await mockApi(page, { failAskTimes: 1 });
  await page.goto("/");
  await page.fill("#question", "What is the detection range?");
  await page.click(".ask-submit .primary-button");

  await expect(page.locator(".inline-message.warn")).toContainText("Saved in this browser");
  await expect(page.locator(".answer-card")).toBeVisible({ timeout: 20_000 });
  expect(api.count("POST /api/ask")).toBeGreaterThanOrEqual(2);
  // The retried answer replaces the queued state.
  await expect(page.locator(".inline-message.warn")).toHaveCount(0);
});

test("a failed upload is stored in the browser and retried", async ({ page }) => {
  await mockApi(page, { failUploadTimes: 1 });
  await page.goto("/");
  await page.click('.nav-link:text-is("Corpus")');
  await expect(page.locator(".document-card")).toHaveCount(1);

  await page.setInputFiles('input[type="file"]', {
    name: "notes.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("A short note that should survive a dropped upload."),
  });
  await page.click('.upload-card button[type="submit"]');

  await expect(page.locator(".inline-message.warn")).toContainText("1 upload saved in this browser");
  await expect(page.locator(".inline-message.warn")).toHaveCount(0, { timeout: 20_000 });
  await expect(page.locator(".inline-message.success")).toContainText("Retried");
});

test("an uploaded document can be deleted from the corpus", async ({ page }) => {
  const api = await mockApi(page);
  await page.goto("/");
  await page.click('.nav-link:text-is("Corpus")');
  await expect(page.locator(".document-card")).toHaveCount(1);

  await page.setInputFiles('input[type="file"]', {
    name: "notes.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("A short note that should be deletable."),
  });
  await page.click('.upload-card button[type="submit"]');
  await expect(page.locator(".document-card")).toHaveCount(2);

  const uploadedCard = page.locator(".document-card").filter({ hasText: "notes" });
  await uploadedCard.locator('button[aria-label="Delete document"]').click();
  await page.click('.danger-button:has-text("Delete document")');

  await expect(page.locator(".document-card")).toHaveCount(1, { timeout: 10_000 });
  await expect(page.locator(".inline-message.success")).toContainText("Deleted");
});
