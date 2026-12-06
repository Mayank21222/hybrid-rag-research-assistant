import { Component, useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ErrorInfo, FormEvent, ReactNode } from "react";
import {
  AlertIcon,
  ArrowIcon,
  BoltIcon,
  CheckIcon,
  ChevronIcon,
  CloseIcon,
  CopyIcon,
  DocsIcon,
  ExternalIcon,
  FileIcon,
  GithubIcon,
  GraphIcon,
  LayersIcon,
  RefreshIcon,
  SearchIcon,
  ShieldIcon,
  SparkIcon,
  TrashIcon,
  UploadIcon,
} from "./Icons";
import {
  ApiError,
  api,
  cachedGet,
  formatBytes,
  formatDate,
  isTransientError,
  modeLabel,
  percent,
} from "./api";
import {
  pendingQuestions,
  pendingUploads,
  remove as removeQueued,
  saveQuestion,
  saveUpload,
  clearQueue,
} from "./offline";
import type { PendingQuestion } from "./offline";
import type {
  AnswerResponse,
  ChunkOut,
  Config,
  DemoInfo,
  DocumentOut,
  Evaluation,
  Health,
  RetrievalResult,
  SearchMode,
  SearchResponse,
  Stats,
} from "./types";
import { SelectMenu } from "./SelectMenu";
import { useSlidingIndicator } from "./useSlidingIndicator";
import "./styles.css";

type Tab = "ask" | "corpus" | "evaluation" | "architecture";
type PanelTab = "health" | "endpoints";

const TABS: Array<{ id: Tab; label: string }> = [
  { id: "ask", label: "Ask" },
  { id: "corpus", label: "Corpus" },
  { id: "evaluation", label: "Evaluation" },
  { id: "architecture", label: "Architecture" },
];

const MODES: Array<{ id: SearchMode; label: string; short: string }> = [
  { id: "bm25", label: "BM25", short: "Keyword" },
  { id: "dense", label: "Dense", short: "Semantic" },
  { id: "hybrid", label: "Hybrid", short: "RRF fusion" },
  { id: "hybrid_rerank", label: "Hybrid + rerank", short: "Cross-encoder" },
];

const TOP_K_OPTIONS = [3, 5, 8, 10, 15].map((value) => ({
  value,
  label: String(value),
}));

const PANEL_TABS: Array<{ id: PanelTab; label: string }> = [
  { id: "health", label: "Health" },
  { id: "endpoints", label: "Endpoints" },
];

function initialTab(): Tab {
  const hash = window.location.hash.replace("#", "") as Tab;
  return TABS.some((tab) => tab.id === hash) ? hash : "ask";
}

class AppErrorBoundary extends Component<
  { children: ReactNode },
  { error: Error | null }
> {
  state: { error: Error | null } = { error: null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("Page render failed", error, info);
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <section className="page-section">
        <div className="error-card">
          <AlertIcon />
          <div>
            <strong>This page could not be rendered.</strong>
            <p>{this.state.error.message || "An unexpected UI error occurred."}</p>
            <button className="secondary-button" onClick={() => window.location.reload()}>
              <RefreshIcon width={15} height={15} /> Reload the app
            </button>
          </div>
        </div>
      </section>
    );
  }
}

export default function App() {
  const [tab, setTab] = useState<Tab>(initialTab);
  // Pages stay mounted once visited, so returning to a tab is instant and an
  // in-flight answer or uploaded-file state survives the switch.
  const [visited, setVisited] = useState<Set<Tab>>(() => new Set<Tab>([initialTab()]));
  const [health, setHealth] = useState<Health | null>(null);
  const [config, setConfig] = useState<Config | null>(null);
  const [demo, setDemo] = useState<DemoInfo | null>(null);
  const [stats, setStats] = useState<Stats | null>(null);
  const [metaError, setMetaError] = useState<string | null>(null);
  const [offline, setOffline] = useState(false);
  const [panel, setPanel] = useState<PanelTab | null>(null);

  const refreshStats = useCallback((force = false) => {
    api.stats(force).then(setStats).catch(() => undefined);
    api.health(force).then(setHealth).catch(() => undefined);
  }, []);

  const refreshMeta = useCallback(async (force = true) => {
    const results = await Promise.allSettled([
      api.health(force),
      api.config(force),
      api.demo(force),
      api.stats(force),
    ]);
    const [h, c, d, s] = results;
    if (h.status === "fulfilled") setHealth(h.value);
    if (c.status === "fulfilled") setConfig(c.value);
    if (d.status === "fulfilled") setDemo(d.value);
    if (s.status === "fulfilled") setStats(s.value);
    const failed = results.filter((result) => result.status === "rejected").length;
    setOffline(failed === results.length);
    setMetaError(
      failed > 0 && failed < results.length
        ? "Some live metadata could not be loaded. The API may still be starting."
        : null,
    );
    return failed === 0;
  }, []);

  useEffect(() => {
    // A full reload starts a new session and drops any queued offline work,
    // so a refreshed page shows a clean state instead of stale uploads.
    const nav = performance.getEntriesByType("navigation")[0] as
      | PerformanceNavigationTiming
      | undefined;
    if (nav?.type === "reload") void clearQueue();
    void refreshMeta(false);
    const interval = window.setInterval(() => {
      api
        .health(true)
        .then((value) => {
          setHealth(value);
          setOffline(false);
        })
        .catch(() => setOffline(true));
    }, 60_000);
    // Warm the pages a visitor is most likely to open next. The API client
    // caches GET responses, so the first click on Corpus or Evaluation paints
    // with data instead of a loading skeleton.
    const warm = window.setTimeout(() => api.prefetch(), 1200);
    return () => {
      window.clearInterval(interval);
      window.clearTimeout(warm);
    };
  }, [refreshMeta]);

  useEffect(() => {
    setVisited((current) =>
      current.has(tab) ? current : new Set(current).add(tab),
    );
    document.title = `${TABS.find((item) => item.id === tab)?.label ?? "Ask"} · Hybrid RAG Research Assistant`;
    if (!window.location.hash) {
      window.history.replaceState(null, "", `#${tab}`);
    }
  }, [tab]);

  useEffect(() => {
    const sync = () => {
      setTab(initialTab());
      window.scrollTo({ top: 0, behavior: "auto" });
    };
    window.addEventListener("hashchange", sync);
    window.addEventListener("popstate", sync);
    return () => {
      window.removeEventListener("hashchange", sync);
      window.removeEventListener("popstate", sync);
    };
  }, []);

  // Browser connectivity is a faster signal than the 60 s health poll: use it
  // to clear the banner and immediately retry anything in the offline queue.
  useEffect(() => {
    const back = () => {
      setOffline(false);
      void refreshMeta(true);
    };
    const gone = () => setOffline(true);
    window.addEventListener("online", back);
    window.addEventListener("offline", gone);
    return () => {
      window.removeEventListener("online", back);
      window.removeEventListener("offline", gone);
    };
  }, [refreshMeta]);

  const navigate = (next: Tab) => {
    if (next === tab) {
      window.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }
    setTab(next);
    if (window.location.hash !== `#${next}`) {
      // pushState keeps Back/Forward working between tabs instead of
      // replacing the current entry the way replaceState did.
      window.history.pushState(null, "", `#${next}`);
    }
    window.scrollTo({ top: 0, behavior: "auto" });
  };

  const healthy = health?.status === "ok";
  const gitHubUrl = "https://github.com/Mayank21222/hybrid-rag-research-assistant";

  return (
    <div className="app-shell">
      <div className="ambient ambient-one" />
      <div className="ambient ambient-two" />
      <header className="topbar">
        <a className="brand" href="#ask" onClick={() => navigate("ask")}>
          <span className="brand-mark"><LayersIcon width={22} height={22} /></span>
          <span className="brand-copy">
            <strong>Hybrid RAG</strong>
            <span>Research Assistant</span>
          </span>
        </a>
        <nav className="nav" aria-label="Primary">
          {TABS.map((item) => (
            <button
              key={item.id}
              className={`nav-link ${tab === item.id ? "active" : ""}`}
              aria-current={tab === item.id ? "page" : undefined}
              onClick={() => navigate(item.id)}
            >
              {item.label}
            </button>
          ))}
        </nav>
        <div className="top-actions">
          <button
            className="status-pill"
            onClick={() => setPanel("health")}
            aria-haspopup="dialog"
            aria-label="Open API health panel"
            title="View live API health"
          >
            <span className={`status-dot ${healthy ? "ok" : health ? "warn" : "idle"}`} />
            <span className="status-pill-label">
              {health ? (healthy ? "Live API" : health.status) : "Connecting"}
            </span>
          </button>
          <button
            className="icon-button"
            onClick={() => setPanel("endpoints")}
            aria-haspopup="dialog"
            aria-label="Open API reference"
            title="API reference and documentation"
          >
            <DocsIcon />
          </button>
          <a
            className="icon-button"
            href={gitHubUrl}
            target="_blank"
            rel="noreferrer"
            aria-label="Open the GitHub repository"
            title="GitHub"
          >
            <GithubIcon />
          </a>
        </div>
      </header>

      {(offline || metaError) && (
        <div
          className={`connection-banner ${offline ? "offline" : ""}`}
          role="status"
          aria-live="polite"
        >
          <AlertIcon width={15} height={15} />
          <span>
            {offline
              ? "The API is not responding. The demo may be starting up — retrying automatically."
              : metaError}
          </span>
          <button className="ghost-button" onClick={() => void refreshMeta(true)}>
            <RefreshIcon width={13} height={13} /> Retry
          </button>
        </div>
      )}

      <main className="page-shell">
        {visited.has("ask") && (
          <div className="tab-panel" hidden={tab !== "ask"}>
            <AppErrorBoundary>
              <AskPage
                health={health}
                config={config}
                demo={demo}
                stats={stats}
                online={!offline}
                onStatsUpdate={refreshStats}
              />
            </AppErrorBoundary>
          </div>
        )}
        {visited.has("corpus") && (
          <div className="tab-panel" hidden={tab !== "corpus"}>
            <AppErrorBoundary>
              <CorpusPage
                active={tab === "corpus"}
                online={!offline}
                stats={stats}
                onStatsUpdate={refreshStats}
              />
            </AppErrorBoundary>
          </div>
        )}
        {visited.has("evaluation") && (
          <div className="tab-panel" hidden={tab !== "evaluation"}>
            <AppErrorBoundary>
              <EvaluationPage stats={stats} />
            </AppErrorBoundary>
          </div>
        )}
        {visited.has("architecture") && (
          <div className="tab-panel" hidden={tab !== "architecture"}>
            <AppErrorBoundary>
              <ArchitecturePage config={config} stats={stats} />
            </AppErrorBoundary>
          </div>
        )}
      </main>

      <Footer config={config} onOpenPanel={setPanel} />

      {panel && (
        <ApiPanel
          key={panel}
          initialTab={panel}
          onClose={() => setPanel(null)}
          health={health}
          config={config}
          stats={stats}
          onRefresh={() => refreshMeta(true)}
        />
      )}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Ask page                                                                   */
/* -------------------------------------------------------------------------- */

function AskPage({
  health,
  config,
  demo,
  stats,
  online,
  onStatsUpdate,
}: {
  health: Health | null;
  config: Config | null;
  demo: DemoInfo | null;
  stats: Stats | null;
  online: boolean;
  onStatsUpdate: () => void;
}) {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<SearchMode>("hybrid");
  const [topK, setTopK] = useState(5);
  const [answer, setAnswer] = useState<AnswerResponse | null>(null);
  const [search, setSearch] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState<"ask" | "search" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activeCitation, setActiveCitation] = useState<string | null>(null);
  const resultRef = useRef<HTMLDivElement | null>(null);
  const pickerRef = useRef<HTMLDivElement | null>(null);
  const requestRef = useRef(0);
  const controllerRef = useRef<AbortController | null>(null);
  const lastRunRef = useRef<{ kind: "ask" | "search"; prompt: string } | null>(null);
  const [queued, setQueued] = useState<PendingQuestion | null>(null);
  const [queueNote, setQueueNote] = useState<string | null>(null);
  const [retryTick, setRetryTick] = useState(0);

  useEffect(() => () => controllerRef.current?.abort(), []);

  useEffect(() => {
    void pendingQuestions().then((list) => {
      if (!list[0]) return;
      setQueued(list[0]);
      setQueueNote("A saved question is waiting for the API.");
    });
  }, []);

  // Retry a stored question when connectivity returns, and keep trying every
  // 20 s while it is queued. The item is deleted only after a successful run.
  useEffect(() => {
    if (!queued || !online || loading) return;
    let cancelled = false;
    const attempt = async () => {
      try {
        setQueueNote("Retrying the saved question…");
        const result =
          queued.kind === "ask"
            ? await api.ask(queued.query, queued.mode, queued.topK)
            : await api.search(queued.query, queued.mode, queued.topK);
        if (cancelled) return;
        await removeQueued(queued.id);
        setQueued(null);
        setQueueNote(null);
        setError(null);
        setQuery(queued.query);
        setMode(queued.mode);
        setTopK(queued.topK);
        setActiveCitation(null);
        if (queued.kind === "ask") {
          setAnswer(result as AnswerResponse);
          onStatsUpdate();
        } else {
          setSearch(result as SearchResponse);
        }
        window.setTimeout(
          () => resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }),
          60,
        );
      } catch (err) {
        if (cancelled) return;
        setQueueNote(
          isTransientError(err)
            ? "Still unreachable — the question is saved and will retry."
            : err instanceof Error
              ? err.message
              : "The saved question could not be retried.",
        );
      }
    };
    const timer = window.setTimeout(attempt, 1600);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [queued, online, loading, retryTick, onStatsUpdate]);

  useEffect(() => {
    if (!queued) return;
    const timer = window.setInterval(() => setRetryTick((tick) => tick + 1), 20_000);
    return () => window.clearInterval(timer);
  }, [queued]);
  // Keep the selected-strategy pill aligned with whichever button is active,
  // including when the picker wraps to two columns on narrow screens.
  const { rect: indicator, ready: slideReady } = useSlidingIndicator(
    pickerRef,
    ".mode-button.active",
    mode,
  );

  const stepMode = (index: number, delta: number) => {
    const nextIndex = (index + delta + MODES.length) % MODES.length;
    setMode(MODES[nextIndex].id);
    requestAnimationFrame(() => {
      pickerRef.current?.querySelectorAll<HTMLButtonElement>(".mode-button")[nextIndex]?.focus();
    });
  };
  const examples = demo?.example_questions ?? [
    "What is the detection range of the TS-999?",
    "How quickly must a P1 incident be escalated?",
    "What is Northwind's stock price?",
  ];

  const run = async (kind: "ask" | "search", override?: string) => {
    const prompt = (override ?? query).trim();
    // Buttons are disabled while loading, but the Ctrl/Cmd+Enter shortcut and
    // example chips can still fire: never send the same request twice.
    if (!prompt || loading) return;
    const ticket = ++requestRef.current;
    controllerRef.current?.abort();
    const controller = new AbortController();
    controllerRef.current = controller;
    lastRunRef.current = { kind, prompt };
    setQuery(prompt);
    setLoading(kind);
    setError(null);
    setAnswer(null);
    setSearch(null);
    setActiveCitation(null);
    const reveal = () =>
      window.setTimeout(() => resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 60);
    try {
      if (kind === "ask") {
        const result = await api.ask(prompt, mode, topK, controller.signal);
        if (ticket !== requestRef.current) return;
        setAnswer(result);
        onStatsUpdate();
        reveal();
      } else {
        const result = await api.search(prompt, mode, topK, controller.signal);
        if (ticket !== requestRef.current) return;
        setSearch(result);
        reveal();
      }
      if (queued) {
        void removeQueued(queued.id);
        setQueued(null);
        setQueueNote(null);
      }
    } catch (err) {
      if (ticket !== requestRef.current) return;
      if (err instanceof ApiError && err.code === "cancelled") return;
      const message = err instanceof Error ? err.message : "The request failed.";
      setError(message);
      // A dropped connection, timeout or server error must not throw the
      // question away: keep it in IndexedDB and retry automatically.
      if (isTransientError(err)) {
        const saved = await saveQuestion({ kind, query: prompt, mode, topK });
        if (saved) {
          setQueued(saved);
          setQueueNote("Saved in this browser — retrying automatically when the API responds.");
        }
      }
    } finally {
      if (ticket === requestRef.current) setLoading(null);
    }
  };

  const verification =
    stats?.latest_evaluation?.modes?.find((item) => item.mode === "hybrid")?.citation_verification_rate;

  return (
    <>
      <section className="hero">
        <div className="hero-copy">
          <div className="eyebrow"><span className="eyebrow-line" /> Retrieval-grounded research · public demo</div>
          <h1>
            Ask better questions<br />
            of your <em>documents.</em>
          </h1>
          <p className="hero-lede">
            A hybrid retrieval system that combines exact keyword search with dense semantic
            search, fuses both with Reciprocal Rank Fusion, and refuses to answer without a
            verified quotation.
          </p>
          <div className="hero-actions">
            <button className="primary-button" onClick={() => document.getElementById("ask-box")?.scrollIntoView({ behavior: "smooth" })}>
              Try the live demo <ArrowIcon />
            </button>
            <a
              className="ghost-button"
              href="#architecture"
              onClick={(event) => {
                event.preventDefault();
                window.location.hash = "architecture";
              }}
            >
              How it works
            </a>
          </div>
          <div className="stat-row">
            <Stat value={stats?.documents ?? demo?.documents ?? "—"} label="documents" />
            <Stat value={stats?.chunks ?? demo?.chunks ?? "—"} label="contextual chunks" />
            <Stat value={4} label="retrieval modes" />
            <Stat value={verification !== undefined ? percent(verification, 0) : "—"} label="verified citations" />
          </div>
          <p className="disclaimer-line">
            <ShieldIcon width={14} height={14} /> Synthetic public corpus · no login · no API key required
          </p>
        </div>
        <PipelineCard health={health} config={config} stats={stats} />
      </section>

      <section className="ask-section" id="ask-box">
        <div className="section-heading compact">
          <div>
            <div className="eyebrow">01 · Ask the corpus</div>
            <h2>Retrieve, fuse, answer, verify.</h2>
          </div>
          <span className="section-note">Answers are grounded in retrieved passages only.</span>
        </div>

        <div className="ask-card">
          <div className="ask-composer">
            <label className="sr-only" htmlFor="question">Question</label>
            <textarea
              id="question"
              className="ask-input"
              rows={3}
              value={query}
              placeholder="Ask about the TS-999, incident response, retention, API limits…"
              onChange={(event) => setQuery(event.target.value)}
              onKeyDown={(event) => {
                if ((event.metaKey || event.ctrlKey) && event.key === "Enter") run("ask");
              }}
            />
            <div className="ask-controls">
              <div
                className="mode-picker"
                role="group"
                aria-label="Retrieval strategy"
                ref={pickerRef}
              >
                {indicator && (
                  <span
                    className={`mode-indicator ${slideReady ? "" : "settled"}`}
                    aria-hidden="true"
                    style={{
                      width: indicator.w,
                      height: indicator.h,
                      transform: `translate(${indicator.x}px, ${indicator.y}px)`,
                    }}
                  />
                )}
                {MODES.map((item, index) => (
                  <button
                    key={item.id}
                    className={`mode-button ${mode === item.id ? "active" : ""}`}
                    aria-pressed={mode === item.id}
                    onClick={() => setMode(item.id)}
                    onKeyDown={(event) => {
                      if (event.key === "ArrowRight" || event.key === "ArrowDown") {
                        event.preventDefault();
                        stepMode(index, 1);
                      } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
                        event.preventDefault();
                        stepMode(index, -1);
                      }
                    }}
                    title={demo?.mode_descriptions?.[item.id]}
                  >
                    <span>{item.label}</span>
                    <small>{item.short}</small>
                  </button>
                ))}
              </div>
              <div className="ask-submit">
                <SelectMenu
                  label="top-k"
                  ariaLabel="Number of passages to retrieve"
                  value={topK}
                  options={TOP_K_OPTIONS}
                  onChange={setTopK}
                />
                <button className="secondary-button" disabled={loading !== null || !query.trim()} onClick={() => run("search")}>
                  <SearchIcon width={16} height={16} />
                  {loading === "search" ? "Retrieving…" : "Passages"}
                </button>
                <button className="primary-button" disabled={loading !== null || !query.trim()} onClick={() => run("ask")}>
                  <SparkIcon width={16} height={16} />
                  {loading === "ask" ? "Working…" : "Ask"}
                </button>
              </div>
            </div>
            <div className="example-row">
              <span>Try:</span>
              {examples.slice(0, 4).map((example) => (
                <button key={example} className="example-chip" onClick={() => run("ask", example)} disabled={loading !== null}>
                  {example}
                </button>
              ))}
            </div>
          </div>
          <div className="mode-explainer">
            <div className="mode-explainer-label">Current strategy</div>
            <strong>{MODES.find((item) => item.id === mode)?.label}</strong>
            <p>{demo?.mode_descriptions?.[mode] ?? "Retrieval strategy selected."}</p>
            <div className="provider-lines">
              <ProviderLine label="Embeddings" value={config?.embedding_model ?? health?.embedding_model ?? "loading"} />
              <ProviderLine label="Answerer" value={answerModeLabel(config, health)} />
              <ProviderLine label="Reranker" value={config?.enable_reranker ? "cross-encoder enabled" : "disabled"} />
            </div>
          </div>
        </div>

        <div ref={resultRef} className="result-anchor">
          {queueNote && (
            <div className="inline-message warn" role="status" aria-live="polite">
              {queueNote}
            </div>
          )}
          {error && (
            <div className="error-card" role="alert">
              <AlertIcon />
              <div>
                <strong>Request failed</strong>
                <p>{error}</p>
                {lastRunRef.current && (
                  <button
                    className="secondary-button"
                    onClick={() => {
                      const last = lastRunRef.current;
                      if (last) void run(last.kind, last.prompt);
                    }}
                  >
                    <RefreshIcon width={14} height={14} /> Try again
                  </button>
                )}
              </div>
            </div>
          )}
          {loading && <LoadingCard kind={loading} />}
          {answer && (
            <AnswerView
              answer={answer}
              activeCitation={activeCitation}
              onCitationClick={setActiveCitation}
            />
          )}
          {search && !answer && <RetrievalView search={search} />}
          {!answer && !search && !loading && !error && (
            <div className="empty-state">
              <div className="empty-icon"><SearchIcon width={22} height={22} /></div>
              <div>
                <strong>Start with a question or a passage search.</strong>
                <p>
                  The answer card shows the generated or extractive response, the exact quote
                  used for every citation, and the score breakdown for each retrieved chunk.
                </p>
              </div>
            </div>
          )}
        </div>
      </section>

      <section className="explain-strip">
        <ExplainCell
          icon={<BoltIcon />}
          title="Keyword precision"
          text="BM25 catches exact identifiers such as TS-999, CVE-2026-1187 and unusual product names."
        />
        <ExplainCell
          icon={<GraphIcon />}
          title="Semantic recall"
          text="Dense vectors retrieve paraphrases even when the wording differs from the source document."
        />
        <ExplainCell
          icon={<LayersIcon />}
          title="Rank fusion"
          text="RRF combines both candidate lists by rank, so one strong retriever cannot dominate the other."
        />
        <ExplainCell
          icon={<ShieldIcon />}
          title="Verified citations"
          text="Every quote is checked as a verbatim substring of a retrieved chunk. Invented references are rejected."
        />
      </section>
    </>
  );
}

function PipelineCard({
  health,
  config,
  stats,
}: {
  health: Health | null;
  config: Config | null;
  stats: Stats | null;
}) {
  return (
    <aside className="pipeline-card">
      <div className="pipeline-card-header">
        <span className="live-label"><span className="status-dot ok" /> live pipeline</span>
        <span className="mono small">{health?.environment ?? "starting"}</span>
      </div>
      <div className="pipeline-list">
        <PipelineRow
          index="01"
          title="BM25 index"
          detail={stats?.chunks ? `${stats.chunks} chunks · exact terms` : "waiting for index"}
          tone="green"
        />
        <PipelineRow
          index="02"
          title="Dense vectors"
          detail={config?.embedding_model ?? health?.embedding_model ?? "loading"}
          tone="blue"
        />
        <PipelineRow
          index="03"
          title="RRF fusion"
          detail={config ? `k = ${config.rrf_k} · rank-based` : "waiting for config"}
          tone="amber"
        />
        <PipelineRow index="04" title="Citation verifier" detail="verbatim substring check" tone="violet" />
      </div>
      <div className="pipeline-footer">
        <div>
          <span className="mono small">ANSWER MODE</span>
          <strong>{answerModeLabel(config, health)}</strong>
        </div>
        <div>
          <span className="mono small">CORPUS</span>
          <strong>synthetic · public</strong>
        </div>
      </div>
      <div className="pipeline-note">
        <ShieldIcon width={15} height={15} />
        Retrieved text is wrapped as untrusted data. Prompt-injection attempts are flagged, not obeyed.
      </div>
    </aside>
  );
}

function PipelineRow({ index, title, detail, tone }: { index: string; title: string; detail: string; tone: string }) {
  return (
    <div className="pipeline-row">
      <span className={`pipeline-index ${tone}`}>{index}</span>
      <div>
        <strong>{title}</strong>
        <span>{detail}</span>
      </div>
      <CheckIcon width={16} height={16} className="pipeline-check" />
    </div>
  );
}

function Stat({ value, label }: { value: number | string; label: string }) {
  return (
    <div className="stat">
      <strong>{value}</strong>
      <span>{label}</span>
    </div>
  );
}

function ProviderLine({ label, value }: { label: string; value: string }) {
  return (
    <div className="provider-line">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function ExplainCell({ icon, title, text }: { icon: ReactNode; title: string; text: string }) {
  return (
    <div className="explain-cell">
      <span className="explain-icon">{icon}</span>
      <strong>{title}</strong>
      <p>{text}</p>
    </div>
  );
}

function answerModeLabel(config: Config | null, health: Health | null): string {
  const provider = health?.llm_provider ?? config?.llm_provider;
  if (!provider || provider === "extractive") return "extractive · no LLM";
  return provider;
}

/* -------------------------------------------------------------------------- */
/* Answer and retrieval                                                       */
/* -------------------------------------------------------------------------- */

function AnswerView({
  answer,
  activeCitation,
  onCitationClick,
}: {
  answer: AnswerResponse;
  activeCitation: string | null;
  onCitationClick: (id: string) => void;
}) {
  const kindLabel =
    answer.answer_kind === "llm"
      ? "LLM generated"
      : answer.answer_kind === "extractive"
        ? "Extractive · verbatim"
        : "Abstained";

  return (
    <div className={`answer-card ${answer.abstained ? "abstained" : ""}`}>
      <div className="answer-header">
        <div className="answer-badges">
          <span className={`kind-badge ${answer.answer_kind}`}>{kindLabel}</span>
          {answer.answer_kind === "extractive" && (
            <span className="subtle-badge">no language model</span>
          )}
          {answer.answer_kind === "llm" && <span className="subtle-badge">{answer.model}</span>}
          <span className="subtle-badge">{modeLabel(answer.mode)}</span>
        </div>
        <div className="answer-meta">
          <button
            type="button"
            className="ghost-button copy-answer"
            onClick={() => {
              const text = `${answer.answer}\n\n${answer.citations
                .map((c) => `[${c.source_id}] ${c.document_title} — ${c.quote}`)
                .join("\n")}`;
              void navigator.clipboard?.writeText(text).catch(() => undefined);
            }}
            title="Copy answer and citations"
          >
            <CopyIcon width={14} height={14} /> Copy
          </button>
          <span className="verified-summary">
            <CheckIcon width={14} height={14} />
            {percent(answer.citation_verification_rate, 0)} verified
          </span>
          <span className="mono small">{(answer.timings_ms.total_ms ?? 0).toFixed(0)} ms</span>
        </div>
      </div>

      {answer.injection_warnings.length > 0 && (
        <div className="warning-banner">
          <AlertIcon />
          <div>
            <strong>Prompt injection signal detected</strong>
            <p>
              {answer.injection_warnings.length} retrieved passage(s) contain instruction-like
              content. They were treated as untrusted data and never executed.
            </p>
          </div>
        </div>
      )}

      <div className="answer-body">
        <AnswerText text={answer.answer} onCitationClick={onCitationClick} />
      </div>

      {answer.abstained && (
        <div className="abstention-note">
          <ShieldIcon width={16} height={16} />
          <span>
            Abstention policy: {answer.abstention_reason ?? "insufficient context"}. The system
            does not guess when the corpus lacks evidence.
          </span>
        </div>
      )}

      {answer.citations.length > 0 && (
        <div className="citation-block">
          <div className="subsection-title">
            <span>Verified citations</span>
            <span className="mono small">{answer.citations.length} quote(s)</span>
          </div>
          <div className="citation-grid">
            {answer.citations.map((citation, index) => (
              <button
                key={`${citation.chunk_id}-${citation.index}`}
                id={`citation-${citation.source_id}`}
                className={`citation-card ${activeCitation === citation.source_id ? "active" : ""}`}
                style={{ animationDelay: `${Math.min(index * 40, 240)}ms` }}
                onClick={() => {
                  onCitationClick(citation.source_id);
                  document.getElementById(`passage-${citation.chunk_id}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
                }}
              >
                <div className="citation-top">
                  <span className="source-id">[{citation.source_id}]</span>
                  <span className="verified-chip"><CheckIcon width={12} height={12} /> verbatim</span>
                </div>
                <div className="citation-title">{citation.document_title}</div>
                <div className="citation-location">
                  {citation.page ? `p. ${citation.page}` : "text"}
                  {citation.section ? ` · ${citation.section}` : ""}
                </div>
                <blockquote>{citation.quote}</blockquote>
                <div className="citation-foot">
                  <span>substring match · 100%</span>
                  <span>{citation.filename}</span>
                </div>
              </button>
            ))}
          </div>
        </div>
      )}

      {answer.unverified_citations.length > 0 && (
        <div className="rejected-block">
          <strong>Rejected citations</strong>
          {answer.unverified_citations.map((item, index) => (
            <p key={index} className="mono small">
              {String(item.source_id ?? "?")}: {String(item.reason ?? "unverified quote")}
            </p>
          ))}
        </div>
      )}

      {answer.notes.length > 0 && (
        <div className="notes-block">
          {answer.notes.map((note, index) => (
            <p key={index}>{note}</p>
          ))}
        </div>
      )}

      <RetrievalView search={{ query: answer.question, mode: answer.mode, results: answer.retrieved, timings_ms: answer.timings_ms, total_results: answer.retrieved.length, notes: [] }} compact />
    </div>
  );
}

function AnswerText({ text, onCitationClick }: { text: string; onCitationClick: (id: string) => void }) {
  const lines = text.split("\n").filter((line) => line.trim().length > 0);
  return (
    <>
      {lines.map((line, index) => {
        const isQuote = line.trim().startsWith('"');
        return (
          <p key={index} className={isQuote ? "answer-quote" : "answer-paragraph"}>
            {renderCitationRefs(line, onCitationClick)}
          </p>
        );
      })}
    </>
  );
}

function renderCitationRefs(text: string, onClick: (id: string) => void) {
  return text.split(/(\[S\d+\])/g).map((piece, index) => {
    const match = piece.match(/^\[(S\d+)\]$/);
    if (!match) return <span key={index}>{piece}</span>;
    const source = match[1];
    return (
      <button
        key={index}
        className="cite-ref"
        onClick={() => {
          onClick(source);
          document.getElementById(`citation-${source}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
        }}
      >
        {piece}
      </button>
    );
  });
}

function RetrievalView({ search, compact = false }: { search: SearchResponse; compact?: boolean }) {
  const [expanded, setExpanded] = useState<string | null>(null);
  return (
    <div className={`retrieval-block ${compact ? "compact" : ""}`}>
      <div className="subsection-title">
        <span>Retrieved passages</span>
        <span className="mono small">
          {search.results.length} of {search.total_results} · {modeLabel(search.mode)} ·{" "}
          {(search.timings_ms.total_ms ?? 0).toFixed(1)} ms
        </span>
      </div>
      {search.notes.length > 0 && (
        <div className="notes-block"><p>{search.notes.join(" ")}</p></div>
      )}
      <div className="passage-list">
        {search.results.map((result, index) => (
          <PassageCard
            key={result.chunk_id}
            result={result}
            rank={index + 1}
            expanded={expanded === result.chunk_id}
            onToggle={() => setExpanded(expanded === result.chunk_id ? null : result.chunk_id)}
          />
        ))}
      </div>
    </div>
  );
}

function PassageCard({
  result,
  rank,
  expanded,
  onToggle,
}: {
  result: RetrievalResult;
  rank: number;
  expanded: boolean;
  onToggle: () => void;
}) {
  return (
    <article
      className={`passage-card ${result.injection_suspected ? "flagged" : ""}`}
      id={`passage-${result.chunk_id}`}
    >
      <button className="passage-head" onClick={onToggle}>
        <span className="passage-rank">{String(rank).padStart(2, "0")}</span>
        <span className="passage-main">
          <span className="passage-title">{result.document_title}</span>
          <span className="passage-meta">
            {result.page ? `p. ${result.page}` : "text"}
            {result.section ? ` · ${result.section}` : ""} · {result.chunk_id.split("::").pop()}
          </span>
        </span>
        <span className="score-stack">
          {result.bm25_rank !== null && <span className="score-pill bm25">BM25 #{result.bm25_rank}</span>}
          {result.dense_rank !== null && <span className="score-pill dense">Dense #{result.dense_rank}</span>}
          {result.rrf_score !== null && <span className="score-pill rrf">RRF {result.rrf_score.toFixed(4)}</span>}
          {result.rerank_score !== null && <span className="score-pill rerank">Rerank {result.rerank_score.toFixed(2)}</span>}
        </span>
        <ChevronIcon className={`chevron ${expanded ? "open" : ""}`} />
      </button>
      <div className="passage-badges">
        <span className="score-readout">score {result.score.toFixed(4)}</span>
        {result.exact_identifier_match && <span className="tag exact">exact identifier</span>}
        {result.injection_suspected && <span className="tag danger">injection signal</span>}
      </div>
      <p className={`passage-text ${expanded ? "expanded" : ""}`}>{result.text}</p>
      {result.text.length > 300 && (
        <button className="text-toggle" onClick={onToggle}>
          {expanded ? "Show less" : "Show full chunk"}
        </button>
      )}
    </article>
  );
}

function LoadingCard({ kind }: { kind: "ask" | "search" }) {
  return (
    <div className="loading-card">
      <div className="loading-pulse"><SparkIcon /></div>
      <div>
        <strong>{kind === "ask" ? "Retrieving and verifying evidence…" : "Searching the corpus…"}</strong>
        <p>
          {kind === "ask"
            ? "Querying BM25 and dense indexes, fusing ranks, then checking every quotation against its source."
            : "Running the selected retrieval strategy and scoring passages."}
        </p>
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Corpus page                                                                */
/* -------------------------------------------------------------------------- */

function CorpusPage({
  active,
  online,
  stats,
  onStatsUpdate,
}: {
  active: boolean;
  online: boolean;
  stats: Stats | null;
  onStatsUpdate: (force?: boolean) => void;
}) {
  // Render the cached list immediately when the tab was prefetched; the live
  // request then refreshes it in the background.
  const cachedDocuments = cachedGet<{ documents: DocumentOut[] }>("/api/documents")?.documents;
  const [documents, setDocuments] = useState<DocumentOut[]>(cachedDocuments ?? []);
  const [loading, setLoading] = useState(!cachedDocuments);
  const [refreshing, setRefreshing] = useState(false);
  const [lastLoaded, setLastLoaded] = useState<number | null>(cachedDocuments ? Date.now() : null);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [title, setTitle] = useState("");
  const [chunkSize, setChunkSize] = useState(900);
  const [chunkOverlap, setChunkOverlap] = useState(150);
  const [uploading, setUploading] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [chunkDoc, setChunkDoc] = useState<DocumentOut | null>(null);
  const [chunks, setChunks] = useState<ChunkOut[]>([]);
  const [chunkLoading, setChunkLoading] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState<DocumentOut | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [reindexingId, setReindexingId] = useState<string | null>(null);
  const [queueStalled, setQueueStalled] = useState(false);
  const [pendingUploadCount, setPendingUploadCount] = useState(0);
  const [retryingUploads, setRetryingUploads] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const cancelDeleteRef = useRef<HTMLButtonElement | null>(null);
  const uploadFlushRef = useRef(false);
  const deletedIdsRef = useRef<Set<string>>(new Set());
  const uploadedIdsRef = useRef<Set<string>>(new Set());

  const load = useCallback(async () => {
    try {
      const result = await api.documents(true);
      // Merge instead of replacing: on Vercel's stateless instances an
      // uploaded document can be missing from one instance's /tmp store,
      // which used to make it vanish a few seconds after upload. Keep any
      // locally known document that the server did not return (unless it
      // was explicitly deleted), so the current session stays consistent.
      setDocuments((current) => {
        const byId = new Map(result.documents.map((d) => [d.id, d]));
        // A document the user explicitly deleted must not come back just
        // because a stateless instance still reports it in /tmp storage.
        for (const id of deletedIdsRef.current) byId.delete(id);
        // Prefer the more complete version so a slower instance reporting
        // "queued/0 chunks" cannot regress an already-indexed document.
        const rank = (d: DocumentOut) =>
          (d.status === "indexed" ? 2 : d.status === "processing" ? 1 : 0) * 1000000 +
          (d.chunk_count || 0);
        for (const doc of current) {
          if (deletedIdsRef.current.has(doc.id)) continue;
          const serverDoc = byId.get(doc.id);
          if (!serverDoc) {
            // Keep session uploads that this instance does not have at all.
            if (uploadedIdsRef.current.has(doc.id)) byId.set(doc.id, doc);
          } else if (rank(doc) > rank(serverDoc)) {
            byId.set(doc.id, doc);
          }
        }
        // Also keep demo docs that may be missing from a partial instance.
        return Array.from(byId.values());
      });
      setError(null);
      setLastLoaded(Date.now());
      return result.documents;
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load documents.");
      return [];
    } finally {
      setLoading(false);
    }
  }, []);

  const refresh = useCallback(async () => {
    if (refreshing) return;
    setRefreshing(true);
    try {
      await load();
      onStatsUpdate(true);
    } finally {
      setRefreshing(false);
    }
  }, [load, onStatsUpdate, refreshing]);

  const refreshPending = useCallback(async () => {
    const list = await pendingUploads();
    setPendingUploadCount(list.length);
    return list;
  }, []);

  const flushUploads = useCallback(async () => {
    if (uploadFlushRef.current) return;
    const list = await refreshPending();
    if (!list.length) return;
    uploadFlushRef.current = true;
    setRetryingUploads(true);
    setError(null);
    setMessage(null);
    try {
      for (const item of list) {
        const form = new FormData();
        form.append("file", item.blob, item.filename);
        if (item.title.trim()) form.append("title", item.title);
        form.append("chunk_size", String(item.chunkSize));
        form.append("chunk_overlap", String(item.chunkOverlap));
        form.append("wait", "false");
        try {
          const result = await api.upload(form);
          await removeQueued(item.id);
          uploadedIdsRef.current.add(result.id);
          setMessage(
            result.duplicate
              ? `Duplicate detected — reused “${result.title}”.`
              : `Retried “${result.title}”. Indexing status will update below.`,
          );
        } catch (err) {
          if (isTransientError(err)) {
            setError("The API is still unreachable. The upload stays saved in this browser.");
            break;
          }
          await removeQueued(item.id);
          setError(
            `${item.title}: ${err instanceof Error ? err.message : "upload failed"}`,
          );
        }
      }
      await refreshPending();
      await load();
      onStatsUpdate(true);
    } finally {
      uploadFlushRef.current = false;
      setRetryingUploads(false);
    }
  }, [load, onStatsUpdate, refreshPending]);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    void refreshPending();
  }, [refreshPending]);

  useEffect(() => {
    if (!online || pendingUploadCount === 0 || retryingUploads) return;
    const timer = window.setTimeout(() => void flushUploads(), 1500);
    return () => window.clearTimeout(timer);
  }, [online, pendingUploadCount, retryingUploads, flushUploads]);

  // The page stays mounted while another tab is open. Close any overlay so a
  // hidden dialog cannot keep the body scroll-locked after the switch.
  useEffect(() => {
    if (active) return;
    setChunkDoc(null);
    setConfirmDelete(null);
  }, [active]);

  useEffect(() => {
    if (!chunkDoc) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") setChunkDoc(null);
    };
    document.addEventListener("keydown", onKey);
    const previous = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.removeEventListener("keydown", onKey);
      document.body.style.overflow = previous;
    };
  }, [chunkDoc]);

  useEffect(() => {
    if (!confirmDelete) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !deletingId) {
        setConfirmDelete(null);
        return;
      }
      if (event.key !== "Tab") return;
      const dialog = document.querySelector<HTMLElement>(".delete-modal");
      const focusable = dialog?.querySelectorAll<HTMLElement>(
        'button:not([disabled]), [href], input, [tabindex]:not([tabindex="-1"])',
      );
      if (!focusable || focusable.length === 0) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [confirmDelete, deletingId]);

  useEffect(() => {
    if (!confirmDelete) return;
    const previous = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    cancelDeleteRef.current?.focus();
    return () => {
      document.body.style.overflow = previous;
    };
  }, [confirmDelete]);

  const processing = documents.some((doc) => ["queued", "processing"].includes(doc.status));

  useEffect(() => {
    if (!processing) {
      setQueueStalled(false);
      return;
    }
    let ticks = 0;
    const timer = window.setInterval(async () => {
      ticks += 1;
      const latest = await load();
      onStatsUpdate();
      if (!latest.some((doc) => ["queued", "processing"].includes(doc.status))) {
        setQueueStalled(false);
        window.clearInterval(timer);
        return;
      }
      // A serverless instance can be recycled between the 202 and the
      // background task. Surface that instead of polling forever in silence.
      if (ticks >= 25) {
        setQueueStalled(true);
        window.clearInterval(timer);
      }
    }, 1200);
    return () => window.clearInterval(timer);
  }, [processing, load, onStatsUpdate]);

  const handleUpload = async (event: FormEvent) => {
    event.preventDefault();
    if (!file) {
      setError("Choose a PDF, TXT or Markdown file first.");
      return;
    }
    if (file.size > 15 * 1024 * 1024) {
      setError("File is larger than the 15 MB limit.");
      return;
    }
    if (!Number.isFinite(chunkSize) || chunkSize < 200 || chunkSize > 4000) {
      setError("Chunk size must be between 200 and 4000 characters.");
      return;
    }
    if (!Number.isFinite(chunkOverlap) || chunkOverlap < 0 || chunkOverlap >= chunkSize) {
      setError("Overlap must be 0 or more and smaller than the chunk size.");
      return;
    }
    setUploading(true);
    setError(null);
    setMessage(null);
    const form = new FormData();
    form.append("file", file);
    if (title.trim()) form.append("title", title.trim());
    form.append("chunk_size", String(chunkSize));
    form.append("chunk_overlap", String(chunkOverlap));
    form.append("wait", "false");
    try {
      const result = await api.upload(form);
      setMessage(
        result.duplicate
          ? `Duplicate detected — reused “${result.title}” instead of ingesting it again.`
          : `Queued “${result.title}”. Indexing status will update below.`,
      );
      uploadedIdsRef.current.add(result.id);
      setDocuments((current) => [
        result,
        ...current.filter((item) => item.id !== result.id),
      ]);
      setFile(null);
      setTitle("");
      if (inputRef.current) inputRef.current.value = "";
      await load();
      onStatsUpdate(true);
    } catch (err) {
      const detail = err instanceof Error ? err.message : "Upload failed.";
      if (isTransientError(err)) {
        const saved = await saveUpload({
          blob: file,
          filename: file.name,
          title: title.trim(),
          chunkSize,
          chunkOverlap,
        });
        if (saved) {
          await refreshPending();
          setFile(null);
          setTitle("");
          if (inputRef.current) inputRef.current.value = "";
          setError(
            `${detail} The file is saved in this browser and will retry automatically.`,
          );
        } else {
          setError(`${detail} It could not be saved locally either.`);
        }
      } else {
        setError(detail);
      }
    } finally {
      setUploading(false);
    }
  };

  const requestDelete = (doc: DocumentOut) => {
    if (doc.is_demo) {
      setMessage(null);
      setError("Demo documents are read-only. Upload your own file to delete it.");
      return;
    }
    setMessage(null);
    setError(null);
    setDeleteError(null);
    setConfirmDelete(doc);
  };

  const remove = async () => {
    if (!confirmDelete) return;
    const doc = confirmDelete;
    setDeletingId(doc.id);
    setDeleteError(null);
    try {
      await api.deleteDocument(doc.id);
      deletedIdsRef.current.add(doc.id);
      uploadedIdsRef.current.delete(doc.id);
      setDocuments((current) => current.filter((item) => item.id !== doc.id));
      if (chunkDoc?.id === doc.id) setChunkDoc(null);
      setConfirmDelete(null);
      setMessage(`Deleted “${doc.title}”.`);
      await load();
      onStatsUpdate(true);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Delete failed.";
      if (/not found/i.test(msg)) {
        deletedIdsRef.current.add(doc.id);
        uploadedIdsRef.current.delete(doc.id);
        setDocuments((current) => current.filter((item) => item.id !== doc.id));
        if (chunkDoc?.id === doc.id) setChunkDoc(null);
        setConfirmDelete(null);
        setMessage(`“${doc.title}” is no longer available on this server instance.`);
      } else {
        setDeleteError(msg);
      }
    } finally {
      setDeletingId(null);
    }
  };

  const reindex = async (doc: DocumentOut) => {
    if (doc.status === "queued" || doc.status === "processing") {
      setMessage(null);
      setError("This document is still indexing. Wait for it to finish before re-indexing.");
      return;
    }
    setMessage(null);
    setError(null);
    setReindexingId(doc.id);
    try {
      // Synchronous on the server so the retry cannot be dropped with the
      // function instance, which is how a document gets stuck at "queued".
      const updated = await api.reindex(doc.id);
      if (updated.status === "failed") {
        setError(updated.error ?? "Re-index failed. The source file may be missing.");
      } else {
        setMessage(`Re-indexed “${doc.title}” (${updated.chunk_count} chunks).`);
      }
      await load();
      onStatsUpdate(true);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Re-index failed.";
      if (/not found/i.test(msg)) {
        setDocuments((current) => current.filter((item) => item.id !== doc.id));
        setError(`“${doc.title}” is not available on this server instance. Refresh the page to reset.`);
      } else {
        setError(msg);
      }
    } finally {
      setReindexingId(null);
    }
  };

  const openChunks = async (doc: DocumentOut) => {
    setMessage(null);
    setError(null);
    setChunks([]);
    setChunkDoc(doc);
    setChunkLoading(true);
    try {
      const result = await api.chunks(doc.id);
      setChunks(result.chunks);
    } catch (err) {
      setChunkDoc(null);
      setError(err instanceof Error ? err.message : "Could not load chunks.");
    } finally {
      setChunkLoading(false);
    }
  };

  return (
    <section className="page-section">
      <div className="page-heading">
        <div>
          <div className="eyebrow">02 · Public corpus</div>
          <h1>Documents, chunks, provenance.</h1>
          <p>
            The recruiter demo starts with 14 synthetic documents. Upload your own PDF, TXT or
            Markdown file — no account required. Uploads stay private to this browser session,
            and duplicate content is detected by SHA-256.
          </p>
        </div>
        <div className="corpus-stat-card">
          <span className="mono small">LIVE INDEX</span>
          <div className="corpus-numbers">
            <div><strong>{documents.length}</strong><span>documents</span></div>
            <div><strong>{documents.reduce((sum, d) => sum + (d.chunk_count || 0), 0) || "—"}</strong><span>chunks</span></div>
            <div><strong>{documents.filter((d) => d.status === "indexed").length}</strong><span>indexed</span></div>
          </div>
        </div>
      </div>

      <div className="corpus-grid">
        <form className="upload-card" onSubmit={handleUpload}>
          <div className="card-heading">
            <div>
              <span className="mono small">ADD A DOCUMENT</span>
              <h2>Upload & index</h2>
            </div>
            <UploadIcon />
          </div>
          <label
            className={`dropzone ${dragging ? "dragging" : ""} ${file ? "has-file" : ""}`}
            onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDragging(false);
              const dropped = event.dataTransfer.files?.[0];
              if (dropped) {
                setFile(dropped);
                if (!title) setTitle(dropped.name.replace(/\.[^.]+$/, ""));
              }
            }}
          >
            <input
              ref={inputRef}
              type="file"
              accept=".pdf,.txt,.md,.markdown"
              onChange={(event) => {
                const selected = event.target.files?.[0] ?? null;
                setFile(selected);
                if (selected && !title) setTitle(selected.name.replace(/\.[^.]+$/, ""));
              }}
            />
            <span className="dropzone-icon"><FileIcon width={22} height={22} /></span>
            <strong>{file ? file.name : "Drop a file or click to browse"}</strong>
            <span>{file ? formatBytes(file.size) : "PDF, TXT or Markdown · up to 15 MB"}</span>
          </label>
          <label className="field">
            <span>Display title</span>
            <input value={title} onChange={(event) => setTitle(event.target.value)} placeholder="e.g. 2026 Safety Handbook" />
          </label>
          <div className="two-fields">
            <label className="field">
              <span>Chunk size</span>
              <input type="number" min={200} max={4000} step={50} value={chunkSize} onChange={(event) => setChunkSize(Number(event.target.value))} />
            </label>
            <label className="field">
              <span>Overlap</span>
              <input type="number" min={0} max={1000} step={10} value={chunkOverlap} onChange={(event) => setChunkOverlap(Number(event.target.value))} />
            </label>
          </div>
          <button className="primary-button full" type="submit" disabled={uploading || !file}>
            <UploadIcon width={16} height={16} />
            {uploading ? "Queueing…" : "Upload and index"}
          </button>
          <p className="form-note">
            Uploads stay scoped to this browser session and may be lost if Vercel recycles the
            function; the demo corpus is public. Scanned PDFs without a text layer are rejected
            honestly; OCR is not enabled.
          </p>
        </form>

        <div className="document-panel">
          <div className="document-panel-head">
            <div>
              <span className="mono small">INDEXED COLLECTION</span>
              <h2>Documents</h2>
            </div>
            <div className="document-panel-actions">
              <span className="refresh-stamp" role="status" aria-live="polite">
                {lastLoaded ? `updated ${new Date(lastLoaded).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" })}` : "not loaded yet"}
              </span>
              <button
                className="icon-text-button"
                onClick={() => void refresh()}
                disabled={refreshing || loading}
                aria-busy={refreshing}
              >
                <RefreshIcon
                  className={refreshing ? "spinning" : ""}
                  width={15}
                  height={15}
                />
                {refreshing ? "Refreshing…" : "Refresh"}
              </button>
            </div>
          </div>
          {message && <div className="inline-message success" role="status" aria-live="polite">{message}</div>}
          {error && <div className="inline-message error" role="alert">{error}</div>}
          {pendingUploadCount > 0 && (
            <div className="inline-message warn" role="status">
              {pendingUploadCount} upload{pendingUploadCount === 1 ? "" : "s"} saved in this
              browser.{" "}
              <button
                className="link-button"
                onClick={() => void flushUploads()}
                disabled={retryingUploads || !online}
              >
                {retryingUploads
                  ? "Retrying…"
                  : online
                    ? "Retry now"
                    : "Waiting for the API"}
              </button>
            </div>
          )}
          {queueStalled && (
            <div className="inline-message warn" role="status">
              Indexing is taking longer than expected. The host may have recycled the worker —
              use <strong>Refresh</strong>, or delete and re-upload the file.
            </div>
          )}
          {loading ? (
            <div className="skeleton-list">{[1, 2, 3].map((item) => <div key={item} className="skeleton-row" />)}</div>
          ) : (
            <div className="document-list">
              {documents.map((doc) => (
                <DocumentCard
                  key={doc.id}
                  doc={doc}
                  deleting={deletingId === doc.id}
                  reindexing={reindexingId === doc.id}
                  onDelete={requestDelete}
                  onReindex={reindex}
                  onChunks={openChunks}
                />
              ))}
              {documents.length === 0 && (
                <div className="empty-state small">
                  <FileIcon />
                  <div><strong>No documents yet.</strong><p>Upload one to start indexing.</p></div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {chunkDoc && (
        <div className="modal-backdrop" onClick={() => setChunkDoc(null)}>
          <div
            className="modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="chunk-modal-title"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="modal-head">
              <div>
                <span className="mono small">CHUNKS</span>
                <h2 id="chunk-modal-title">{chunkDoc.title}</h2>
              </div>
              <button
                className="icon-button"
                aria-label="Close chunks"
                onClick={() => setChunkDoc(null)}
              >
                <CloseIcon />
              </button>
            </div>
            {chunkLoading ? (
              <p className="muted">Loading chunks…</p>
            ) : (
              <div className="chunk-list">
                {chunks.map((chunk) => (
                  <div className="chunk-card" key={chunk.id}>
                    <div className="chunk-head">
                      <span className="mono small">{chunk.id.split("::").pop()}</span>
                      <span>{chunk.page ? `p. ${chunk.page}` : "text"}{chunk.section ? ` · ${chunk.section}` : ""}</span>
                      <span>{chunk.token_count} tokens</span>
                      {chunk.injection_suspected && <span className="tag danger">injection signal</span>}
                    </div>
                    <p>{chunk.text}</p>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {confirmDelete && (
        <div
          className="modal-backdrop"
          onClick={() => {
            if (!deletingId) setConfirmDelete(null);
          }}
        >
          <div
            className="modal delete-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="delete-modal-title"
            aria-describedby="delete-modal-description"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="modal-head">
              <div>
                <span className="mono small">DELETE DOCUMENT</span>
                <h2 id="delete-modal-title">Remove “{confirmDelete.title}”?</h2>
              </div>
              <button
                className="icon-button"
                aria-label="Close delete dialog"
                onClick={() => setConfirmDelete(null)}
                disabled={Boolean(deletingId)}
              >
                <CloseIcon />
              </button>
            </div>
            <p id="delete-modal-description" className="delete-warning">
              This permanently removes the document, its{" "}
              <strong>{confirmDelete.chunk_count} chunk{confirmDelete.chunk_count === 1 ? "" : "s"}</strong>,
              and its vectors from the index. This cannot be undone.
            </p>
            {deleteError && (
              <div className="inline-message error" role="alert">{deleteError}</div>
            )}
            <div className="modal-actions">
              <button
                ref={cancelDeleteRef}
                className="secondary-button"
                onClick={() => setConfirmDelete(null)}
                disabled={Boolean(deletingId)}
              >
                Cancel
              </button>
              <button
                className="danger-button"
                onClick={remove}
                disabled={Boolean(deletingId)}
                aria-busy={Boolean(deletingId)}
              >
                <TrashIcon width={15} height={15} />
                {deletingId ? "Deleting…" : "Delete document"}
              </button>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}

function DocumentCard({
  doc,
  deleting,
  reindexing,
  onDelete,
  onReindex,
  onChunks,
}: {
  doc: DocumentOut;
  deleting: boolean;
  reindexing: boolean;
  onDelete: (doc: DocumentOut) => void;
  onReindex: (doc: DocumentOut) => void;
  onChunks: (doc: DocumentOut) => void;
}) {
  const busy = doc.status === "queued" || doc.status === "processing";
  const locked = busy || deleting || reindexing;
  return (
    <article
      className={`document-card ${deleting ? "deleting" : ""} ${reindexing ? "reindexing" : ""}`}
      aria-busy={deleting || reindexing}
    >
      <div className="document-icon"><FileIcon width={18} height={18} /><span>{doc.file_type.toUpperCase()}</span></div>
      <div className="document-main">
        <div className="document-title-row">
          <strong>{doc.title}</strong>
          {doc.is_demo && <span className="tag demo">demo</span>}
          <span className={`status-badge ${doc.status}`}>{doc.status}</span>
        </div>
        <div className="document-meta">
          <span>{doc.filename}</span>
          <span>{formatBytes(doc.size_bytes)}</span>
          <span>{doc.chunk_count} chunks</span>
          {doc.page_count ? <span>{doc.page_count} pages</span> : null}
          <span>{formatDate(doc.created_at)}</span>
        </div>
        {deleting && <p className="document-deleting" role="status">Deleting document and its chunks…</p>}
        {reindexing && (
          <p className="document-deleting" role="status">
            Re-indexing in this request — keep this tab open…
          </p>
        )}
        {(doc.status === "processing" || reindexing) && (
          <div className={`progress-track ${reindexing ? "indeterminate" : ""}`}>
            <span style={{ width: reindexing ? undefined : `${doc.progress}%` }} />
          </div>
        )}
        {doc.error && (
          <div className="document-error-row">
            <p className="document-error">{doc.error}</p>
            <button className="link-button" onClick={() => onReindex(doc)} disabled={deleting}>
              Retry indexing
            </button>
          </div>
        )}
        {doc.extraction_notes && <p className="document-note">{doc.extraction_notes}</p>}
      </div>
      <div className="document-actions">
        <button
          className="icon-button small"
          title="View chunks"
          aria-label="View chunks"
          onClick={() => onChunks(doc)}
          disabled={deleting || reindexing}
        >
          <LayersIcon width={15} height={15} />
        </button>
        <button
          className="icon-button small"
          title={
            reindexing
              ? "Re-indexing in progress"
              : busy
                ? "Wait for indexing to finish before re-indexing"
                : doc.status === "failed"
                  ? "Retry indexing"
                  : "Re-index"
          }
          aria-label={doc.status === "failed" ? "Retry indexing" : "Re-index document"}
          onClick={() => onReindex(doc)}
          disabled={locked}
        >
          <RefreshIcon className={reindexing ? "spinning" : ""} width={15} height={15} />
        </button>
        {!doc.is_demo && (
          <button
            className="icon-button small danger"
            title="Delete"
            aria-label="Delete document"
            onClick={() => onDelete(doc)}
            disabled={deleting || reindexing}
          >
            <TrashIcon width={15} height={15} />
          </button>
        )}
      </div>
    </article>
  );
}

/* -------------------------------------------------------------------------- */
/* Evaluation page                                                            */
/* -------------------------------------------------------------------------- */

function EvaluationPage({ stats }: { stats?: Stats | null }) {
  const cachedEvaluation = cachedGet<Evaluation>("/api/evaluation");
  const [evaluation, setEvaluation] = useState<Evaluation | null>(cachedEvaluation ?? null);
  const [loading, setLoading] = useState(!cachedEvaluation);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    setLoading(true);
    setError(null);
    return api
      .evaluation(true)
      .then((value) => setEvaluation(value))
      .catch((err) =>
        setError(err instanceof Error ? err.message : "Could not load evaluation."),
      )
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    void load();
  }, [load, stats]);

  const best = useMemo(() => evaluation?.modes?.find((mode) => mode.mode === (evaluation.best_mode ?? "hybrid_rerank")), [evaluation]);

  return (
    <section className="page-section">
      <div className="page-heading">
        <div>
          <div className="eyebrow">03 · Measured, not claimed</div>
          <h1>Retrieval evaluation.</h1>
          <p>
            A reproducible 48-question golden set runs against the synthetic demo corpus.
            Expected chunk IDs were generated from the actual indexed chunks; the script writes
            the results you see below.
          </p>
        </div>
        <div className="eval-badge-card">
          <GraphIcon />
          <span className="mono small">DATASET</span>
          <strong>{evaluation?.dataset_size ?? "—"}</strong>
          <span>questions</span>
        </div>
      </div>

      {error && (
        <div className="error-card">
          <AlertIcon />
          <div>
            <strong>Evaluation unavailable</strong>
            <p>{error}</p>
            <button className="secondary-button" onClick={() => void load()} disabled={loading}>
              <RefreshIcon width={14} height={14} className={loading ? "spinning" : ""} />
              {loading ? "Retrying…" : "Retry"}
            </button>
          </div>
        </div>
      )}

      {loading && !evaluation && (
        <div className="loading-card" role="status">
          <div className="loading-pulse"><GraphIcon /></div>
          <div>
            <strong>Loading evaluation results…</strong>
            <p>Reading the committed 48-question run against the synthetic corpus.</p>
          </div>
        </div>
      )}

      {evaluation && !evaluation.available && (
        <div className="empty-state">
          <GraphIcon width={22} height={22} />
          <div>
            <strong>No evaluation results are committed yet.</strong>
            <p>Run <code>cd backend && python -m evaluation.run_evaluation</code> to generate them.</p>
          </div>
        </div>
      )}

      {evaluation?.available && (
        <>
          <div className="eval-summary">
            <SummaryCell label="Corpus" value={evaluation.corpus_type} />
            <SummaryCell label="Questions" value={`${evaluation.answerable_questions ?? 40} answerable · ${evaluation.unanswerable_questions ?? 8} unanswerable`} />
            <SummaryCell label="Embeddings" value={evaluation.embedding_model ?? "—"} />
            <SummaryCell label="Answer mode" value={evaluation.answer_mode ?? "—"} />
            <SummaryCell label="Best mode" value={modeLabel(evaluation.best_mode ?? "hybrid_rerank")} />
            <SummaryCell label="Generated" value={formatDate(evaluation.generated_at)} />
          </div>

          <div className="eval-mode-grid">
            {evaluation.modes.map((mode) => (
              <div className={`eval-mode-card ${mode.mode === evaluation.best_mode ? "best" : ""}`} key={mode.mode}>
                <div className="eval-mode-head">
                  <div>
                    <span className="mono small">{mode.mode.toUpperCase()}</span>
                    <h3>{mode.label}</h3>
                  </div>
                  {mode.mode === evaluation.best_mode && <span className="tag best">best MRR</span>}
                </div>
                <div className="eval-hero-metric">
                  <strong>{percent(mode.recall_at_5, 1)}</strong>
                  <span>Recall@5</span>
                </div>
                <MetricBar label="Hit rate@5" value={mode.hit_rate_at_5} />
                <MetricBar label="MRR" value={mode.mrr} />
                <MetricBar label="Citation verified" value={mode.citation_verification_rate} />
                <MetricBar label="Answer accuracy" value={mode.answer_accuracy} />
                <div className="eval-foot">
                  <span>{mode.mean_latency_ms.toFixed(0)} ms mean</span>
                  <span>{mode.p95_latency_ms.toFixed(0)} ms p95</span>
                </div>
              </div>
            ))}
          </div>

          <div className="table-card">
            <div className="card-heading">
              <div>
                <span className="mono small">FULL RESULTS</span>
                <h2>Four retrieval strategies</h2>
              </div>
              <span className="mono small">synthetic corpus · {evaluation.dataset_size} queries</span>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Strategy</th>
                    <th>Recall@5</th>
                    <th>Hit@5</th>
                    <th>MRR</th>
                    <th>Citation</th>
                    <th>Answer</th>
                    <th>Abstain (unanswerable)</th>
                    <th>False abstain</th>
                    <th>Latency</th>
                  </tr>
                </thead>
                <tbody>
                  {evaluation.modes.map((mode) => (
                    <tr key={mode.mode}>
                      <td><strong>{mode.label}</strong></td>
                      <td>{mode.recall_at_5.toFixed(3)}</td>
                      <td>{mode.hit_rate_at_5.toFixed(3)}</td>
                      <td>{mode.mrr.toFixed(3)}</td>
                      <td>{percent(mode.citation_verification_rate)}</td>
                      <td>{percent(mode.answer_accuracy)}</td>
                      <td>{percent(mode.abstention_rate_unanswerable)}</td>
                      <td>{percent(mode.false_abstention_rate)}</td>
                      <td>{mode.mean_latency_ms.toFixed(0)} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="eval-notes">
            <div className="card-heading">
              <div>
                <span className="mono small">READ THIS BEFORE QUOTING NUMBERS</span>
                <h2>Method & limitations</h2>
              </div>
            </div>
            <ul>
              {evaluation.notes.map((note, index) => <li key={index}>{note}</li>)}
            </ul>
            <p>
              These are results on a small, deliberately clean synthetic corpus. They demonstrate
              that the pipeline and harness work; they are not a claim about performance on
              arbitrary enterprise documents. A production evaluation needs domain-specific
              questions, adversarial negatives and human relevance judgments.
            </p>
          </div>

          {best && (
            <div className="best-callout">
              <SparkIcon />
              <div>
                <strong>What the numbers say</strong>
                <p>
                  On this corpus, BM25 and dense retrieval are both strong. RRF raises MRR by
                  combining their rankings, and the cross-encoder pushes the first relevant chunk
                  to rank 1 for every answerable question. Reranking costs roughly{" "}
                  {Math.max(1, Math.round(best.mean_latency_ms / Math.max(1, evaluation.modes[2]?.mean_latency_ms ?? 1)))}×
                  the latency of plain RRF, which is the central trade-off.
                </p>
              </div>
            </div>
          )}
        </>
      )}
    </section>
  );
}

function SummaryCell({ label, value }: { label: string; value: string }) {
  return (
    <div className="summary-cell">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function MetricBar({ label, value }: { label: string; value: number }) {
  return (
    <div className="metric-bar">
      <div><span>{label}</span><strong>{percent(value, 1)}</strong></div>
      <div className="metric-track"><span style={{ width: `${Math.max(2, value * 100)}%` }} /></div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Architecture page                                                          */
/* -------------------------------------------------------------------------- */

function ArchitecturePage({ config, stats }: { config: Config | null; stats: Stats | null }) {
  return (
    <section className="page-section">
      <div className="page-heading">
        <div>
          <div className="eyebrow">04 · Architecture</div>
          <h1>Why two retrievers beat one.</h1>
          <p>
            BM25 is precise on identifiers and rare terms. Dense retrieval handles paraphrase.
            RRF makes their ranks comparable. A verifier makes the final answer auditable.
          </p>
        </div>
        <div className="stack-card">
          <span className="mono small">STACK</span>
          <div className="stack-tags">
            <span>FastAPI</span><span>SQLite</span><span>Chroma</span><span>bm25s</span>
            <span>Sentence Transformers</span><span>React</span>
          </div>
        </div>
      </div>

      <div className="pipeline-diagram">
        {[
          ["Upload", "PDF · TXT · MD"],
          ["Extract", "pages + sections"],
          ["Chunk", `${config?.default_chunk_size ?? 900} chars · ${config?.default_chunk_overlap ?? 150} overlap`],
          ["Index", "BM25 + vectors"],
          ["Retrieve", "BM25 ∥ dense"],
          ["Fuse", `RRF k=${config?.rrf_k ?? 60}`],
          ["Rerank", "cross-encoder"],
          ["Answer", "extractive / LLM"],
          ["Verify", "verbatim quotes"],
        ].map(([title, subtitle], index) => (
          <div className="diagram-step" key={title}>
            <div className="diagram-index">{String(index + 1).padStart(2, "0")}</div>
            <strong>{title}</strong>
            <span>{subtitle}</span>
            {index < 8 && <ArrowIcon className="diagram-arrow" width={14} height={14} />}
          </div>
        ))}
      </div>

      <div className="arch-grid">
        <ArchCard title="BM25 — lexical precision" tone="green">
          <p>
            A maintained <code>bm25s</code> index scores chunks by term frequency and inverse
            document frequency. Custom tokenization preserves codes such as <code>TS-999</code>{" "}
            and <code>CVE-2026-1187</code> instead of splitting them into meaningless pieces.
          </p>
        </ArchCard>
        <ArchCard title="Dense — semantic recall" tone="blue">
          <p>
            <code>{config?.embedding_model ?? "BAAI/bge-small-en-v1.5"}</code> embeds
            contextualized chunks and the query. Cosine similarity in Chroma retrieves passages
            that mean the same thing even when they use different words.
          </p>
        </ArchCard>
        <ArchCard title="RRF — rank fusion" tone="amber">
          <p>
            Reciprocal Rank Fusion adds <code>1 / (k + rank)</code> for each retriever. It needs
            no score normalization and prevents a single over-confident ranker from dominating.
          </p>
          <div className="formula">score(d) = Σ 1 / (60 + rank_i(d))</div>
        </ArchCard>
        <ArchCard title="Reranking — optional precision" tone="violet">
          <p>
            The top RRF candidates are re-scored by a cross-encoder that sees the query and chunk
            together. It improves ordering, but costs ~10× more latency, so it is a selectable
            mode rather than the default.
          </p>
        </ArchCard>
        <ArchCard title="Contextual chunks — provenance" tone="green">
          <p>
            Each chunk carries a document title, section path, page number and stable chunk ID.
            The prefix is indexed with the chunk; citations always point back to the raw text.
          </p>
        </ArchCard>
        <ArchCard title="Citation verification — no invented quotes" tone="blue">
          <p>
            The model must return JSON with exact quotes. The server normalizes whitespace and
            checks each quote as a substring of the cited retrieved chunk. Failed quotes are
            rejected and surfaced; if none survive, the answer is withheld.
          </p>
        </ArchCard>
        <ArchCard title="Prompt-injection defense" tone="amber">
          <p>
            Retrieved text is wrapped in <code>&lt;untrusted_document&gt;</code> blocks and the
            system prompt forbids following instructions inside them. Pattern detection flags
            “ignore previous instructions”, prompt-extraction and role-change attempts.
          </p>
        </ArchCard>
        <ArchCard title="Honest answer modes" tone="violet">
          <p>
            The deployed demo answers with <strong>{config?.answer_mode ?? "extractive"}</strong>.{" "}
            Generated answers must quote retrieved text verbatim; if the provider fails or a quote
            fails verification, the app falls back to a labelled extractive answer or abstains.
            It never presents a template as a model answer.
          </p>
        </ArchCard>
      </div>

      <div className="ops-grid">
        <div className="ops-card">
          <div className="card-heading">
            <div><span className="mono small">PUBLIC API</span><h2>Endpoints</h2></div>
            <DocsIcon />
          </div>
          <div className="endpoint-list">
            {[
              ["GET", "/api/health", "Liveness, index counts and provider status"],
              ["GET", "/api/documents", "Corpus metadata and ingestion status"],
              ["POST", "/api/documents/upload", "PDF/TXT/MD upload with chunk settings"],
              ["POST", "/api/search", "BM25, dense, hybrid or reranked retrieval"],
              ["POST", "/api/ask", "Grounded answer + verified citations"],
              ["GET", "/api/evaluation", "Committed evaluation results"],
              ["GET", "/api/admin/snapshot", "Export the corpus as portable JSON (admin)"],
              ["POST", "/api/admin/snapshot", "Restore a corpus snapshot (admin)"],
              ["GET", "/docs", "Interactive OpenAPI documentation"],
            ].map(([method, path, description]) => (
              <div className="endpoint-row" key={path}>
                <span className={`method ${method.toLowerCase()}`}>{method}</span>
                <code>{path}</code>
                <span>{description}</span>
              </div>
            ))}
          </div>
        </div>
        <div className="ops-card">
          <div className="card-heading">
            <div><span className="mono small">RUNTIME</span><h2>Deployment shape</h2></div>
            <ShieldIcon />
          </div>
          <div className="runtime-list">
            <RuntimeRow label="Frontend + API" value="one FastAPI origin · SPA static build" />
            <RuntimeRow label="Metadata" value="SQLite in function scratch space (ephemeral on Vercel)" />
            <RuntimeRow label="Vectors" value="Chroma in function scratch space, rebuilt from chunks" />
            <RuntimeRow
              label="Durability"
              value={
                config?.persistence?.snapshot_configured
                  ? "snapshot file restored at startup"
                  : "admin snapshot export / restore"
              }
            />
            <RuntimeRow
              label="Rate limiting"
              value={
                config?.persistence?.rate_limit_backend === "redis"
                  ? "shared counters (Redis)"
                  : "per-instance memory window"
              }
            />
            <RuntimeRow label="Embeddings" value={stats?.embedding_model ?? config?.embedding_model ?? "sentence transformers"} />
            <RuntimeRow label="Answer model" value={config?.answer_mode ?? "extractive fallback"} />
            <RuntimeRow label="Secrets" value="server environment variables only" />
            <RuntimeRow label="Transport" value="HTTPS · CORS restricted to configured origins" />
          </div>
        </div>
      </div>
    </section>
  );
}

function ArchCard({ title, tone, children }: { title: string; tone: string; children: ReactNode }) {
  return (
    <article className={`arch-card ${tone}`}>
      <h3>{title}</h3>
      {children}
    </article>
  );
}

function RuntimeRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="runtime-row">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Footer                                                                     */
/* -------------------------------------------------------------------------- */

function Footer({
  config,
  onOpenPanel,
}: {
  config: Config | null;
  onOpenPanel: (tab: PanelTab) => void;
}) {
  return (
    <footer className="footer">
      <div>
        <div className="footer-brand"><LayersIcon width={18} height={18} /> Hybrid RAG Research Assistant</div>
        <p>
          A portfolio project for retrieval engineering. The corpus is synthetic and public;
          no employer, customer or personal data is used.
        </p>
      </div>
      <div className="footer-links">
        <button className="footer-link" onClick={() => onOpenPanel("endpoints")}>
          API reference <ChevronIcon width={13} height={13} />
        </button>
        <button className="footer-link" onClick={() => onOpenPanel("health")}>
          Health <ChevronIcon width={13} height={13} />
        </button>
        <a href="https://github.com/Mayank21222/hybrid-rag-research-assistant" target="_blank" rel="noreferrer">
          GitHub <ExternalIcon width={13} height={13} />
        </a>
      </div>
      <div className="footer-meta mono small">
        v{config?.version ?? "1.0.0"} · answer mode: {config?.answer_mode ?? "extractive"} ·{" "}
        {config?.embedding_model ?? "bge-small-en-v1.5"}
      </div>
    </footer>
  );
}

/* -------------------------------------------------------------------------- */
/* API / health panel                                                         */
/* -------------------------------------------------------------------------- */

const ENDPOINTS: Array<[string, string, string]> = [
  ["GET", "/api/health", "Liveness, index counts, provider status"],
  ["GET", "/api/config", "Effective retrieval and model configuration"],
  ["GET", "/api/stats", "Corpus counts, limits and latest evaluation"],
  ["GET", "/api/demo", "Example questions and strategy descriptions"],
  ["POST", "/api/search", "BM25, dense, hybrid or reranked retrieval"],
  ["POST", "/api/ask", "Grounded answer with verified citations"],
  ["GET", "/api/documents", "Corpus metadata and ingestion status"],
  ["POST", "/api/documents/upload", "PDF/TXT/MD upload with chunk settings"],
  ["GET", "/api/evaluation", "Committed 48-question evaluation results"],
  ["GET", "/api/evaluation/dataset", "The 48-question golden set"],
  ["GET", "/api/documents/{id}/chunks", "Contextual chunks and stored metadata"],
  ["GET", "/api/admin/snapshot", "Export the corpus as portable JSON (admin)"],
  ["POST", "/api/admin/snapshot", "Restore a corpus snapshot (admin)"],
  ["POST", "/api/admin/gc", "Remove expired uploads and stale vectors (admin)"],
  ["GET", "/docs", "Interactive OpenAPI documentation"],
];

const CHECK_LABELS: Record<string, string> = {
  database: "Database",
  bm25: "BM25 index",
  vector_store: "Vector store",
  vector_count_matches_sqlite: "Vector count matches SQLite",
  demo_corpus_indexed: "Demo corpus indexed",
};

function humanise(key: string): string {
  return (
    CHECK_LABELS[key] ??
    key.replace(/_/g, " ").replace(/\b\w/g, (char) => char.toUpperCase())
  );
}

function statusLabel(status?: string): string {
  if (status === "ok") return "Operational";
  if (status === "degraded") return "Degraded";
  if (status === "error") return "Error";
  return "Connecting";
}

function formatUptime(seconds?: number): string {
  if (seconds === undefined) return "—";
  const total = Math.max(0, Math.round(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hours) return `${hours}h ${minutes}m`;
  if (minutes) return `${minutes}m ${secs}s`;
  return `${secs}s`;
}

function ApiPanel({
  initialTab,
  onClose,
  health,
  config,
  stats,
  onRefresh,
}: {
  initialTab: PanelTab;
  onClose: () => void;
  health: Health | null;
  config: Config | null;
  stats: Stats | null;
  onRefresh: () => Promise<unknown>;
}) {
  const [tab, setTab] = useState<PanelTab>(initialTab);
  const [raw, setRaw] = useState(false);
  const [copied, setCopied] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [checkedAt, setCheckedAt] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const closeRef = useRef<HTMLButtonElement | null>(null);
  const panelRef = useRef<HTMLElement | null>(null);
  const tabsRef = useRef<HTMLDivElement | null>(null);
  const { rect: tabIndicator, ready: tabSlideReady } = useSlidingIndicator(
    tabsRef,
    ".panel-tab.active",
    tab,
  );

  useEffect(() => {
    if (window.matchMedia("(pointer: fine)").matches) {
      closeRef.current?.focus();
    }
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
        return;
      }
      if (event.key !== "Tab") return;
      const focusable = panelRef.current?.querySelectorAll<HTMLElement>(
        'a[href], button:not([disabled]), input, select, textarea, [tabindex]:not([tabindex="-1"])',
      );
      if (!focusable || focusable.length === 0) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      } else if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      }
    };
    document.addEventListener("keydown", onKey);
    const previous = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.removeEventListener("keydown", onKey);
      document.body.style.overflow = previous;
    };
  }, [onClose]);

  const refresh = async () => {
    if (refreshing) return;
    setRefreshing(true);
    setError(null);
    try {
      const ok = await onRefresh();
      if (ok === false) {
        setError("The API did not answer. It may be starting up — retry in a moment.");
      } else {
        setCheckedAt(Date.now());
      }
    } catch (err) {
      setError(
        err instanceof ApiError ? err.message : "Health check failed. Please retry.",
      );
    } finally {
      setRefreshing(false);
    }
  };

  useEffect(() => {
    void refresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const rawText = JSON.stringify(health, null, 2);
  const copy = async () => {
    const fallback = () => {
      const area = document.createElement("textarea");
      area.value = rawText;
      area.setAttribute("readonly", "");
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      const copiedOk = document.execCommand("copy");
      area.remove();
      return copiedOk;
    };
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(rawText);
      } else if (!fallback()) {
        throw new Error("copy blocked");
      }
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      setError("Clipboard access was blocked by the browser.");
    }
  };

  const checks = Object.entries(health?.checks ?? {}).filter(
    ([, value]) => typeof value === "boolean",
  ) as Array<[string, boolean]>;
  const notes = Array.isArray(health?.checks?.startup_notes)
    ? (health.checks.startup_notes as string[])
    : [];
  const limits = (stats?.limits ?? {}) as {
    rate_limit_per_minute?: number;
    rate_limit_backend?: string;
    max_upload_mb?: number;
    upload_ttl_hours?: number;
    snapshot_configured?: boolean;
  };

  return (
    <div
      className="panel-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <aside
        className="side-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="api-panel-title"
        ref={panelRef}
      >
        <header className="panel-header">
          <div>
            <span className="panel-kicker mono">LIVE SYSTEM</span>
            <h2 id="api-panel-title">
              {tab === "health" ? "API health" : "API reference"}
            </h2>
            <p>
              {tab === "health"
                ? "A readable view of the running service instead of raw JSON."
                : "Every endpoint used by this interface, served by the same FastAPI app."}
            </p>
          </div>
          <button ref={closeRef} className="icon-button" onClick={onClose} aria-label="Close panel">
            <CloseIcon />
          </button>
        </header>

        <div className="panel-tabs" role="tablist" aria-label="API panel sections" ref={tabsRef}>
          {tabIndicator && (
            <span
              className={`panel-tab-indicator ${tabSlideReady ? "" : "settled"}`}
              aria-hidden="true"
              style={{
                width: tabIndicator.w,
                height: tabIndicator.h,
                transform: `translate(${tabIndicator.x}px, ${tabIndicator.y}px)`,
              }}
            />
          )}
          {PANEL_TABS.map((item) => (
            <button
              key={item.id}
              role="tab"
              aria-selected={tab === item.id}
              className={`panel-tab ${tab === item.id ? "active" : ""}`}
              data-tab={item.id}
              onClick={() => setTab(item.id)}
              onKeyDown={(event) => {
                if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
                event.preventDefault();
                const index = PANEL_TABS.findIndex((entry) => entry.id === tab);
                const step = event.key === "ArrowRight" ? 1 : -1;
                const next = PANEL_TABS[(index + step + PANEL_TABS.length) % PANEL_TABS.length];
                setTab(next.id);
                requestAnimationFrame(() => {
                  tabsRef.current
                    ?.querySelector<HTMLButtonElement>(`[data-tab="${next.id}"]`)
                    ?.focus();
                });
              }}
            >
              {item.label}
            </button>
          ))}
        </div>

        <div className="panel-body" role="tabpanel" key={tab}>
          {tab === "health" && (
            <>
              <div className="panel-status">
                <span
                  className={`status-dot ${
                    health?.status === "ok" ? "ok" : health ? "warn" : "idle"
                  }`}
                />
                <div>
                  <strong>{statusLabel(health?.status)}</strong>
                  <span>uptime {formatUptime(health?.uptime_seconds)}</span>
                </div>
                <span className="mono small">
                  {health?.environment ?? "loading"}
                  {checkedAt
                    ? ` · checked ${new Date(checkedAt).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" })}`
                    : ""}
                </span>
              </div>

              {error && (
                <div className="panel-error">
                  <AlertIcon width={15} height={15} /> {error}
                </div>
              )}

              <div className="panel-metrics">
                <div className="panel-metric">
                  <strong>{health?.documents ?? stats?.documents ?? "—"}</strong>
                  <span>documents</span>
                </div>
                <div className="panel-metric">
                  <strong>{health?.chunks ?? stats?.chunks ?? "—"}</strong>
                  <span>chunks</span>
                </div>
                <div className="panel-metric">
                  <strong>{health?.vector_chunks ?? "—"}</strong>
                  <span>vectors</span>
                </div>
              </div>

              <section className="panel-section">
                <h3>Providers</h3>
                <PanelRow
                  label="Embeddings"
                  value={
                    health
                      ? `${health.embedding_provider} · ${health.embedding_model}`
                      : "—"
                  }
                />
                <PanelRow
                  label="Answer model"
                  value={
                    health?.llm_configured
                      ? `${health.llm_provider} · ${health.llm_model ?? "configured"}`
                      : "extractive fallback"
                  }
                />
                <PanelRow label="Reranker" value={config?.enable_reranker ? "enabled" : "disabled"} />
                <PanelRow label="Version" value={health?.version ?? config?.version ?? "—"} />
              </section>

              <section className="panel-section">
                <h3>Runtime limits</h3>
                <PanelRow
                  label="Rate limit"
                  value={
                    limits.rate_limit_per_minute
                      ? `${limits.rate_limit_per_minute}/min · ${limits.rate_limit_backend ?? "memory"}`
                      : "—"
                  }
                />
                <PanelRow
                  label="Upload size"
                  value={limits.max_upload_mb ? `${limits.max_upload_mb} MB` : "—"}
                />
                <PanelRow
                  label="Upload retention"
                  value={
                    limits.upload_ttl_hours
                      ? `${limits.upload_ttl_hours} h`
                      : "no automatic cleanup"
                  }
                />
                <PanelRow
                  label="Corpus snapshot"
                  value={
                    limits.snapshot_configured ? "configured" : "admin export / import"
                  }
                />
              </section>

              <section className="panel-section">
                <h3>Checks</h3>
                {checks.map(([key, ok]) => (
                  <div className="check-row" key={key}>
                    <span className={`check-mark ${ok ? "ok" : "bad"}`}>
                      {ok ? <CheckIcon width={13} height={13} /> : <AlertIcon width={13} height={13} />}
                    </span>
                    <span>{humanise(key)}</span>
                    <strong>{ok ? "pass" : "attention"}</strong>
                  </div>
                ))}
                {!checks.length && <p className="panel-empty">Waiting for the health payload…</p>}
              </section>

              {notes.length > 0 && (
                <section className="panel-section">
                  <h3>Startup notes</h3>
                  {notes.map((note) => (
                    <p className="panel-note" key={note}>{note}</p>
                  ))}
                </section>
              )}

              <div className="panel-actions">
                <button
                  className="secondary-button"
                  onClick={() => void refresh()}
                  disabled={refreshing}
                  aria-busy={refreshing}
                >
                  <RefreshIcon
                    className={refreshing ? "spinning" : ""}
                    width={14}
                    height={14}
                  />
                  {refreshing ? "Refreshing…" : "Refresh"}
                </button>
                <button className="ghost-button" onClick={() => setRaw(!raw)}>
                  {raw ? "Hide raw JSON" : "View raw JSON"}
                </button>
                <button className="ghost-button" onClick={copy}>
                  <CopyIcon width={14} height={14} /> {copied ? "Copied" : "Copy JSON"}
                </button>
              </div>

              {raw && <pre className="raw-json">{rawText}</pre>}
            </>
          )}

          {tab === "endpoints" && (
            <>
              <p className="panel-lede">
                The SPA and the JSON API share one FastAPI origin. Interactive documentation is
                generated from the same schema; every response is live.
              </p>
              <div className="endpoint-list panel-endpoints">
                {ENDPOINTS.map(([method, path, description]) => (
                  <div className="endpoint-row" key={`${method}-${path}`}>
                    <span className={`method ${method.toLowerCase()}`}>{method}</span>
                    <code>{path}</code>
                    <span>{description}</span>
                  </div>
                ))}
              </div>
              <div className="panel-actions">
                <a className="primary-button" href="/docs" target="_blank" rel="noreferrer">
                  Open Swagger UI <ExternalIcon width={14} height={14} />
                </a>
                <a className="secondary-button" href="/openapi.json" target="_blank" rel="noreferrer">
                  OpenAPI JSON <ExternalIcon width={14} height={14} />
                </a>
              </div>
            </>
          )}
        </div>
      </aside>
    </div>
  );
}

function PanelRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="panel-row">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

