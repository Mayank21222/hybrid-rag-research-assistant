# LinkedIn project copy

## Project title

**Hybrid RAG Research Assistant — Retrieval Engineering Demo**

Optional longer headline:

**Hybrid RAG Research Assistant | BM25 + dense retrieval + RRF + verified citations**

## Short project description

Built a public hybrid retrieval-augmented generation demo over a synthetic 14-document corpus. The app runs BM25, dense vector search, Reciprocal Rank Fusion, and optional cross-encoder reranking side by side, showing the ranking, scores and latency for each query. Answers are grounded in retrieved passages, and every quotation is verified as a verbatim substring before it is shown; paraphrased or invented citations are rejected.

The project includes a reproducible 48-question evaluation with answerable and deliberately unanswerable questions, prompt-injection detection over untrusted retrieved text, session-private uploads, admin-protected demo mutations, startup recovery for interrupted indexing, and 25 automated tests. It is deployed as one FastAPI + React application on Vercel, with an honest account of the serverless storage limitation. The corpus is synthetic; this is a portfolio demo, not a production system.

## Longer project description

I built this project to make retrieval quality inspectable instead of hiding it behind an answer box.

The application indexes a synthetic public corpus and exposes four retrieval strategies: lexical BM25, dense embeddings, hybrid fusion with Reciprocal Rank Fusion, and hybrid plus cross-encoder reranking. For each query it shows which strategy found which passage, the individual BM25 and dense ranks, the RRF score and the reranked score.

The answer path is deliberately conservative. Retrieved text is treated as untrusted data, instruction-like content is flagged, and every citation must be a verbatim substring of the cited chunk. If a quote cannot be verified, it is rejected; if no quote survives, the answer is withheld. If the model judges the evidence insufficient, the app abstains rather than replacing that judgment with an extractive guess.

The repository includes a committed 48-question golden set, an isolated evaluation runner, and measured results across all four strategies. It also includes 25 automated tests, lint and typecheck CI, session-scoped uploads, admin-only demo mutations, and startup recovery for documents interrupted by a dead process.

The deployment runs as one FastAPI process serving both the API and the built React SPA on Vercel. The write-up documents the real constraint: Vercel has no persistent disk, so uploads and indexes live in instance scratch space and may not survive a recycle. A durable version would need an external metadata and vector store.

## Featured post draft

I built a hybrid RAG research assistant to make retrieval quality visible instead of hiding it behind an answer box.

It runs four strategies side by side — BM25, dense retrieval, RRF fusion, and hybrid + reranking — and shows the ranking, scores and latency for each. Every answer quotation is checked against the retrieved chunk as a verbatim substring; paraphrased or invented quotes are rejected.

The repo includes a reproducible 48-question evaluation with answerable and deliberately unanswerable questions, prompt-injection detection over untrusted retrieved text, session-private uploads, and a documented account of what the Vercel free tier cannot persist.

Live demo: https://hybrid-rag-research-assistant.vercel.app
Source: https://github.com/Mayank21222/hybrid-rag-research-assistant

It is a portfolio demo over a synthetic corpus, not a production system — but the retrieval, citation verification, evaluation and failure handling are real.

## Skills to tag

Retrieval-Augmented Generation (RAG), Information Retrieval, BM25, Dense Retrieval, Reciprocal Rank Fusion, Cross-Encoder Reranking, Citation Verification, Prompt Injection Defense, FastAPI, Python, React, TypeScript, ChromaDB, SQLite, Vercel, Evaluation.

## Links

- Live demo: https://hybrid-rag-research-assistant.vercel.app
- API docs: https://hybrid-rag-research-assistant.vercel.app/docs
- Source: https://github.com/Mayank21222/hybrid-rag-research-assistant

## Notes for posting

- Present this as a **portfolio demo**, not a production system.
- Do not claim enterprise security, durable multi-tenant uploads, OCR, or benchmark results on external documents.
- The strongest visual is the retrieval comparison or evaluation dashboard, not a generic chat screenshot.
- The strongest engineering story is the evaluation, the citation verifier, and the honest serverless limitation.
