"""Run a reproducible four-way retrieval evaluation on the synthetic demo corpus.

Usage (from backend/):
    python -m evaluation.run_evaluation
    EMBEDDING_PROVIDER=hashing python -m evaluation.run_evaluation

Results are written to evaluation/results/latest.json and latest.md. The script
never edits production data: it creates an isolated temporary SQLite/Chroma
store, indexes the public demo documents, and evaluates the committed dataset.
"""
from __future__ import annotations

import json
import os
import statistics
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from app.config import Settings
from app.state import RAGState

HERE = Path(__file__).resolve().parent
DATASET = HERE / "golden_questions.json"
RESULTS = HERE / "results"
MODES = [
    ("bm25", "BM25 only"),
    ("dense", "Dense only"),
    ("hybrid", "Hybrid + RRF"),
    ("hybrid_rerank", "Hybrid + RRF + rerank"),
]


def main() -> None:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    questions = dataset["questions"]
    chunk_size = int(dataset.get("chunk_size", 900))
    chunk_overlap = int(dataset.get("chunk_overlap", 150))
    temp_dir = Path(tempfile.mkdtemp(prefix="hybrid-rag-eval-"))
    try:
        settings = Settings(
            data_dir=temp_dir,
            demo_seed=True,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            llm_provider="extractive",
            app_env="test",
        )
        settings.database_path = temp_dir / "eval.db"
        settings.chroma_dir = temp_dir / "chroma"
        settings.upload_dir = temp_dir / "uploads"
        settings.ensure_directories()
        state = RAGState(settings)
        counts = state.db.counts()
        if counts["demo_documents"] != 14:
            raise SystemExit(f"Demo corpus failed to index: {counts}")
        known_ids = {chunk["id"] for chunk in state.db.list_chunks()}
        missing = [
            chunk_id
            for question in questions
            for chunk_id in question.get("expected_chunk_ids", [])
            if chunk_id not in known_ids
        ]
        if missing:
            raise SystemExit(
                "Dataset refers to chunks that do not exist. Re-run "
                "`python -m evaluation.build_expectations`. Missing: " + ", ".join(missing[:5])
            )

        report = {
            "available": True,
            "corpus_type": "synthetic public demo corpus",
            "dataset_name": dataset["name"],
            "dataset_size": len(questions),
            "answerable_questions": sum(1 for q in questions if q["answerable"]),
            "unanswerable_questions": sum(1 for q in questions if not q["answerable"]),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "embedding_provider": settings.embedding_provider,
            "embedding_model": state.embedder.model_name,
            "answer_mode": "extractive (no LLM; evaluation is reproducible offline)",
            "reranker_model": settings.reranker_model if settings.enable_reranker else None,
            "modes": [],
            "per_question": [],
            "notes": [
                "Corpus: 14 synthetic documents written for this portfolio demo. No employer or customer data.",
                "Retrieval metrics use the 40 answerable questions with human-readable expected chunk IDs.",
                "Abstention metrics use the 8 deliberately unanswerable questions.",
                "Answers in this run use the extractive verifier-only fallback, not a cloud LLM.",
                "Latency is wall-clock on the machine that ran the script; it is not a hosted-service SLA.",
            ],
        }

        # Warm the embedding model so the first measured query is not dominated
        # by a multi-second model download/load.
        state.embedder.warmup()
        if settings.enable_reranker:
            state.reranker.score("warmup", ["warmup text"])

        for mode, label in MODES:
            metrics = _evaluate_mode(state, questions, mode, label)
            report["modes"].append(metrics)
            print(
                f"{label:28s} recall@5={metrics['recall_at_5']:.3f} "
                f"hit@5={metrics['hit_rate_at_5']:.3f} mrr={metrics['mrr']:.3f} "
                f"latency={metrics['mean_latency_ms']:.0f}ms"
            )
            report["per_question"].extend(metrics.pop("_per_question"))

        if report["modes"]:
            report["best_mode"] = max(
                report["modes"],
                key=lambda item: (item["recall_at_5"], item["hit_rate_at_5"], item["mrr"]),
            )["mode"]
        report["notes"].append(
            "Results are reproducible on the same corpus and dependency versions. "
            "They are not a benchmark on external documents."
        )
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "latest.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (RESULTS / "latest.md").write_text(_markdown_table(report), encoding="utf-8")
        print(f"\nWrote {RESULTS / 'latest.json'}")
        print(_markdown_table(report))
    finally:
        import shutil

        shutil.rmtree(temp_dir, ignore_errors=True)


def _evaluate_mode(state: RAGState, questions: list[dict], mode: str, label: str) -> dict:
    recalls: list[float] = []
    hits: list[float] = []
    reciprocal_ranks: list[float] = []
    latencies: list[float] = []
    abstentions_unanswerable: list[float] = []
    false_abstentions: list[float] = []
    answer_correct: list[float] = []
    verified_count = 0
    unverified_count = 0
    per_question: list[dict] = []

    for question in questions:
        expected = set(question.get("expected_chunk_ids") or [])
        started = time.perf_counter()
        response = state.answerer.ask(
            question["question"], mode=mode, top_k=5  # type: ignore[arg-type]
        )
        elapsed_ms = (time.perf_counter() - started) * 1000
        latencies.append(elapsed_ms)
        retrieved_ids = [item.chunk_id for item in response.retrieved]
        if question["answerable"]:
            if expected:
                found = [cid for cid in retrieved_ids if cid in expected]
                recalls.append(len(found) / len(expected))
                hits.append(1.0 if found else 0.0)
                rank = next(
                    (index + 1 for index, cid in enumerate(retrieved_ids) if cid in expected),
                    None,
                )
                reciprocal_ranks.append(1.0 / rank if rank else 0.0)
            false_abstentions.append(1.0 if response.abstained else 0.0)
            cited = {citation.chunk_id for citation in response.citations}
            answer_correct.append(1.0 if cited & expected else 0.0)
        else:
            abstentions_unanswerable.append(1.0 if response.abstained else 0.0)
        verified_count += len(response.citations)
        unverified_count += len(response.unverified_citations)
        per_question.append(
            {
                "mode": mode,
                "id": question["id"],
                "question": question["question"],
                "answerable": question["answerable"],
                "category": question.get("category"),
                "expected_chunk_ids": sorted(expected),
                "retrieved_chunk_ids": retrieved_ids,
                "recall_at_5": (
                    len([cid for cid in retrieved_ids if cid in expected]) / len(expected)
                    if expected
                    else None
                ),
                "mrr": (
                    1.0
                    / next(
                        (
                            index + 1
                            for index, cid in enumerate(retrieved_ids)
                            if cid in expected
                        ),
                        len(retrieved_ids) + 1,
                    )
                    if expected
                    else None
                ),
                "abstained": response.abstained,
                "answer_kind": response.answer_kind,
                "citation_chunk_ids": [citation.chunk_id for citation in response.citations],
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    total_queries = len(questions)
    citation_rate = (
        verified_count / (verified_count + unverified_count)
        if (verified_count + unverified_count)
        else 1.0
    )
    return {
        "mode": mode,
        "label": label,
        "recall_at_5": _mean(recalls),
        "hit_rate_at_5": _mean(hits),
        "mrr": _mean(reciprocal_ranks),
        "citation_verification_rate": round(citation_rate, 4),
        "answer_accuracy": _mean(answer_correct),
        "abstention_rate_unanswerable": _mean(abstentions_unanswerable),
        "false_abstention_rate": _mean(false_abstentions),
        "mean_latency_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "p95_latency_ms": round(_p95(latencies), 2),
        "queries": total_queries,
        "_per_question": per_question,
    }


def _mean(values: list[float]) -> float:
    return round(statistics.mean(values), 4) if values else 0.0


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(0.95 * (len(ordered) - 1)))))
    return ordered[index]


def _markdown_table(report: dict) -> str:
    lines = [
        "| Strategy | Recall@5 | Hit@5 | MRR | Citation verification | Answer accuracy | Unanswerable abstention | False abstention | Mean latency | p95 latency |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in report["modes"]:
        lines.append(
            f"| {mode['label']} | {mode['recall_at_5']:.3f} | {mode['hit_rate_at_5']:.3f} | "
            f"{mode['mrr']:.3f} | {mode['citation_verification_rate']:.1%} | "
            f"{mode['answer_accuracy']:.1%} | {mode['abstention_rate_unanswerable']:.1%} | "
            f"{mode['false_abstention_rate']:.1%} | {mode['mean_latency_ms']:.0f} ms | "
            f"{mode['p95_latency_ms']:.0f} ms |"
        )
    lines.append("")
    lines.append(f"Dataset: {report['dataset_size']} questions over the synthetic public corpus. "
                 f"Answer mode: {report['answer_mode']}. Embeddings: {report['embedding_model']}.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
