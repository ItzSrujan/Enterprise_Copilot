"""
Stage-level RAG retrieval failure diagnostics and reporting.

Classifies where expected relevant chunks are lost across:
1. Vector retrieval
2. BM25 retrieval
3. RRF fusion
4. CrossEncoder reranking
5. Relevance filtering
6. Final retrieval results
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from backend.app.evaluation.metrics import (
    calculate_dataset_mrr,
    calculate_ndcg,
    normalize_chunk_id,
)
from backend.app.evaluation.retrieval_eval import evaluate_retrieval_with_returned

FAILURE_FLAGS = (
    "VECTOR_MISS",
    "BM25_MISS",
    "FUSION_DROP",
    "RERANK_DEMOTION",
    "FILTER_REMOVAL",
    "SUCCESS",
)


def _index_by_chunk_id(items: list[dict[str, Any]]) -> dict[int | str, dict[str, Any]]:
    indexed: dict[int | str, dict[str, Any]] = {}
    for item in items:
        cid = normalize_chunk_id(item.get("chunk_id"))
        if cid is not None and cid not in indexed:
            indexed[cid] = item
    return indexed


def classify_chunk_history(
    chunk_id: int | str,
    diagnostics: dict[str, Any],
    top_k: int = 5,
) -> dict[str, Any]:
    """
    Build the complete stage-by-stage history and multi-label failure flags
    for a single expected relevant chunk.
    """
    norm_cid = normalize_chunk_id(chunk_id)
    vector_map = _index_by_chunk_id(diagnostics.get("vector_results", []))
    bm25_map = _index_by_chunk_id(diagnostics.get("bm25_results", []))
    rrf_map = _index_by_chunk_id(diagnostics.get("rrf_results", []))
    rerank_map = _index_by_chunk_id(diagnostics.get("reranked_results", []))
    removed_map = _index_by_chunk_id(diagnostics.get("removed_chunks", []))
    final_map = _index_by_chunk_id(diagnostics.get("final_results", []))

    vec_entry = vector_map.get(norm_cid) if norm_cid is not None else None
    bm25_entry = bm25_map.get(norm_cid) if norm_cid is not None else None
    rrf_entry = rrf_map.get(norm_cid) if norm_cid is not None else None
    rerank_entry = rerank_map.get(norm_cid) if norm_cid is not None else None
    removed_entry = removed_map.get(norm_cid) if norm_cid is not None else None
    final_entry = final_map.get(norm_cid) if norm_cid is not None else None

    in_vector = vec_entry is not None
    in_bm25 = bm25_entry is not None
    in_rrf = rrf_entry is not None
    in_rerank = rerank_entry is not None
    in_final = final_entry is not None

    rerank_pos = rerank_entry.get("rerank_position") if rerank_entry else None
    orig_rank = rerank_entry.get("original_rank") if rerank_entry else None
    reranked_top_k = in_rerank and isinstance(rerank_pos, int) and rerank_pos <= top_k
    significant_demotion = (
        in_rerank
        and isinstance(rerank_pos, int)
        and isinstance(orig_rank, int)
        and (rerank_pos - orig_rank >= 3 or (orig_rank <= top_k < rerank_pos))
    )

    removal_reason = removed_entry.get("reason") if removed_entry else None
    if in_final:
        filter_decision = "retained"
    elif removal_reason:
        filter_decision = f"removed: {removal_reason}"
    elif in_rerank and not reranked_top_k:
        filter_decision = "excluded: outside top_k after reranking"
    elif not in_rrf:
        filter_decision = "not_evaluated"
    else:
        filter_decision = "not_retained"

    flags: list[str] = []
    if not in_vector:
        flags.append("VECTOR_MISS")
    if not in_bm25:
        flags.append("BM25_MISS")
    if (in_vector or in_bm25) and not in_rrf:
        flags.append("FUSION_DROP")
    if in_rrf and in_rerank and not reranked_top_k and not in_final:
        flags.append("RERANK_DEMOTION")
    if in_rerank and not in_final and removal_reason and removal_reason != "Maximum document limit":
        flags.append("FILTER_REMOVAL")
    if in_final:
        flags.append("SUCCESS")

    if in_final:
        terminal_stage = "SUCCESS"
    elif not in_vector and not in_bm25:
        terminal_stage = "BOTH_RETRIEVERS_MISS"
    elif not in_rrf:
        terminal_stage = "FUSION_DROP"
    elif removal_reason and removal_reason != "Maximum document limit":
        terminal_stage = "FILTER_REMOVAL"
    elif in_rerank and not reranked_top_k:
        terminal_stage = "RERANK_DEMOTION"
    else:
        terminal_stage = "FILTER_REMOVAL"

    return {
        "chunk_id": norm_cid,
        "in_vector": in_vector,
        "vector_rank": vec_entry.get("rank") if vec_entry else None,
        "vector_score": vec_entry.get("vector_score") if vec_entry else None,
        "in_bm25": in_bm25,
        "bm25_rank": bm25_entry.get("rank") if bm25_entry else None,
        "bm25_score": bm25_entry.get("bm25_score") if bm25_entry else None,
        "in_rrf": in_rrf,
        "rrf_rank": rrf_entry.get("rank") if rrf_entry else None,
        "rrf_score": rrf_entry.get("rrf_score") if rrf_entry else None,
        "original_candidate_rank": orig_rank,
        "rerank_position": rerank_pos,
        "reranker_score": rerank_entry.get("reranker_score") if rerank_entry else None,
        "significantly_demoted": significant_demotion,
        "in_rerank_top_k": reranked_top_k,
        "filter_decision": filter_decision,
        "removal_reason": removal_reason,
        "in_final": in_final,
        "final_rank": final_entry.get("rank") if final_entry else None,
        "flags": flags,
        "terminal_stage": terminal_stage,
    }


def analyze_query_diagnostics(
    question_id: str,
    question: str,
    relevant_chunk_ids: list[int | str],
    diagnostics: dict[str, Any],
    final_documents: list[Document],
    is_answerable: bool = True,
    top_k: int = 5,
) -> dict[str, Any]:
    """
    Produce complete stage-level diagnostics and failure classifications for one query.
    """
    normalized_relevant: list[int | str] = []
    seen_rel: set[int | str] = set()
    for cid in relevant_chunk_ids:
        norm = normalize_chunk_id(cid)
        if norm is not None and norm not in seen_rel:
            seen_rel.add(norm)
            normalized_relevant.append(norm)

    chunk_histories = [
        classify_chunk_history(cid, diagnostics, top_k=top_k)
        for cid in normalized_relevant
    ]

    final_ids = [
        normalize_chunk_id((d.metadata or {}).get("chunk_id"))
        for d in final_documents
    ]
    eval_metrics = evaluate_retrieval_with_returned(final_documents, normalized_relevant, k=top_k)
    eval_metrics["ndcg@5"] = round(calculate_ndcg(final_ids, normalized_relevant, k=top_k), 4)

    retrieved_relevant = [h["chunk_id"] for h in chunk_histories if h["in_final"]]
    missed_relevant = [h["chunk_id"] for h in chunk_histories if not h["in_final"]]

    vector_ids = {
        normalize_chunk_id(item.get("chunk_id"))
        for item in diagnostics.get("vector_results", [])
    }
    bm25_ids = {
        normalize_chunk_id(item.get("chunk_id"))
        for item in diagnostics.get("bm25_results", [])
    }
    rrf_ids = {
        normalize_chunk_id(item.get("chunk_id"))
        for item in diagnostics.get("rrf_results", [])
    }

    return {
        "question_id": question_id,
        "question": question,
        "is_answerable": is_answerable,
        "expected_relevant_chunk_ids": normalized_relevant,
        "stages": {
            "vector": {
                "results": diagnostics.get("vector_results", []),
                "relevant_found": [cid for cid in normalized_relevant if cid in vector_ids],
            },
            "bm25": {
                "results": diagnostics.get("bm25_results", []),
                "relevant_found": [cid for cid in normalized_relevant if cid in bm25_ids],
            },
            "rrf": {
                "results": diagnostics.get("rrf_results", []),
                "dropped_chunk_ids": diagnostics.get("rrf_dropped_chunk_ids", []),
                "relevant_survived": [cid for cid in normalized_relevant if cid in rrf_ids],
            },
            "reranking": {
                "results": diagnostics.get("reranked_results", []),
            },
            "filtering": {
                "strategy": diagnostics.get("filtering_strategy", "none"),
                "pre_filter_chunk_ids": diagnostics.get("pre_filter_chunk_ids", []),
                "post_filter_chunk_ids": diagnostics.get("post_filter_chunk_ids", []),
                "removed_chunks": diagnostics.get("removed_chunks", []),
            },
            "final": {
                "results": diagnostics.get("final_results", []),
                "relevant_retrieved": retrieved_relevant,
                "relevant_missed": missed_relevant,
            },
        },
        "chunk_histories": chunk_histories,
        "metrics": eval_metrics,
        "missed_count": len(missed_relevant),
    }


def _explain_failure_point(record: dict[str, Any]) -> str:
    histories = [h for h in record.get("chunk_histories", []) if not h["in_final"]]
    if not histories:
        return "All expected relevant chunks reached final retrieval."

    terminal_counts = Counter(h["terminal_stage"] for h in histories)
    parts: list[str] = []
    if terminal_counts.get("BOTH_RETRIEVERS_MISS"):
        cids = [h["chunk_id"] for h in histories if h["terminal_stage"] == "BOTH_RETRIEVERS_MISS"]
        parts.append(f"missed by both Vector and BM25 candidate pools (chunks {cids})")
    if terminal_counts.get("FUSION_DROP"):
        cids = [h["chunk_id"] for h in histories if h["terminal_stage"] == "FUSION_DROP"]
        parts.append(f"retrieved by one retriever but truncated during RRF fusion (chunks {cids})")
    if terminal_counts.get("RERANK_DEMOTION"):
        cids = [h["chunk_id"] for h in histories if h["terminal_stage"] == "RERANK_DEMOTION"]
        parts.append(f"survived fusion but ranked outside top-k by CrossEncoder (chunks {cids})")
    if terminal_counts.get("FILTER_REMOVAL"):
        details = [
            f"{h['chunk_id']} ({h.get('removal_reason') or 'filtered'})"
            for h in histories
            if h["terminal_stage"] == "FILTER_REMOVAL"
        ]
        parts.append(f"removed by relevance filtering: {', '.join(details)}")
    return "; ".join(parts)


def aggregate_diagnostics_report(
    strategy_name: str,
    query_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Aggregate stage-level recall, final retrieval metrics, failure distribution,
    and worst-performing questions across a full evaluation run.
    """
    answerable = [r for r in query_records if r.get("is_answerable", True)]
    unanswerable = [r for r in query_records if not r.get("is_answerable", True)]

    all_histories = [h for r in answerable for h in r.get("chunk_histories", [])]
    total_expected = len(all_histories)

    vec_hits = sum(1 for h in all_histories if h["in_vector"])
    bm25_hits = sum(1 for h in all_histories if h["in_bm25"])
    either_hits = sum(1 for h in all_histories if h["in_vector"] or h["in_bm25"])
    rrf_hits = sum(1 for h in all_histories if h["in_rrf"])
    rerank_top_k_hits = sum(1 for h in all_histories if h["in_rerank_top_k"])
    final_hits = sum(1 for h in all_histories if h["in_final"])

    def _rate(hits: int) -> float:
        return round(hits / total_expected, 4) if total_expected > 0 else 0.0

    flag_counts = {flag: 0 for flag in FAILURE_FLAGS}
    terminal_counts: Counter[str] = Counter()
    removal_reason_counts: Counter[str] = Counter()

    for h in all_histories:
        for flag in h["flags"]:
            flag_counts[flag] = flag_counts.get(flag, 0) + 1
        terminal_counts[h["terminal_stage"]] += 1
        if not h["in_final"] and h.get("removal_reason"):
            removal_reason_counts[h["removal_reason"]] += 1

    n_ans = len(answerable)
    avg_k = round(sum(r["metrics"]["returned_count"] for r in answerable) / n_ans, 2) if n_ans else 0.0
    p5 = round(sum(r["metrics"]["precision"] for r in answerable) / n_ans, 4) if n_ans else 0.0
    pret = round(sum(r["metrics"]["precision_at_returned"] for r in answerable) / n_ans, 4) if n_ans else 0.0
    r5 = round(sum(r["metrics"]["recall"] for r in answerable) / n_ans, 4) if n_ans else 0.0
    mrr = round(calculate_dataset_mrr([r["metrics"]["reciprocal_rank"] for r in answerable]), 4) if n_ans else 0.0
    nd5 = round(sum(r["metrics"]["ndcg@5"] for r in answerable) / n_ans, 4) if n_ans else 0.0

    unans_avg_k = (
        round(sum(r["metrics"]["returned_count"] for r in unanswerable) / len(unanswerable), 2)
        if unanswerable
        else 0.0
    )
    unans_fp_rate = (
        round(sum(1 for r in unanswerable if r["metrics"]["returned_count"] > 0) / len(unanswerable), 4)
        if unanswerable
        else 0.0
    )

    worst = sorted(
        [r for r in answerable if r["missed_count"] > 0],
        key=lambda r: (-r["missed_count"], r["metrics"]["recall"], r["metrics"]["reciprocal_rank"]),
    )[:10]
    worst_cases = [
        {
            "question_id": r["question_id"],
            "question": r["question"],
            "expected_relevant_chunk_ids": r["expected_relevant_chunk_ids"],
            "final_chunk_ids": [item["chunk_id"] for item in r["stages"]["final"]["results"]],
            "missed_chunk_ids": r["stages"]["final"]["relevant_missed"],
            "missed_count": r["missed_count"],
            "recall_at_5": r["metrics"]["recall"],
            "likely_failure_point": _explain_failure_point(r),
        }
        for r in worst
    ]

    return {
        "strategy": strategy_name,
        "summary_metrics": {
            "total_questions": len(query_records),
            "answerable_questions": n_ans,
            "unanswerable_questions": len(unanswerable),
            "relevant_chunks_expected": total_expected,
            "stage_retrieved_counts": {
                "vector": vec_hits,
                "bm25": bm25_hits,
                "either_retriever": either_hits,
                "rrf": rrf_hits,
                "rerank_top_k": rerank_top_k_hits,
                "final": final_hits,
            },
            "stage_recall": {
                "vector": _rate(vec_hits),
                "bm25": _rate(bm25_hits),
                "either_retriever": _rate(either_hits),
                "rrf": _rate(rrf_hits),
                "rerank_top_k": _rate(rerank_top_k_hits),
                "final": _rate(final_hits),
            },
            "avg_returned_chunks": avg_k,
            "precision_at_5": p5,
            "precision_at_returned": pret,
            "recall_at_5": r5,
            "mrr": mrr,
            "ndcg_at_5": nd5,
            "unanswerable_avg_returned": unans_avg_k,
            "unanswerable_false_positive_rate": unans_fp_rate,
        },
        "failure_distribution": {
            "multi_label_flag_counts": flag_counts,
            "terminal_stage_counts": dict(terminal_counts),
            "relevant_removal_reasons": dict(removal_reason_counts),
        },
        "worst_performing_questions": worst_cases,
    }


def write_diagnostics_outputs(
    output_dir: str | Path,
    strategy_reports: dict[str, dict[str, Any]],
    per_strategy_queries: dict[str, list[dict[str, Any]]],
    primary_strategy: str = "Baseline",
) -> dict[str, Path]:
    """
    Write:
    - retrieval_diagnostics.json
    - retrieval_failure_summary.csv
    - retrieval_stage_metrics.json
    - retrieval_failure_report.md
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    diag_json_path = out_path / "retrieval_diagnostics.json"
    summary_csv_path = out_path / "retrieval_failure_summary.csv"
    stage_json_path = out_path / "retrieval_stage_metrics.json"
    report_md_path = out_path / "retrieval_failure_report.md"

    diag_json_path.write_text(
        json.dumps(
            {
                "primary_strategy": primary_strategy,
                "strategies": per_strategy_queries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    stage_json_path.write_text(
        json.dumps(
            {
                "primary_strategy": primary_strategy,
                "strategies": strategy_reports,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    with summary_csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "strategy",
            "question_id",
            "is_answerable",
            "expected_chunk_ids",
            "final_chunk_ids",
            "missed_chunk_ids",
            "missed_count",
            "recall_at_5",
            "precision_at_5",
            "precision_at_returned",
            "reciprocal_rank",
            "ndcg_at_5",
            "failure_flags",
            "terminal_stages",
            "likely_failure_point",
        ])
        for strat_name, records in per_strategy_queries.items():
            for r in records:
                flags_str = "; ".join(
                    f"{h['chunk_id']}:{'|'.join(h['flags'])}"
                    for h in r.get("chunk_histories", [])
                )
                term_str = "; ".join(
                    f"{h['chunk_id']}:{h['terminal_stage']}"
                    for h in r.get("chunk_histories", [])
                )
                writer.writerow([
                    strat_name,
                    r["question_id"],
                    r["is_answerable"],
                    json.dumps(r["expected_relevant_chunk_ids"]),
                    json.dumps([item["chunk_id"] for item in r["stages"]["final"]["results"]]),
                    json.dumps(r["stages"]["final"]["relevant_missed"]),
                    r["missed_count"],
                    r["metrics"]["recall"],
                    r["metrics"]["precision"],
                    r["metrics"]["precision_at_returned"],
                    r["metrics"]["reciprocal_rank"],
                    r["metrics"]["ndcg@5"],
                    flags_str,
                    term_str,
                    _explain_failure_point(r),
                ])

    lines: list[str] = [
        "# End-to-End RAG Retrieval Failure Diagnostics Report",
        "",
        "## Strategy Comparison Summary",
        "",
        "| Strategy | Avg K | P@5 | P@Ret | Recall@5 | MRR | nDCG@5 | Unans Avg K | Unans FP Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for strat_name, rep in strategy_reports.items():
        sm = rep["summary_metrics"]
        lines.append(
            f"| {strat_name} | {sm['avg_returned_chunks']:.2f} | {sm['precision_at_5']:.4f} | "
            f"{sm['precision_at_returned']:.4f} | {sm['recall_at_5']:.4f} | {sm['mrr']:.4f} | "
            f"{sm['ndcg_at_5']:.4f} | {sm['unanswerable_avg_returned']:.2f} | "
            f"{sm['unanswerable_false_positive_rate']:.4f} |"
        )

    for strat_name, rep in strategy_reports.items():
        sm = rep["summary_metrics"]
        fd = rep["failure_distribution"]
        lines.extend([
            "",
            f"## {strat_name} — Stage-Level Breakdown",
            "",
            f"- Total questions: {sm['total_questions']} "
            f"(Answerable: {sm['answerable_questions']}, Unanswerable: {sm['unanswerable_questions']})",
            f"- Expected relevant chunks: {sm['relevant_chunks_expected']}",
            "",
            "### Stage-Level Recall",
            "",
            "| Stage | Relevant Chunks Found | Stage Recall |",
            "|---|---:|---:|",
            f"| Vector Retrieval | {sm['stage_retrieved_counts']['vector']} | {sm['stage_recall']['vector']:.4f} |",
            f"| BM25 Retrieval | {sm['stage_retrieved_counts']['bm25']} | {sm['stage_recall']['bm25']:.4f} |",
            f"| Either Retriever (Union) | {sm['stage_retrieved_counts']['either_retriever']} | {sm['stage_recall']['either_retriever']:.4f} |",
            f"| RRF Fusion | {sm['stage_retrieved_counts']['rrf']} | {sm['stage_recall']['rrf']:.4f} |",
            f"| CrossEncoder Top-5 | {sm['stage_retrieved_counts']['rerank_top_k']} | {sm['stage_recall']['rerank_top_k']:.4f} |",
            f"| Final Retrieval | {sm['stage_retrieved_counts']['final']} | {sm['stage_recall']['final']:.4f} |",
            "",
            "### Failure Distribution",
            "",
            f"- Multi-label flags: `{json.dumps(fd['multi_label_flag_counts'])}`",
            f"- Terminal loss stage: `{json.dumps(fd['terminal_stage_counts'])}`",
            f"- Relevant chunk removal reasons: `{json.dumps(fd['relevant_removal_reasons'])}`",
            "",
            "### Top 10 Worst-Performing Questions",
            "",
            "| Question ID | Missed | Recall@5 | Expected Chunks | Final Chunks | Likely Failure Point |",
            "|---|---:|---:|---|---|---|",
        ])
        for wc in rep["worst_performing_questions"]:
            lines.append(
                f"| {wc['question_id']} | {wc['missed_count']} | {wc['recall_at_5']:.4f} | "
                f"{wc['expected_relevant_chunk_ids']} | {wc['final_chunk_ids']} | "
                f"{wc['likely_failure_point']} |"
            )

    report_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "retrieval_diagnostics.json": diag_json_path,
        "retrieval_failure_summary.csv": summary_csv_path,
        "retrieval_stage_metrics.json": stage_json_path,
        "retrieval_failure_report.md": report_md_path,
    }
