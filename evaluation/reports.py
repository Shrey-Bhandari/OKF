"""
Result logging, CSV export, and Markdown report generation.

Each result record contains all fields needed for analysis and reproducibility.
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


def save_jsonl(records: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    logger.info("Saved %d records to %s", len(records), path)


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    logger.info("Saved JSON to %s", path)


def load_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line.strip()))
    return records


def save_csv_comparison(
    rag_records: list[dict],
    okf_records: list[dict],
    path: str | Path,
) -> None:
    """Save side-by-side CSV comparing RAG and OKF per question."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rag_by_id = {r["question_id"]: r for r in rag_records}
    okf_by_id = {r["question_id"]: r for r in okf_records}
    all_ids = sorted(set(rag_by_id) | set(okf_by_id))

    fieldnames = [
        "question_id", "question", "answer",
        "rag_predicted", "okf_predicted",
        "rag_em", "okf_em",
        "rag_f1", "okf_f1",
        "rag_sf_recall", "okf_sf_recall",
        "rag_doc_recall", "okf_doc_recall",
        "rag_tokens", "okf_tokens",
        "rag_retrieval_latency", "okf_retrieval_latency",
        "type", "level",
    ]

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for qid in all_ids:
            rag = rag_by_id.get(qid, {})
            okf = okf_by_id.get(qid, {})
            writer.writerow({
                "question_id": qid,
                "question": rag.get("question", okf.get("question", "")),
                "answer": rag.get("reference_answer", okf.get("reference_answer", "")),
                "rag_predicted": rag.get("predicted_answer", ""),
                "okf_predicted": okf.get("predicted_answer", ""),
                "rag_em": rag.get("exact_match", ""),
                "okf_em": okf.get("exact_match", ""),
                "rag_f1": rag.get("answer_f1", ""),
                "okf_f1": okf.get("answer_f1", ""),
                "rag_sf_recall": rag.get("sf_recall", ""),
                "okf_sf_recall": okf.get("sf_recall", ""),
                "rag_doc_recall": rag.get("doc_recall", ""),
                "okf_doc_recall": okf.get("doc_recall", ""),
                "rag_tokens": rag.get("context_tokens", ""),
                "okf_tokens": okf.get("context_tokens", ""),
                "rag_retrieval_latency": rag.get("retrieval_latency", ""),
                "okf_retrieval_latency": okf.get("retrieval_latency", ""),
                "type": rag.get("type", okf.get("type", "")),
                "level": rag.get("level", okf.get("level", "")),
            })

    logger.info("Saved CSV comparison to %s", path)


def _fmt(value, fmt=".4f") -> str:
    if isinstance(value, float):
        return format(value, fmt)
    return str(value)


def generate_markdown_report(
    rag_summary: dict,
    okf_summary: dict,
    rag_evidence: dict,
    okf_evidence: dict,
    config: dict,
    output_path: str | Path,
    *,
    generation_available: bool = True,
) -> None:
    """Generate a Markdown experiment report."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ts = datetime.now(timezone.utc).isoformat()
    n = rag_summary.get("n", "?")
    model = config.get("generation", {}).get("model", "?")

    lines = [
        "# OKF Structural Navigation vs Conventional RAG",
        f"",
        f"**Generated:** {ts}  ",
        f"**Evaluation questions:** {n}  ",
        f"**LLM:** {model}  ",
        f"**Generation available:** {generation_available}  ",
        f"",
        "---",
        "",
        "## Research Question",
        "",
        "Can OKF structural navigation improve multi-hop question answering compared with conventional RAG?",
        "",
        "## Dataset",
        "",
        "- **Dataset:** HotpotQA (distractor setting)",
        f"- **Evaluation split:** {n} questions (held-out)",
        f"- **Random seed:** {config.get('experiment', {}).get('random_seed', 42)}",
        "",
        "## Important Limitation: Structural Links",
        "",
        "HotpotQA distributes plain-text context paragraphs with **no embedded hyperlinks**.",
        "Original Wikipedia wikilinks are absent from the distributed dataset.",
        "OKF concept files therefore contain only *verbatim title-mention links* —",
        "links where another article's exact title appears as a substring of a sentence.",
        "This is a dataset limitation, not an OKF limitation.",
        "A full-wiki corpus with original hyperlinks would provide richer structural navigation.",
        "",
        "---",
        "",
        "## Answer Quality",
        "",
    ]

    if not generation_available:
        lines += [
            "> **Generation was not available** (Ollama not reachable).",
            "> Answer quality metrics cannot be computed.",
            "> Retrieval metrics are still valid.",
            "",
        ]
    else:
        lines += [
            "| Metric | RAG | OKF | Δ (OKF − RAG) |",
            "|--------|-----|-----|----------------|",
        ]
        for key, label in [
            ("exact_match", "Exact Match"),
            ("answer_f1", "Answer F1"),
        ]:
            rag_val = rag_summary.get(key, 0.0)
            okf_val = okf_summary.get(key, 0.0)
            delta = okf_val - rag_val
            sign = "+" if delta >= 0 else ""
            lines.append(
                f"| {label} | {_fmt(rag_val)} | {_fmt(okf_val)} | {sign}{_fmt(delta)} |"
            )

        lines += [
            "",
            "### By Question Type",
            "",
            "| Type | RAG EM | OKF EM | RAG F1 | OKF F1 |",
            "|------|--------|--------|--------|--------|",
        ]
        for qtype in ("bridge", "comparison"):
            r_em = rag_summary.get(f"{qtype}_exact_match", "—")
            o_em = okf_summary.get(f"{qtype}_exact_match", "—")
            r_f1 = rag_summary.get(f"{qtype}_answer_f1", "—")
            o_f1 = okf_summary.get(f"{qtype}_answer_f1", "—")
            lines.append(
                f"| {qtype} | {_fmt(r_em)} | {_fmt(o_em)} | {_fmt(r_f1)} | {_fmt(o_f1)} |"
            )

    lines += [
        "",
        "---",
        "",
        "## Evidence Retrieval",
        "",
        "| Metric | RAG | OKF | Δ (OKF − RAG) |",
        "|--------|-----|-----|----------------|",
    ]

    for key, label in [
        ("sf_recall", "SF Recall"),
        ("sf_precision", "SF Precision"),
        ("sf_f1", "SF F1"),
        ("doc_recall", "Document Recall"),
    ]:
        rag_val = rag_evidence.get(key, 0.0)
        okf_val = okf_evidence.get(key, 0.0)
        delta = okf_val - rag_val if isinstance(rag_val, float) and isinstance(okf_val, float) else "—"
        sign = "+" if isinstance(delta, float) and delta >= 0 else ""
        lines.append(
            f"| {label} | {_fmt(rag_val)} | {_fmt(okf_val)} | "
            f"{sign + _fmt(delta) if isinstance(delta, float) else delta} |"
        )

    lines += [
        "",
        "### By Question Type",
        "",
        "| Type | RAG SF-R | OKF SF-R | RAG Doc-R | OKF Doc-R |",
        "|------|----------|----------|-----------|-----------|",
    ]
    for qtype in ("bridge", "comparison"):
        r_sfr = rag_evidence.get(f"{qtype}_sf_recall", "—")
        o_sfr = okf_evidence.get(f"{qtype}_sf_recall", "—")
        r_dr = rag_evidence.get(f"{qtype}_doc_recall", "—")
        o_dr = okf_evidence.get(f"{qtype}_doc_recall", "—")
        lines.append(
            f"| {qtype} | {_fmt(r_sfr)} | {_fmt(o_sfr)} | {_fmt(r_dr)} | {_fmt(o_dr)} |"
        )

    # Efficiency
    lines += [
        "",
        "---",
        "",
        "## Efficiency",
        "",
        "| Metric | RAG | OKF |",
        "|--------|-----|-----|",
        f"| Avg context tokens | {_fmt(rag_summary.get('avg_context_tokens', 0))} "
        f"| {_fmt(okf_summary.get('avg_context_tokens', 0))} |",
        f"| Avg retrieval latency (s) | {_fmt(rag_summary.get('avg_retrieval_latency', 0))} "
        f"| {_fmt(okf_summary.get('avg_retrieval_latency', 0))} |",
        f"| Avg generation latency (s) | {_fmt(rag_summary.get('avg_generation_latency', 0))} "
        f"| {_fmt(okf_summary.get('avg_generation_latency', 0))} |",
        f"| Estimated API cost | $0.00 | $0.00 |",
        "",
        "---",
        "",
        "## Configuration",
        "",
        f"```yaml",
    ]
    lines.append(yaml.dump(config, default_flow_style=False).rstrip())
    lines += ["```", ""]

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Markdown report written to %s", output_path)


def build_result_record(
    question_id: str,
    question: str,
    reference_answer: str,
    predicted_answer: str,
    retrieved_docs: list[str],
    retrieved_titles: list[str],
    evidence_text: str,
    supporting_facts: list,
    answer_metrics: dict,
    evidence_metrics: dict,
    context_tokens: int,
    retrieval_latency: float,
    generation_latency: float,
    model_config: dict,
    system_name: str,
    question_type: str,
    question_level: str,
    navigation_path: list[str] | None = None,
) -> dict:
    """Build a standardised result record for JSONL output."""
    return {
        "question_id": question_id,
        "question": question,
        "reference_answer": reference_answer,
        "predicted_answer": predicted_answer,
        "retrieved_doc_ids": retrieved_docs,
        "retrieved_titles": retrieved_titles,
        "evidence_text": evidence_text,
        "supporting_facts": supporting_facts,
        "answer_metrics": answer_metrics,
        "evidence_metrics": evidence_metrics,
        "context_tokens": context_tokens,
        "retrieval_latency": retrieval_latency,
        "generation_latency": generation_latency,
        "model_config": model_config,
        "system_name": system_name,
        "type": question_type,
        "level": question_level,
        "navigation_path": navigation_path or [],
        # Flatten for CSV convenience (None when generation unavailable)
        "exact_match": answer_metrics.get("exact_match"),
        "answer_f1": answer_metrics.get("answer_f1"),
        "sf_recall": evidence_metrics.get("sf_recall", 0.0),
        "sf_precision": evidence_metrics.get("sf_precision", 0.0),
        "sf_f1": evidence_metrics.get("sf_f1", 0.0),
        "doc_recall": evidence_metrics.get("doc_recall", 0.0),
        "api_cost_usd": 0.0,
    }
