"""
Evidence retrieval metrics.

Metrics:
  - Supporting-fact recall:    fraction of gold SF sentences retrieved
  - Supporting-fact precision: fraction of predicted SF positions that are gold
  - Supporting-fact F1:        harmonic mean of above
  - Document-level recall:     fraction of gold SF documents retrieved

HotpotQA supporting-facts format:  [[title, sentence_index], ...]

EVALUATION MODEL
================
Both systems submit a set of predicted (title, sentence_index) pairs that
represent what they claim as evidence:

  RAG  — a chunk covers sentences [sent_start, sent_end), so every
         (title, i) for i in that range is predicted.

  OKF  — a retrieved document is passed to the LLM in full, so every
         sentence in that document is predicted evidence.  sentence_count
         MUST be populated; if it is not, compute_sf_coverage raises
         ValueError so the error is visible rather than silently inflating
         precision.

SENTENCE COUNT CONTRACT
=======================
Callers MUST supply sentence_count > 0 for every OKF (document-level)
passage, i.e. every passage where sent_start and sent_end are both None.
passages_from_nav_steps() reads sentence_count from NavigationStep.sentence_count,
which is populated by build_okf_index from len(doc["sentences"]).

RAG callers MUST supply sent_start and sent_end as integers.

If neither condition is met for a passage, ValueError is raised.
Supporting facts are NEVER used to construct the predicted set.

NOTE ON OKF PRECISION
=====================
For OKF, 'predicted' means every sentence in every retrieved document was
surfaced to the LLM as context. This measures retrieved-document sentence
coverage, not exact LLM evidence attribution. The metric is correctly named
'sf_precision' for comparison purposes, but the distinction is documented here.
"""

from __future__ import annotations

from typing import Optional


def _supporting_fact_set(supporting_facts: list) -> set:
    """Convert [[title, sent_idx], ...] to a set of (title, sent_idx) tuples."""
    return {(sf[0], int(sf[1])) for sf in supporting_facts}


def compute_sf_coverage(
    retrieved_titles: list,
    retrieved_passages: list,
    supporting_facts: list,
) -> dict:
    """
    Compute supporting-fact and document-level retrieval metrics.

    Parameters
    ----------
    retrieved_titles : list[str]
        Titles of all retrieved documents, in retrieval order.
    retrieved_passages : list[dict]
        One dict per retrieved chunk/document with keys:
          title          : str
          sent_start     : int | None  — first sentence index (inclusive)
          sent_end       : int | None  — last sentence index (exclusive)
          sentence_count : int | None  — total sentences in source document
        For RAG chunks: set sent_start and sent_end as ints; leave
            sentence_count as None.
        For OKF documents: set sentence_count > 0; leave sent_start and
            sent_end as None.
        Raising ValueError if a passage has none of these populated prevents
        silent precision inflation.
    supporting_facts : list[[title, sent_idx], ...]
        Gold annotations.  Used ONLY for the gold set, never to construct
        the predicted set.

    Returns
    -------
    dict with sf_recall, sf_precision, sf_f1, doc_recall, sf_retrieved,
         sf_total, sf_predicted

    Raises
    ------
    ValueError
        If a passage has neither valid chunk boundaries (sent_start + sent_end)
        nor a positive sentence_count.  This prevents silent precision inflation.
    """
    if not supporting_facts:
        return {
            "sf_recall": 0.0,
            "sf_precision": 0.0,
            "sf_f1": 0.0,
            "doc_recall": 0.0,
            "sf_retrieved": 0,
            "sf_total": 0,
            "sf_predicted": 0,
        }

    gold_sf = _supporting_fact_set(supporting_facts)
    gold_docs = {sf[0] for sf in supporting_facts}

    # --- Document-level recall ---
    retrieved_title_set = set(retrieved_titles)
    doc_recall = (
        len(gold_docs & retrieved_title_set) / len(gold_docs) if gold_docs else 0.0
    )

    # --- Build predicted SF set ---
    predicted_sf: set = set()

    for i, passage in enumerate(retrieved_passages):
        title = passage.get("title", "")
        sent_start = passage.get("sent_start")
        sent_end = passage.get("sent_end")
        sentence_count = passage.get("sentence_count")

        if sent_start is not None and sent_end is not None:
            # RAG chunk with known sentence boundaries.
            if int(sent_start) < 0:
                raise ValueError(
                    f"sent_start={sent_start} is negative for title={title!r}"
                )
            if int(sent_end) <= int(sent_start):
                raise ValueError(
                    f"sent_end={sent_end} <= sent_start={sent_start} for title={title!r}"
                )
            for idx in range(int(sent_start), int(sent_end)):
                predicted_sf.add((title, idx))

        elif sentence_count is not None and int(sentence_count) > 0:
            # OKF document-level: enumerate every sentence.
            for idx in range(int(sentence_count)):
                predicted_sf.add((title, idx))

        else:
            # Neither chunk boundaries nor a positive sentence_count.
            # Raise so callers cannot silently receive inflated precision.
            raise ValueError(
                f"Passage {i} (title={title!r}) has no valid sentence boundary "
                f"information: sent_start={sent_start}, sent_end={sent_end}, "
                f"sentence_count={sentence_count}. "
                "Populate sentence_count from the source document's sentence list "
                "for OKF passages, or sent_start/sent_end for RAG chunks."
            )

    n_gold = len(gold_sf)
    n_pred = len(predicted_sf)
    n_correct = len(gold_sf & predicted_sf)

    sf_recall = n_correct / n_gold if n_gold > 0 else 0.0
    sf_precision = n_correct / n_pred if n_pred > 0 else 0.0
    sf_f1 = (
        2 * sf_precision * sf_recall / (sf_precision + sf_recall)
        if (sf_precision + sf_recall) > 0
        else 0.0
    )

    return {
        "sf_recall": sf_recall,
        "sf_precision": sf_precision,
        "sf_f1": sf_f1,
        "doc_recall": doc_recall,
        "sf_retrieved": n_correct,
        "sf_total": n_gold,
        "sf_predicted": n_pred,
    }


# ---------------------------------------------------------------------------
# Passage builders
# ---------------------------------------------------------------------------

def passages_from_rag_hits_typed(hits: list) -> list:
    """
    Convert a list of RAGHit objects to passage dicts for SF evaluation.

    Recovers sentence boundaries from chunk_id format "{doc_id}_{start}_{end}".
    Raises ValueError if boundaries cannot be parsed, so the error surfaces
    before evaluation rather than silently corrupting metrics.
    """
    result = []
    for h in hits:
        parts = h.chunk_id.rsplit("_", 2)
        if len(parts) == 3:
            sent_start = _safe_int(parts[1])
            sent_end = _safe_int(parts[2])
        else:
            sent_start = None
            sent_end = None

        if sent_start is None or sent_end is None:
            raise ValueError(
                f"RAG chunk_id {h.chunk_id!r} could not be parsed into "
                "sent_start and sent_end. Expected format: "
                "{doc_id}_{sent_start}_{sent_end}."
            )

        result.append({
            "title": h.title,
            "text": h.text,
            "sent_start": sent_start,
            "sent_end": sent_end,
            "sentence_count": None,
        })
    return result


# Keep old name as an alias for backward compatibility.
passages_from_rag_hits = passages_from_rag_hits_typed


def passages_from_nav_steps(steps: list) -> list:
    """
    Convert a list of NavigationStep objects to passage dicts for SF evaluation.

    OKF retrieves whole documents.  sentence_count MUST be > 0.  It is read
    from NavigationStep.sentence_count, which is populated by build_okf_index
    from len(doc["sentences"]).

    Raises ValueError if sentence_count is missing or non-positive so the
    failure cannot be silently ignored.
    """
    result = []
    for i, s in enumerate(steps):
        sc = getattr(s, "sentence_count", None)
        if sc is None or int(sc) <= 0:
            raise ValueError(
                f"NavigationStep {i} (doc_id={s.doc_id!r}, title={s.title!r}) "
                f"has sentence_count={sc}. "
                "sentence_count must be a positive integer. "
                "Ensure build_okf_index stores len(doc['sentences']) in metadata."
            )
        result.append({
            "title": s.title,
            "text": s.text,
            "sent_start": None,
            "sent_end": None,
            "sentence_count": int(sc),
        })
    return result


def _safe_int(val) -> Optional[int]:
    try:
        return int(val)
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate_evidence_metrics(records: list) -> dict:
    """Aggregate evidence metrics over a list of result records."""
    if not records:
        return {}

    keys = ["sf_recall", "sf_precision", "sf_f1", "doc_recall"]
    result = {"n": len(records)}
    for k in keys:
        vals = [r[k] for r in records if k in r]
        if vals:
            result[k] = sum(vals) / len(vals)

    for qtype in ("bridge", "comparison"):
        subset = [r for r in records if r.get("type") == qtype]
        if subset:
            for k in keys:
                vals = [r[k] for r in subset if k in r]
                if vals:
                    result[f"{qtype}_{k}"] = sum(vals) / len(vals)
            result[f"{qtype}_n"] = len(subset)

    return result
