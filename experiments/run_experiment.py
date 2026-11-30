"""
Main experiment runner.

Executes the full OKF vs RAG comparison on HotpotQA.

Usage:
    python experiments/run_experiment.py [--config experiments/config.yaml] [--pilot]

Steps:
    1. Load configuration
    2. Load and sample HotpotQA data
    3. Build document collection
    4. Build / load RAG FAISS index
    5. Convert documents to OKF concept files
    6. Build / load OKF FAISS index
    7. For each evaluation question:
       a. RAG retrieval + answer generation
       b. OKF structural navigation + answer generation
       c. Compute metrics
       d. Log result record
    8. Aggregate metrics
    9. Generate CSV, JSON, and Markdown report
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import yaml

# Project root on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loader import (
    build_document_collection,
    build_title_mention_links,
    load_document_collection,
    load_hotpotqa,
    load_samples,
    sample_records,
    save_document_collection,
    save_samples,
    title_to_id,
)
from evaluation.answer_metrics import aggregate_answer_metrics, compute_answer_metrics
from evaluation.evidence_metrics import (
    aggregate_evidence_metrics,
    compute_sf_coverage,
    passages_from_nav_steps,
    passages_from_rag_hits_typed,
)
from evaluation.reports import (
    build_result_record,
    generate_markdown_report,
    save_csv_comparison,
    save_json,
    save_jsonl,
)
from generation.llm_client import build_llm_client
from generation.prompts import build_answer_prompt
from okf.converter import (
    bundle_is_current,
    convert_collection,
    write_bundle_index,
    write_bundle_manifest,
)
from retrieval.okf_retrieval import get_okf_navigator
from retrieval.rag_retrieval import get_rag_retriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("experiment")


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _sample_cache_valid(
    path: "Path",
    expected_n: int,
    expected_seed: int,
    expected_source: str,
) -> tuple[bool, str]:
    """
    Check whether a saved sample and its sidecar manifest are consistent
    with the requested parameters.

    Reads the sidecar manifest (<path>.manifest.json) and verifies:
    - sample_size matches expected_n
    - seed matches expected_seed
    - source_file matches expected_source
    - sample_ids_hash is present (non-empty)

    Also checks that the sample JSON file itself exists and contains the
    expected number of records.

    Returns (valid: bool, reason: str).
    The reason is non-empty when valid is False.
    """
    if not path.exists():
        return False, "file does not exist"
    manifest_path = Path(str(path) + ".manifest.json")
    if not manifest_path.exists():
        return False, "manifest file does not exist"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"could not read manifest: {exc}"
    if manifest.get("sample_size") != expected_n:
        return False, f"sample_size mismatch: cached {manifest.get('sample_size')} vs {expected_n}"
    if manifest.get("seed") != expected_seed:
        return False, f"seed mismatch: cached {manifest.get('seed')} vs {expected_seed}"
    if manifest.get("source_file") != expected_source:
        return False, f"source mismatch: cached {manifest.get('source_file')!r} vs {expected_source!r}"
    if not manifest.get("sample_ids_hash"):
        return False, "no sample_ids_hash in manifest (regenerating)"
    # Verify record count in the actual sample file
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"could not read cache: {exc}"
    if not isinstance(data, list):
        return False, "cache is not a JSON list"
    if len(data) != expected_n:
        return False, f"cached {len(data)} records but need {expected_n}"
    return True, ""


def _save_samples_with_meta(
    records: list[dict],
    path: "Path",
    seed: int,
    source: str,
) -> None:
    """Save sample records to path and write a sidecar manifest.

    The sample JSON contains clean records (no embedded meta).
    The sidecar manifest (<path>.manifest.json) stores:
      source_file, sample_size, seed, record_count, sample_ids_hash
    """
    import hashlib as _hashlib
    save_samples(records, path)
    # Compute a lightweight identity hash from the sorted record IDs.
    ids = sorted(r["_id"] for r in records if "_id" in r)
    ids_hash = _hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    manifest = {
        "source_file": source,
        "sample_size": len(records),
        "seed": seed,
        "record_count": len(records),
        "sample_ids_hash": ids_hash,
    }
    manifest_path = Path(str(path) + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def prepare_data(cfg: dict, pilot: bool = False) -> tuple[list[dict], list[dict]]:
    """
    Load source documents and evaluation questions.

    Returns (corpus_records, eval_records).

    corpus_records  — questions sampled from hotpot_train_v1.1.json.
                      Their context paragraphs populate the retrieval corpus.
                      Supporting facts and answers are NOT used for retrieval.

    eval_records    — questions sampled from hotpot_dev_distractor_v1.json.
                      Their context paragraphs are ALSO added to the corpus so
                      that the documents needed to answer them are indexed.
                      Their supporting facts and answers are used ONLY for
                      final scoring.

    CACHE VALIDATION
    ----------------
    Existing sample files are validated against the current configuration
    before reuse.  If the sample size, random seed, or source file identity
    has changed (including when --pilot is passed), the cache is discarded
    and new samples are drawn.  _cache_meta is embedded in the first record
    of each saved file to enable this check.
    """
    raw_dir = Path(cfg["data"]["raw_dir"])
    samples_dir = Path(cfg["data"]["samples_dir"])
    seed = cfg["experiment"]["random_seed"]

    if pilot:
        pilot_size = cfg["experiment"].get("pilot_size", 20)
        corpus_n = pilot_size
        eval_n = pilot_size
        logger.info("PILOT MODE: %d corpus / %d eval questions.", corpus_n, eval_n)
    else:
        corpus_n = cfg["experiment"]["train_corpus_size"]
        eval_n = cfg["experiment"]["eval_sample_size"]

    corpus_path = samples_dir / "corpus_sample.json"
    eval_path = samples_dir / "eval_sample.json"

    corpus_source = cfg["data"]["train_file"]
    eval_source = cfg["data"]["dev_file"]

    corpus_ok, corpus_reason = _sample_cache_valid(corpus_path, corpus_n, seed, corpus_source)
    eval_ok, eval_reason = _sample_cache_valid(eval_path, eval_n, seed, eval_source)

    if corpus_ok and eval_ok:
        logger.info("Loading existing samples (cache validated) from %s …", samples_dir)
        corpus_records = load_samples(corpus_path)
        eval_records = load_samples(eval_path)
    else:
        if not corpus_ok:
            logger.info("Corpus cache invalid (%s) — resampling.", corpus_reason)
        if not eval_ok:
            logger.info("Eval cache invalid (%s) — resampling.", eval_reason)

        logger.info("Loading HotpotQA training data for corpus …")
        train_data = load_hotpotqa(raw_dir / corpus_source)
        corpus_records = sample_records(train_data, corpus_n, seed=seed)

        logger.info("Loading HotpotQA dev data for evaluation …")
        dev_data = load_hotpotqa(raw_dir / eval_source)
        eval_records = sample_records(dev_data, eval_n, seed=seed)

        _save_samples_with_meta(corpus_records, corpus_path, seed, corpus_source)
        _save_samples_with_meta(eval_records, eval_path, seed, eval_source)

    logger.info(
        "Data ready: %d corpus records (train), %d eval records (dev).",
        len(corpus_records), len(eval_records),
    )
    return corpus_records, eval_records


def prepare_collection(
    corpus_records: list[dict],
    eval_records: list[dict],
    cfg: dict,
) -> tuple[dict[str, dict], dict[str, list[str]]]:
    """
    Build or load the document collection and link map.

    POOLED CLOSED-CORPUS RETRIEVAL SETTING
    =======================================
    This experiment uses a pooled closed corpus: context paragraphs from both
    training and development questions are combined into a single collection.
    Retrieval for each evaluation question searches this entire pooled corpus.

    This differs from the standard HotpotQA distractor setting, in which each
    question is answered using only its own 10 candidate paragraphs. In the
    pooled setting, documents from other questions serve as additional distractors.
    The pooled corpus is NOT claimed to be harder or more realistic — it is a
    different evaluation setting and must be reported as such.

    DEDUPLICATION
    =============
    build_document_collection keeps exactly one entry per doc_id.  When the
    same title appears in both train and dev contexts with different text, the
    longer version is kept.  Both RAG and OKF build their indexes from this
    same deduplicated collection object, so they use identical source documents.
    """
    processed_dir = Path(cfg["data"]["processed_dir"])
    coll_path = processed_dir / "document_collection.jsonl"
    # Store a manifest so stale caches are detected
    manifest_path = processed_dir / "collection_manifest.json"

    # Build a lightweight manifest of what went into this collection.
    # Include content-sensitive fields to detect doc changes.
    corpus_ids = sorted(r["_id"] for r in corpus_records)
    eval_ids = sorted(r["_id"] for r in eval_records)
    current_manifest = {
        "corpus_ids": corpus_ids,
        "eval_ids": eval_ids,
        "random_seed": cfg["experiment"]["random_seed"],
        "link_algorithm": "v1",
    }

    cache_valid = False
    if coll_path.exists() and manifest_path.exists():
        try:
            with manifest_path.open("r", encoding="utf-8") as f:
                stored = json.load(f)
            # Compare the base identity fields only (not the content fields,
            # which are added after the collection is built).
            base_keys = ("corpus_ids", "eval_ids", "random_seed", "link_algorithm")
            cache_valid = all(stored.get(k) == current_manifest.get(k) for k in base_keys)
        except Exception:
            cache_valid = False
        if not cache_valid:
            logger.warning(
                "Corpus manifest mismatch — rebuilding document collection."
            )

    if cache_valid:
        logger.info("Loading existing document collection (manifest matches) …")
        collection = load_document_collection(coll_path)
    else:
        all_records = corpus_records + eval_records
        collection = build_document_collection(all_records)
        save_document_collection(collection, coll_path)
        # Extend manifest with content-sensitive fields.
        content_pairs = sorted((doc_id, len(doc["text"])) for doc_id, doc in collection.items())
        content_hash = hashlib.sha256(
            json.dumps(content_pairs, separators=(",", ":")).encode()
        ).hexdigest()[:16]
        current_manifest["doc_count"] = len(collection)
        current_manifest["content_hash"] = content_hash
        with manifest_path.open("w", encoding="utf-8") as f:
            json.dump(current_manifest, f, ensure_ascii=False, indent=2)

    logger.info(
        "Retrieval corpus: %d unique documents (from %d train + %d dev questions). "
        "Both RAG and OKF search the full combined corpus.",
        len(collection), len(corpus_records), len(eval_records),
    )

    # Build title-mention links for OKF navigation
    links_path = processed_dir / "title_mention_links.json"
    if links_path.exists() and cache_valid:
        with links_path.open("r", encoding="utf-8") as f:
            link_map = json.load(f)
        logger.info("Loaded %d link entries from %s", len(link_map), links_path)
    else:
        link_map = build_title_mention_links(collection)
        with links_path.open("w", encoding="utf-8") as f:
            json.dump(link_map, f, ensure_ascii=False)
        logger.info("Saved link map to %s", links_path)

    return collection, link_map


def _ensure_okf_bundle(
    collection: dict[str, dict],
    link_map: dict[str, list[str]],
    bundle_dir: Path,
) -> None:
    """
    Create or regenerate OKF concept files when the collection or links change.

    Uses a bundle manifest (SHA-256 hash of collection text + link map) stored
    in bundle_dir/_bundle_manifest.json.  Regenerates if:
    - The manifest file is absent.
    - The stored hash does not match the current collection+links.
    - No .md files exist at all.
    """
    if bundle_is_current(bundle_dir, collection, link_map):
        logger.info("OKF bundle is current (manifest matches) — skipping regeneration.")
        return

    if any(bundle_dir.glob("*.md")):
        logger.warning(
            "OKF bundle content has changed — regenerating all concept files in %s.",
            bundle_dir,
        )

    logger.info("Converting %d documents to OKF concept files …", len(collection))
    convert_collection(collection, link_map, bundle_dir, overwrite=True)
    write_bundle_index(collection, bundle_dir)
    write_bundle_manifest(bundle_dir, collection, link_map)
    logger.info("OKF bundle written and manifest updated.")


def run_rag(
    eval_records: list[dict],
    collection: dict[str, dict],
    cfg: dict,
    llm_client,
) -> list[dict]:
    """Run the full RAG pipeline on eval_records. Returns result records."""
    logger.info("=== System A: Conventional RAG ===")
    rag_cfg = cfg["rag"]
    gen_cfg = cfg["generation"]

    retriever = get_rag_retriever(
        collection=collection,
        index_path=rag_cfg["faiss_index_path"],
        meta_path=rag_cfg["faiss_meta_path"],
        model_name=rag_cfg["embedding_model"],
        chunk_size=rag_cfg["chunk_size"],
        chunk_overlap=rag_cfg["chunk_overlap"],
        top_k=rag_cfg["top_k"],
        token_budget=gen_cfg["context_token_budget"],
    )

    model_config = {
        "model": gen_cfg["model"],
        "temperature": gen_cfg["temperature"],
        "max_new_tokens": gen_cfg["max_new_tokens"],
    }

    records = []
    for i, question_record in enumerate(eval_records):
        qid = question_record["_id"]
        question = question_record["question"]
        reference_answer = question_record["answer"]
        supporting_facts = question_record.get("supporting_facts", [])
        qtype = question_record.get("type", "")
        level = question_record.get("level", "")

        # Retrieve
        ret_result = retriever.retrieve(qid, question)

        # Generate
        prompt = build_answer_prompt(question, ret_result.evidence_text)
        gen_result = llm_client.generate(prompt)

        # Metrics
        if not gen_result.generation_available:
            ans_metrics = {
                "exact_match": None,
                "answer_f1": None,
                "generation_available": False,
            }
        else:
            ans_metrics = compute_answer_metrics(gen_result.answer, reference_answer)
        passages = passages_from_rag_hits_typed(ret_result.hits)
        ev_metrics = compute_sf_coverage(
            ret_result.retrieved_titles, passages, supporting_facts
        )

        record = build_result_record(
            question_id=qid,
            question=question,
            reference_answer=reference_answer,
            predicted_answer=gen_result.answer,
            retrieved_docs=ret_result.retrieved_doc_ids,
            retrieved_titles=ret_result.retrieved_titles,
            evidence_text=ret_result.evidence_text,
            supporting_facts=supporting_facts,
            answer_metrics=ans_metrics,
            evidence_metrics=ev_metrics,
            context_tokens=ret_result.total_tokens,
            retrieval_latency=ret_result.retrieval_latency,
            generation_latency=gen_result.generation_latency,
            model_config=model_config,
            system_name="rag",
            question_type=qtype,
            question_level=level,
        )
        records.append(record)

        if (i + 1) % 25 == 0 or (i + 1) == len(eval_records):
            logger.info("RAG: %d/%d done", i + 1, len(eval_records))

    return records


def run_okf(
    eval_records: list[dict],
    collection: dict[str, dict],
    link_map: dict[str, list[str]],
    cfg: dict,
    llm_client,
) -> list[dict]:
    """Run the full OKF structural retrieval pipeline on eval_records.

    When cfg['okf']['run_initial_only'] is True, navigation is skipped and
    only the initial FAISS retrieval results are used.  This is an ablation
    condition that isolates the contribution of structural link navigation.
    """
    logger.info("=== System B: OKF Structural Retrieval ===")
    okf_cfg = cfg["okf"]
    gen_cfg = cfg["generation"]

    run_initial_only = okf_cfg.get("run_initial_only", False)
    if run_initial_only:
        logger.info("OKF ablation mode: initial retrieval only (no link navigation).")

    # Convert documents to OKF concept files
    bundle_dir = Path(okf_cfg["bundle_dir"])
    _ensure_okf_bundle(collection, link_map, bundle_dir)

    navigator = get_okf_navigator(
        collection=collection,
        bundle_dir=bundle_dir,
        index_path=okf_cfg["faiss_index_path"],
        meta_path=okf_cfg["faiss_meta_path"],
        model_name=okf_cfg["embedding_model"],
        initial_k=okf_cfg["initial_k"],
        # Set max_nav_depth=0 for the initial-only ablation
        max_nav_depth=0 if run_initial_only else okf_cfg["max_nav_depth"],
        token_budget=gen_cfg["context_token_budget"],
    )

    system_name = "okf_initial_only" if run_initial_only else "okf"
    model_config = {
        "model": gen_cfg["model"],
        "temperature": gen_cfg["temperature"],
        "max_new_tokens": gen_cfg["max_new_tokens"],
    }

    records = []
    for i, question_record in enumerate(eval_records):
        qid = question_record["_id"]
        question = question_record["question"]
        reference_answer = question_record["answer"]
        supporting_facts = question_record.get("supporting_facts", [])
        qtype = question_record.get("type", "")
        level = question_record.get("level", "")

        nav_result = navigator.navigate(qid, question)

        prompt = build_answer_prompt(question, nav_result.evidence_text)
        gen_result = llm_client.generate(prompt)

        if not gen_result.generation_available:
            ans_metrics = {
                "exact_match": None,
                "answer_f1": None,
                "generation_available": False,
            }
        else:
            ans_metrics = compute_answer_metrics(gen_result.answer, reference_answer)
        passages = passages_from_nav_steps(nav_result.steps)
        ev_metrics = compute_sf_coverage(
            nav_result.retrieved_titles, passages, supporting_facts
        )

        record = build_result_record(
            question_id=qid,
            question=question,
            reference_answer=reference_answer,
            predicted_answer=gen_result.answer,
            retrieved_docs=nav_result.retrieved_doc_ids,
            retrieved_titles=nav_result.retrieved_titles,
            evidence_text=nav_result.evidence_text,
            supporting_facts=supporting_facts,
            answer_metrics=ans_metrics,
            evidence_metrics=ev_metrics,
            context_tokens=nav_result.total_tokens,
            retrieval_latency=nav_result.retrieval_latency,
            generation_latency=gen_result.generation_latency,
            model_config=model_config,
            system_name=system_name,
            question_type=qtype,
            question_level=level,
            navigation_path=nav_result.navigation_path,
        )
        records.append(record)

        if (i + 1) % 25 == 0 or (i + 1) == len(eval_records):
            logger.info("OKF: %d/%d done", i + 1, len(eval_records))

    return records


def summarise(records: list[dict]) -> tuple[dict, dict]:
    """Return (answer_summary, evidence_summary) aggregated over records."""
    ans_summary = aggregate_answer_metrics(records)
    ev_summary = aggregate_evidence_metrics(records)

    # Add efficiency metrics
    tokens = [r.get("context_tokens", 0) for r in records]
    ret_lats = [r.get("retrieval_latency", 0.0) for r in records]
    gen_lats = [r.get("generation_latency", 0.0) for r in records]

    if tokens:
        ans_summary["avg_context_tokens"] = sum(tokens) / len(tokens)
    if ret_lats:
        ans_summary["avg_retrieval_latency"] = sum(ret_lats) / len(ret_lats)
    if gen_lats:
        ans_summary["avg_generation_latency"] = sum(gen_lats) / len(gen_lats)

    return ans_summary, ev_summary


def print_summary(label: str, ans: dict, ev: dict) -> None:
    logger.info("--- %s SUMMARY ---", label)
    em = ans.get("exact_match")
    f1 = ans.get("answer_f1")
    if em is None:
        logger.info("  Exact Match:    N/A (generation unavailable)")
    else:
        logger.info("  Exact Match:    %.4f", em)
    if f1 is None:
        logger.info("  Answer F1:      N/A (generation unavailable)")
    else:
        logger.info("  Answer F1:      %.4f", f1)
    logger.info("  SF Recall:      %.4f", ev.get("sf_recall", 0))
    logger.info("  SF Precision:   %.4f", ev.get("sf_precision", 0))
    logger.info("  SF F1:          %.4f", ev.get("sf_f1", 0))
    logger.info("  Doc Recall:     %.4f", ev.get("doc_recall", 0))
    logger.info("  Avg Tokens:     %.1f", ans.get("avg_context_tokens", 0))
    logger.info("  Avg Ret Lat:    %.3fs", ans.get("avg_retrieval_latency", 0))


def main():
    parser = argparse.ArgumentParser(description="Run OKF vs RAG experiment")
    parser.add_argument("--config", default="experiments/config.yaml")
    parser.add_argument("--pilot", action="store_true", help="Run pilot (small) mode")
    parser.add_argument("--rag-only", action="store_true", help="Run only System A (RAG)")
    parser.add_argument("--okf-only", action="store_true", help="Run only System B (OKF)")
    parser.add_argument("--skip-generation", action="store_true",
                        help="Skip LLM generation (retrieval metrics only)")
    args = parser.parse_args()

    if args.rag_only and args.okf_only:
        parser.error("--rag-only and --okf-only are mutually exclusive.")

    t_start = time.perf_counter()
    cfg = load_config(args.config)

    if args.pilot:
        cfg["experiment"]["pilot_mode"] = True

    results_dir = Path(cfg["evaluation"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    # --- Data preparation ---
    corpus_records, eval_records = prepare_data(
        cfg, pilot=cfg["experiment"].get("pilot_mode", False)
    )
    collection, link_map = prepare_collection(corpus_records, eval_records, cfg)

    # --- LLM client ---
    if args.skip_generation:
        logger.info("Skipping generation (--skip-generation flag).")
        llm_client = None
    else:
        llm_client = build_llm_client(cfg)
        if not llm_client.is_available():
            logger.warning(
                "Ollama is not available. Generation will be skipped. "
                "Retrieval metrics will still be computed."
            )

    class _NoGenClient:
        def generate(self, prompt):
            from generation.llm_client import GenerationResult, GENERATION_UNAVAILABLE_MSG
            return GenerationResult(
                answer=GENERATION_UNAVAILABLE_MSG,
                model="none",
                prompt_tokens=0,
                completion_tokens=0,
                generation_latency=0.0,
                generation_available=False,
            )

    effective_client = llm_client if (llm_client and llm_client.is_available()) else _NoGenClient()
    generation_available = not isinstance(effective_client, _NoGenClient)

    # --- Run systems ---
    rag_records = []
    okf_records = []

    if not args.okf_only:
        rag_records = run_rag(eval_records, collection, cfg, effective_client)
        save_jsonl(rag_records, results_dir / "rag_results.jsonl")

    if not args.rag_only:
        okf_records = run_okf(eval_records, collection, link_map, cfg, effective_client)
        save_jsonl(okf_records, results_dir / "okf_results.jsonl")

    # --- Aggregate metrics ---
    rag_ans_summary, rag_ev_summary = summarise(rag_records) if rag_records else ({}, {})
    okf_ans_summary, okf_ev_summary = summarise(okf_records) if okf_records else ({}, {})

    if rag_records:
        print_summary("RAG", rag_ans_summary, rag_ev_summary)
    if okf_records:
        print_summary("OKF", okf_ans_summary, okf_ev_summary)

    # --- Save summaries ---
    save_json(
        {"rag": {"answer": rag_ans_summary, "evidence": rag_ev_summary},
         "okf": {"answer": okf_ans_summary, "evidence": okf_ev_summary}},
        results_dir / "summary_metrics.json",
    )

    # --- CSV comparison ---
    if rag_records and okf_records:
        save_csv_comparison(rag_records, okf_records, results_dir / "comparison.csv")

    # --- Markdown report ---
    if rag_records or okf_records:
        generate_markdown_report(
            rag_summary=rag_ans_summary,
            okf_summary=okf_ans_summary,
            rag_evidence=rag_ev_summary,
            okf_evidence=okf_ev_summary,
            config=cfg,
            output_path=results_dir / "experiment_report.md",
            generation_available=generation_available,
        )

    elapsed = time.perf_counter() - t_start
    logger.info("Experiment complete in %.1f seconds.", elapsed)
    logger.info("Results written to: %s", results_dir.resolve())


if __name__ == "__main__":
    main()
