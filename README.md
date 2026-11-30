# OKF Structural Navigation vs Conventional RAG

Retrieval research comparing Open Knowledge Format (OKF) structural navigation
against conventional Retrieval-Augmented Generation (RAG) on HotpotQA multi-hop
question answering.

---

## Research Question

Can OKF structural navigation improve multi-hop question answering compared
with conventional RAG?

---

## OKF Specification Compliance

This implementation follows the **Open Knowledge Format v0.3** specification
(`open-knowledge-format/open-knowledge-format`).

Each concept file is a UTF-8 Markdown document with:

- **YAML frontmatter** (§4.1): `type` (required), `title`, `description`,
  `resource`, `tags`, `generated`, `sources`
- **Markdown body** (§4.2): original sentences with inline Markdown links
- **Bundle index** (§8): `index.md` at bundle root with `okf_version: "0.3"`
- **Broken link policy** (§6.1): broken links produce warnings, not errors
- **Extension keys** (§4.1): `x-okf-links-source` and `x-okf-links-note`
  record how structural links were derived

The validator (`okf/validator.py`) checks all mandatory fields and link
resolution per the spec.

---

## Structural Links: How They Are Generated

**Critical limitation: HotpotQA has no original hyperlinks.**

The HotpotQA dataset distributes plain-text context paragraphs. Original
Wikipedia wikilinks are stripped and not present in any distributed file
(distractor setting, full-wiki setting, or the archive).

The only structural links this implementation can produce are
**verbatim title-mention links**: if the exact string of another article's
title appears as a substring in a sentence, a Markdown link to that concept
file is inserted. For example, if "Beta Article" appears in document A's text,
document A gets a `[Beta Article](Beta_Article.md)` link in its body, and
`"Beta_Article"` appears in `x-okf-linked-concepts` in its frontmatter.

**What this is:**
- A substring search over the corpus vocabulary of titles
- Triggered only by verbatim, case-sensitive matches
- Recorded with `x-okf-links-source: title-mention` and an explicit note in
  every concept file's frontmatter

**What this is not:**
- Original Wikipedia hyperlinks
- Semantic inference or entity extraction
- LLM-generated relationships
- Knowledge graph construction

**Where OKF navigation uses these links:**
The `OKFNavigator` reads `x-okf-linked-concepts` from each retrieved concept's
frontmatter, scores the linked concepts by query relevance (cosine similarity),
and follows the highest-scoring ones within the token budget and navigation
depth limit.

**Methodological consequence:**
Title-mention co-occurrence is a weaker signal than original hyperlinks.
HotpotQA bridge questions are designed so that document A's answer is an entity
that is the title of document B — in that case, the mention-based link will
exist. For comparison questions and many bridge questions where the entity does
not appear verbatim, links will be absent and the OKF navigator degrades to
its initial FAISS retrieval only.

A fair comparison with strong OKF structural navigation would require a corpus
with original hyperlinks (e.g. the full Wikipedia dump with wikilinks intact).
This limitation is documented in every generated concept file and in the
experiment report.

---

## Methodological Limitations

1. **No original hyperlinks**: see above.
2. **Title-mention false positives**: a title that is a common phrase may
   match unrelated sentences (e.g. "The Art of War" matching "the art of").
   The implementation uses case-sensitive matching which reduces but does not
   eliminate this.
3. **Document-level OKF granularity**: OKF navigation operates on whole
   documents; RAG operates on sentence-granularity chunks. This gives RAG a
   precision advantage in supporting-fact coverage per token spent.
4. **HotpotQA distractor setting only**: the 10 context paragraphs per
   question are pre-selected. Navigation within this closed set is easier than
   full open-domain retrieval.

---

## Project Structure

```
OKF/
  data/
    loader.py              HotpotQA loading, collection building, link extraction
    raw/                   Raw data files (not committed)
    processed/             Built indices and collections
    samples/               Deterministic train/eval samples (JSON)
  okf/
    converter.py           Converts documents to OKF v0.3 concept files
    validator.py           Validates concept files against the spec
    navigation.py          OKF structural retrieval policy
    concepts/              Generated OKF bundle (created at runtime)
  rag/
    chunker.py             Sentence-aware document chunking
    embeddings.py          Local sentence-transformers embeddings
    indexer.py             FAISS index builder/loader
    retriever.py           FAISS-backed RAG retriever
  retrieval/
    rag_retrieval.py       RAG pipeline entry point
    okf_retrieval.py       OKF pipeline entry point
  generation/
    llm_client.py          Ollama client (graceful fallback if unavailable)
    prompts.py             Shared prompt template (identical for both systems)
  evaluation/
    answer_metrics.py      Exact Match, Answer F1 (HotpotQA-compatible)
    evidence_metrics.py    SF recall/precision/F1, document recall
    reports.py             JSONL, CSV, Markdown report generation
  experiments/
    run_experiment.py      Main runner
    config.yaml            All configurable parameters
  tests/                   92 automated tests
  results/                 Experiment outputs (created at runtime)
  requirements.txt
  .env.example
  venv310/                 Python 3.10 virtual environment (not committed)
```

---

## Windows Setup

### Prerequisites

- Python 3.10 installed via the Python Launcher (`py -3.10 --version`)
- [Ollama](https://ollama.com/download) for answer generation (optional)

### 1. Create the virtual environment

```powershell
cd d:\projects\OKF
py -3.10 -m venv venv310
```

### 2. Install dependencies

Run these in order (PyTorch is large; install separately first):

```powershell
venv310\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
venv310\Scripts\pip install -r requirements.txt
```

### 3. Verify dependencies

```powershell
venv310\Scripts\python -c "import sentence_transformers, faiss, numpy, yaml, transformers; print('OK')"
```

### 4. Configure environment (optional)

```powershell
copy .env.example .env
# Edit .env to set OLLAMA_MODEL or other overrides
```

### 5. Ollama setup (for answer generation)

```powershell
# Install Ollama from https://ollama.com/download
ollama pull qwen2.5:3b
ollama serve
```

If Ollama is not available, ingestion and retrieval still run. Answer quality
metrics will show 0.0 and the report will mark `generation_available: false`.

---

## Running Tests

```powershell
venv310\Scripts\python -m pytest tests\ -v
```

Expected: **92 passed**.

---

## Running the Experiment

```powershell
# Full experiment (500 train / 200 eval questions)
venv310\Scripts\python experiments\run_experiment.py --config experiments\config.yaml

# Pilot mode (20 questions, smoke test)
venv310\Scripts\python experiments\run_experiment.py --pilot

# Retrieval only (no Ollama required)
venv310\Scripts\python experiments\run_experiment.py --pilot --skip-generation

# RAG only
venv310\Scripts\python experiments\run_experiment.py --rag-only --pilot
```

Results are written to `results/`:
- `rag_results.jsonl` — per-question RAG records
- `okf_results.jsonl` — per-question OKF records
- `summary_metrics.json` — aggregated metrics
- `comparison.csv` — side-by-side per question
- `experiment_report.md` — human-readable Markdown report

---

## Configuration

All parameters are in `experiments/config.yaml`. Key settings:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `experiment.random_seed` | 42 | Fixed for reproducibility |
| `experiment.train_sample_size` | 500 | Dev set size |
| `experiment.eval_sample_size` | 200 | Held-out eval set size |
| `rag.chunk_size` | 200 | Approx tokens per chunk |
| `rag.top_k` | 10 | Retrieved chunks before dedup |
| `okf.initial_k` | 5 | Initial FAISS retrieval count |
| `okf.max_nav_depth` | 3 | Maximum navigation hops |
| `generation.model` | qwen2.5:3b | Ollama model name |
| `generation.temperature` | 0.0 | Deterministic generation |
| `generation.context_token_budget` | 2048 | Max evidence tokens (both systems) |

---

## Known Issues and Unresolved Items

1. **Windows symlinks**: HuggingFace Hub warns about symlink support. Enable
   Developer Mode in Windows Settings to suppress this. Models still download
   and cache correctly without symlinks.
2. **`huggingface_hub` FutureWarning**: `resume_download` deprecation from
   `huggingface_hub==0.23.4`. This will be resolved by upgrading the hub
   library in a future dependency update; it has no effect on results.
3. **OKF concept file conflicts**: Two HotpotQA documents with titles that
   map to the same filename (after sanitisation) will collide. The converter
   keeps the longer version and logs a warning. This is rare but possible for
   titles differing only in punctuation.
4. **Full experiment not yet run**: The experiment runner and evaluation
   pipeline are complete and tested but the full 200-question evaluation has
   not been executed. Run with `--pilot` first to validate end-to-end, then
   remove the flag for the full run.
