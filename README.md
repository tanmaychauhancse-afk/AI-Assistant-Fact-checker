# Local Real-Time Social Media Fact-Checker

A local-first, CPU-friendly fact-checking assistant that verifies highlighted text across any desktop application (browsers, PDFs, messaging apps) in real time. Built around a unified `Qwen 2.5 1.5B (GGUF)` inference engine paired with deterministic `spaCy` linguistic guardrails, the pipeline filters non-checkworthy banter, decomposes compound claims, retrieves live web evidence, and catches factual contradictions without relying on cloud LLM APIs.

---

## Key Features

* **OS-Wide Text Selection Watcher:** A background `pynput` listener detects drag-selections, double-clicks, and triple-clicks across any window on your screen and routes highlighted text straight to the verification dashboard—complete with a global pause toggle and manual text input.
* **Unified Local LLM & NLP Engine:** Shares a single thread-safe `llama-cpp-python` instance and a single `spaCy` (`en_core_web_md`) model across all stages, using `LlamaRAMCache` to keep evaluated system prompt KV states in memory and reduce cold prefill overhead.
* **Social Media Normalization & Compound Claim Splitting:** Strips trailing hashtag/mention clusters, unwraps inline CamelCase tags, separates objective physical events from subjective motives, splits multi-clause sentences into atomic claims, and propagates subjects across clauses.
* **Deterministic Pre-LLM Verification Guardrails:** Runs fast structural checks on dates, durations/ages (`11-month-old` vs. `six-month-old`), currencies, polarity negations, majority quantifiers (`most` vs. `<50%`), and missing core subjects before invoking NLI verification—short-circuiting clear contradictions (`REFUTES`) in ~0.01s.
* **Credibility-Weighted Retrieval & Disk Caching:** Queries DuckDuckGo (`ddgs`), blocks noisy social domains, scores reputable news and `.gov`/`.edu`/`.org` sources higher, filters snippets via word-vector similarity, and caches search results in memory and on disk.

---

## Architecture Overview

```text
Highlighted Text / Manual Input (app.py)
               │
               ▼
┌──────────────────────────────────────────────────────────┐
│  src/nlp_rules.py — Social Cleanup & Claim Extraction    │
│  • Normalizes URLs, @mentions, and #hashtags             │
│  • Extracts checkworthy atomic claims via Qwen 2.5 1.5B  │
│  • Splits compound clauses & detects motive keywords     │
└──────────────────────────┬───────────────────────────────┘
                           │ (If checkworthy)
                           ▼
┌──────────────────────────────────────────────────────────┐
│  src/pipeline.py — Query & Evidence Retrieval            │
│  • Generates pruned keyword search queries               │
│  • Checks RAM/disk cache or searches DuckDuckGo          │
│  • Ranks sources by domain credibility & vector match    │
└──────────────────────────┬───────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────┐
│  src/nlp_rules.py + src/LLM_NLP.py — NLI Verification    │
│  • Structural alignment (dates, numbers, subjects, neg.) │
│  • Constrained JSON NLI verdict via shared KV cache      │
│  • Calibrates confidence by source tier & similarity     │
└──────────────────────────────────────────────────────────┘
```

### Project Structure

```text
Fact_checker/
├── app.py                     # Streamlit UI & global pynput selection watcher
├── prompts/
│   └── fact_checker.txt       # Unified dual-mode prompt (extraction + verification)
├── src/
│   ├── __init__.py
│   ├── LLM_NLP.py             # Singleton Llama + LlamaRAMCache & spaCy loader
│   ├── nlp_rules.py           # Sanitization, decomposition, alignment & calibration
│   └── pipeline.py            # Web search, credibility scoring, caching & orchestration
├── tests/
│   └── test_pipeline.py       # End-to-end validation benchmark (POST-01 to POST-07)
├── .env.example               # Environment configuration template
├── requirements.txt           # Python dependencies
└── README.md
```

---

## Setup & Installation

### 1. Clone and Create a Virtual Environment

```bash
git clone <your-repo-url>
cd Fact_checker
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2. Install Dependencies & NLP Models

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_md
```

### 3. Download the Local GGUF Model

Place `qwen2.5-1.5b-instruct-q8_0.gguf` (or `qwen2.5-1.5b-instruct-q4_k_m.gguf` for faster CPU inference) inside the `models/` directory:

```bash
mkdir -p models
# Place your Qwen 2.5 1.5B Instruct GGUF file at:
# models/qwen2.5-1.5b-instruct-q8_0.gguf
```

### 4. Configure Environment Variables

Copy `.env.example` to `.env` and adjust `LLM_THREADS` to match your physical CPU core count:

```bash
cp .env.example .env
```

```env
MODEL_PATH=models/qwen2.5-1.5b-instruct-q8_0.gguf
LLM_CONTEXT_SIZE=2048
LLM_BATCH_SIZE=512
LLM_THREADS=4
LLM_CACHE_MB=256

SPACY_MODEL=en_core_web_md
SIMILARITY_THRESHOLD=0.40

SEARCH_MAX_RESULTS=5
SEARCH_MAX_SNIPPETS=3
SEARCH_TIMEOUT_SEC=6
SEARCH_CACHE_FILE=.cache/search_cache.json
```

---

## Usage

### Run the Desktop Fact-Checking App

```bash
streamlit run app.py
```

1. Ensure **Global Left-Click Watcher** is toggled on in the top-right corner.
2. Highlight any claim or social media post anywhere on your screen (drag-select, double-click, or triple-click).
3. View the extracted claims, verdict (`SUPPORTS`, `REFUTES`, `NOT_ENOUGH_INFO`, or `NOT_CHECKWORTHY`), calibrated confidence score, and source links in the dashboard.

### Run the Validation Test Suite

```bash
python -m tests.test_pipeline
```

---

## Design Decisions & Optimizations

* **Single-Instance Resource Sharing:** Consolidating the extractor, verifier, and four `spaCy` loaders into `src/LLM_NLP.py` cut RAM overhead to ~3.5 GB and eliminated redundant disk loads and model initializations.
* **Shared KV-Prefix Prompting:** Merging claim extraction and NLI verification into `prompts/fact_checker.txt` ensures both tasks share an identical system prompt prefix, allowing `LlamaRAMCache` to reuse evaluated attention states across pipeline stages.
* **Schema-First Token Ordering:** Ordering `is_checkworthy` and `verdict` before explanation fields in Pydantic schemas minimizes generated tokens on non-checkworthy inputs and enforces valid JSON via GBNF grammar.
* **Hybrid Deterministic + Neural Verification:** Small 1.5B models can struggle with subtle numeric or entity mismatches; combining `spaCy` NER/dependency checks with calibrated source-tier confidence caps prevents hallucinated `SUPPORTS` verdicts when evidence is incomplete or contradictory.