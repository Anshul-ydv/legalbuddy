# Contract Processing with LLMs

An LLM-powered pipeline that analyzes legal contracts from the
[CUAD dataset](https://www.atticusprojectai.org/cuad), extracts key clauses, and
generates concise summaries.

For each contract it produces:

| Field | Description |
| --- | --- |
| `contract_id` | Contract filename identifier |
| `summary` | 100–150 word summary (purpose, obligations, risks) |
| `termination_clause` | Extracted termination conditions |
| `confidentiality_clause` | Extracted confidentiality / non-disclosure clause |
| `liability_clause` | Extracted limitation-of-liability / indemnity clause |

Results are written to both `outputs/results.csv` and `outputs/results.json`.

---

## Approach

The pipeline is a straightforward, modular flow. Each stage is a separate module
with a single responsibility, which keeps it testable and easy to extend.

```
                    ┌──────────────────────────────────────────────┐
                    │              download_data.py                 │
                    │   Fetch + unzip CUAD_v1 into ./data (once)     │
                    └───────────────────────┬──────────────────────┘
                                            │
                                            ▼
┌───────────────────────────────────────────────────────────────────────────┐
│                                 PIPELINE                                    │
│                                                                             │
│  data_loader.py      pdf_extractor.py     preprocess.py                     │
│  ┌────────────┐      ┌───────────────┐    ┌──────────────┐                  │
│  │ Select 50  │─────▶│ PDF → raw text│───▶│ Normalize    │                  │
│  │ contracts  │      │ (pdfplumber → │    │ text + chunk │                  │
│  │ (subset)   │      │  pypdf fallbk)│    │ if too long  │                  │
│  └────────────┘      └───────────────┘    └──────┬───────┘                  │
│                                                   │                         │
│                                                   ▼                         │
│                          extractor.py  +  llm_client.py  +  prompts.py      │
│              ┌──────────────────────────────────────────────────────────┐  │
│              │  Part A: Clause extraction (per chunk → merge)            │  │
│              │  Part B: Summarization (map-reduce for long contracts)    │  │
│              │  Backend: OpenAI-compatible API  OR  local HF model       │  │
│              └───────────────────────────┬──────────────────────────────┘  │
│                                          │                                  │
│                                          ▼                                  │
│                                   pipeline.py                               │
│                          ┌────────────────────────────┐                     │
│                          │ Collect results → CSV + JSON│                     │
│                          └────────────────────────────┘                     │
└───────────────────────────────────────────────────────────────────────────┘
                                            │
                                            ▼
                    ┌──────────────────────────────────────────────┐
                    │   Bonus: semantic_search.py                   │
                    │   Embed clauses → cosine-similarity search     │
                    └──────────────────────────────────────────────┘
```

### Key design decisions

- **Provider-agnostic LLM client** (`llm_client.py`). Works with the OpenAI API,
  any OpenAI-compatible endpoint (Ollama, vLLM, Together, Groq), or a fully local
  open-source Hugging Face model. Selected via the `LLM_PROVIDER` env var, so
  there is no vendor lock-in.
- **Handling large contracts.** Contracts frequently exceed the model context
  window. Text is chunked on paragraph boundaries with overlap. Clause extraction
  runs per chunk and merges the results; summarization uses a map-reduce strategy
  (summarize each chunk, then combine).
- **Reliable parsing.** The model is prompted to return strict JSON. A tolerant
  parser strips code fences and surrounding prose, and missing clauses fall back
  to `"Not specified"` rather than failing.
- **Faithful, extractive prompts.** Extraction prompts instruct the model to quote
  verbatim and never invent text, reducing hallucination on legal content.
- **Robustness.** PDF extraction has a fallback engine, LLM calls retry with
  backoff, and one failing contract never aborts the whole run.

---

## Setup

Requires Python 3.10+.

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure the LLM backend
cp .env.example .env
#    then edit .env and set OPENAI_API_KEY (or set LLM_PROVIDER=local)
```

### Get the data

```bash
python download_data.py
```

This downloads and extracts CUAD into `./data/CUAD_v1`. Alternatively, place the
dataset there manually (the loader searches for `*.pdf`, and falls back to the
dataset's pre-extracted `*.txt` files if no PDFs are found).

---

## Usage

```bash
# Process the default subset (50 contracts)
python main.py

# Quick smoke test on 3 contracts
python main.py --limit 3

# Ablation: disable few-shot prompting
python main.py --no-few-shot

# Bonus: semantic search over the extracted clauses
python main.py --search "how can the agreement be terminated?"
```

Outputs are written to `outputs/results.csv` and `outputs/results.json`.

### Using a local open-source model (no API key)

Set the following in `.env` and install the extra deps:

```bash
pip install transformers torch
```

```
LLM_PROVIDER=local
LOCAL_MODEL=Qwen/Qwen2.5-3B-Instruct
```

---

## Configuration

All knobs live in `src/config.py` and are overridable via `.env`:

| Variable | Purpose | Default |
| --- | --- | --- |
| `LLM_PROVIDER` | `openai` or `local` | `openai` |
| `OPENAI_MODEL` | Model name for API backend | `gpt-4o-mini` |
| `OPENAI_BASE_URL` | Point at an OpenAI-compatible server | (unset) |
| `LOCAL_MODEL` | HF model for local backend | `Qwen/Qwen2.5-3B-Instruct` |
| `EMBEDDING_MODEL` | Model for semantic search | `all-MiniLM-L6-v2` |

---

## Bonus features

- **Few-shot prompting** (`prompts.py`): extraction prompts include a worked
  example that anchors output format and the "Not specified" fallback. Toggle
  with `--no-few-shot` to compare.
- **Semantic search** (`semantic_search.py`): builds an embedding index over the
  extracted clauses and answers natural-language queries via cosine similarity.

---

## Project structure

```
.
├── main.py                 # CLI entrypoint
├── download_data.py        # Fetch + unzip CUAD
├── requirements.txt
├── .env.example
├── src/
│   ├── config.py           # Paths + settings
│   ├── data_loader.py      # Discover contract subset
│   ├── pdf_extractor.py    # PDF → text (pdfplumber → pypdf fallback)
│   ├── preprocess.py       # Normalize + chunk text
│   ├── llm_client.py       # Provider-agnostic LLM (OpenAI / local HF)
│   ├── prompts.py          # Prompt templates + few-shot examples
│   ├── extractor.py        # Clause extraction + summarization
│   ├── semantic_search.py  # Bonus: embedding search over clauses
│   └── pipeline.py         # Orchestration + output writing
├── tests/                  # Unit + smoke tests (no API key needed)
└── outputs/                # Generated CSV / JSON
```

---

## Testing

```bash
pytest
```

The suite covers text normalization, chunking, JSON parsing, clause
normalization, and a full end-to-end pipeline run using a fake LLM client (no API
key or dataset required).
