# FinQA Chatbot

Agentic RAG system for numerical reasoning over financial documents (SEC 10-K filings), built on the [FinQA dataset](https://github.com/czyssrs/FinQA).

## Architecture

```
User question
     │
     ▼
┌─────────────────────────────────────────────────────────┐
│                    LangGraph Agent                      │
│                                                         │
│   START                                                 │
│     │                                                   │
│     ▼                                                   │
│  ┌─────────┐   tool calls?   ┌───────────────────────┐  │
│  │  Agent  │───── yes ──────▶│  Tools                │  │
│  │ (Claude │◀────────────────│  • retrieve           │  │
│  │  Sonnet)│                 │  • calculate          │  │
│  └────┬────┘                 └───────────────────────┘  │
│       │ no tool calls                    │              │
│       │ (final answer)             ┌─────▼──────┐       │
│       ▼                            │   Chroma   │       │
│      END                           │ vectorstore│       │
│                                    │ (OpenAI    │       │
│                                    │ embeddings)│       │
│                                    └────────────┘       │
└─────────────────────────────────────────────────────────┘
          │
          ▼
     Final answer
```

The agent loops — retrieving context and calculating — until it has no remaining tool calls, then exits with the final answer:
1. **retrieve** — semantic search over chunked 10-K text and tables, with optional ticker/year metadata filtering to ground on the correct company filing
2. **calculate** — safe AST-based arithmetic evaluator for multi-step financial math (percentage change, ratios, growth rates)

LangSmith tracing is enabled automatically when `LANGCHAIN_TRACING_V2=true` is set.

## Tech Stack

| Component | Library |
|---|---|
| Agent orchestration | LangGraph |
| LLM | Claude Sonnet (`claude-sonnet-4-6`) via `langchain-anthropic` |
| Embeddings | `text-embedding-3-small` via `langchain-openai` |
| Vector store | Chroma |
| Evaluation | Ragas + custom numeric_match |
| Tracing | LangSmith |
| Dependency management | Poetry |

## Setup

### 1. Install dependencies

```bash
poetry install
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and fill in your keys:

```
ANTHROPIC_API_KEY=...
OPENAI_API_KEY=...
LANGCHAIN_API_KEY=...        # optional — LangSmith tracing
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=finqa-chatbot
```

### 3. Download the FinQA dataset

Place the three splits in `data/`:

```
data/
  train.json
  dev.json
  test.json
```

Available from the [FinQA GitHub repo](https://github.com/czyssrs/FinQA).

### 4. Build the vector store

```bash
# Embed train split (one-time, ~10–15 min)
PYTHONPATH=. poetry run python scripts/ingest.py

# Append dev split so evaluation questions have their source docs
PYTHONPATH=. poetry run python scripts/ingest.py --add data/dev.json
```

## Usage

### Interactive chat

```bash
PYTHONPATH=. poetry run python src/agent/chat.py
```

### Smoke tests (end-to-end sanity check)

```bash
PYTHONPATH=. poetry run python scripts/smoke_test.py
```

Expected output: two test cases (direct lookup + multi-step percentage change) with correct answers and a full agent trace.

## Evaluation

### Custom metrics only (faster, no LLM cost)

```bash
PYTHONPATH=. poetry run python src/evaluation/runner.py --n 50
```

Outputs exact match, numeric match (1% tolerance), and average relative error.

### Full evaluation with Ragas

```bash
PYTHONPATH=. poetry run python src/evaluation/ragas_eval.py --n 30
```

Adds Ragas **Faithfulness** and **Factual Correctness** on top of the custom metrics. Requires `OPENAI_API_KEY` (uses `gpt-4o-mini` as the Ragas judge).

### Monitoring (drift detection)

```bash
PYTHONPATH=. poetry run python scripts/monitor.py --n 30
```

Runs evaluation and appends results to `monitoring_log.jsonl`. Run periodically (e.g. weekly via cron) to detect performance drift over time.

## Evaluation Results (dev set, n=30)

| Metric | Score |
|---|---|
| Numeric match (1% tolerance) | 72.4% |
| Exact match | 0% (expected — agent gives verbose answers) |
| Avg relative error | — (outlier-sensitive) |
| Ragas Faithfulness | 0.66 |
| Ragas Factual Correctness | 0.18 |

> **Note on Factual Correctness:** The Ragas collections metric compares factual claims semantically and scores near 0 for short numeric references like `"60.3%"` vs `"~60.31%"`. Numeric match is the authoritative metric for this dataset.

## Project Structure

```
finqa-chatbot/
├── data/                        # FinQA dataset splits (not committed)
├── chroma_db/                   # Persisted vector store (not committed)
├── scripts/
│   ├── ingest.py                # Build / append to vector store
│   ├── smoke_test.py            # End-to-end sanity checks
│   └── monitor.py               # Periodic drift monitoring
└── src/
    ├── agent/
    │   ├── chat.py              # Interactive terminal interface
    │   ├── graph.py             # LangGraph agent definition
    │   ├── state.py             # AgentState TypedDict
    │   └── tools.py             # retrieve + calculate tools
    ├── evaluation/
    │   ├── metrics.py           # numeric_match, exact_match, retrieval_recall
    │   ├── runner.py            # Evaluation loop (custom metrics)
    │   └── ragas_eval.py        # Evaluation loop (custom + Ragas)
    └── ingestion/
        ├── loader.py            # FinQA → LangChain Documents
        └── vectorstore.py       # Chroma build / load
```
