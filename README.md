# RAG Evaluation System with DeepEval

A local evaluation pipeline that lets developers measure whether a retrieval-augmented generation (RAG) system retrieves the right PDF passages and answers questions correctly, using models served by Ollama.

## Demo

<!-- TODO: add demo GIF -->
<!-- TODO: add live demo link -->
**TODO:** Add a demo GIF or short video showing someone asking a question about the PDF and running the evaluation summary.

**Live demo:** TODO: add live link.

## Why it matters

Changing a prompt, retrieval setting or chunking method can quietly make a RAG system worse. Trying a few questions by hand does not show whether a failure came from retrieval or from answer generation. This project runs the same 20 questions through the pipeline and scores retrieval and answers separately, without a paid API.

## Features

- **PDF indexing:** PyMuPDF extracts text blocks from the included Arctic fox Wikipedia PDF. Each block is embedded with `nomic-embed-text` into a LangChain in-memory vector store, which is saved to `.cache/arctic_fox_index.json` and reused on later runs.
- **Agentic question answering:** A LangChain agent using `qwen3:8b` calls a similarity-search tool that retrieves the top two blocks. The saved answer includes the context from the agent's last retrieval call.
- **Fallback response:** If the initial retrieval returns no context, the pipeline reports that the PDF does not have enough information.
- **Batch evaluation:** Generates answers for 20 questions with expected answers, then scores them with DeepEval using a separate local judge model, `qwen2.5:7b`.
- **Four metrics:** Faithfulness, answer relevancy, contextual relevancy, and correctness (DeepEval G-Eval against the expected answer). Each uses a 0.7 pass threshold.
- **Summaries and comparison:** Prints average scores and pass rates, and compares saved experiment summaries.
- **Single-metric examples:** `single_test_evals/` contains small scripts for trying individual DeepEval metrics.

## Architecture

```mermaid
flowchart TD
    PDF["Arctic fox PDF"] --> EX["Rag1/file_reader.py: extract text blocks"]
    EX --> IDX["Rag1/indexing.py: embed with nomic-embed-text"]
    IDX --> VS["In-memory vector store and saved JSON cache"]
    DS["eval_dataset_questions.jsonl: 20 questions"] --> GEN["versions/v3/eval_runner3.py"]
    GEN --> AG["Rag1/agent.py: ask()"]
    AG --> TOOL["Rag1/tools.py: collecting_info, k=2"]
    TOOL --> VS
    AG --> LM["LangChain agent with qwen3:8b"]
    LM --> TOOL
    AG --> RES["results3.jsonl: answers and context"]
    RES --> EV["versions/v3/eval_runner_fast3.py: DeepEval with qwen2.5:7b"]
    EV --> SCORED["evaluated_results3.jsonl"]
    SCORED --> SUM["versions/v3/evaluated_json_summary3.py"]
    SCORED --> SAVE["save_experiment.py"]
    SAVE --> EXP["experiment_v3.jsonl"]
    EXP --> CMP["combined_experiments.py"]
    PREV["experiment_v1.jsonl and experiment_v2.jsonl"] --> CMP
```

## Tech stack

| Component | Technology |
| --- | --- |
| Language and packaging | Python 3.13+, uv |
| RAG and agents | LangChain, LangChain Ollama |
| PDF extraction | PyMuPDF |
| Local models | Ollama: `nomic-embed-text`, `qwen3:8b`, `qwen2.5:7b` |
| Evaluation | DeepEval |
| Data handling | Pydantic, NumPy, JSONL |

Other declared dependencies are `langchain-openai`, `langchain-openrouter` and `dotenv`. The active pipeline uses Ollama; a commented-out alternative in `Rag1/agent.py` uses an OpenAI-compatible OpenRouter endpoint.

## Quickstart

Requires Python 3.13+, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/). Run all commands from the repository root.

```bash
git clone https://github.com/Durvankur4/RAG_Evaluation_System_With_DeepEval.git
cd RAG_Evaluation_System_With_DeepEval
uv sync
mkdir -p .cache

ollama pull nomic-embed-text
ollama pull qwen3:8b
ollama pull qwen2.5:7b
```

Make sure Ollama is running at `http://localhost:11434`. Start it with `ollama serve` if needed.

Ask a question:

```bash
uv run python -c 'from Rag1.agent import ask; print(ask("What is the scientific name of the Arctic fox?"))'
```

Generate answers, evaluate them, and print the summary:

```bash
uv run python -m versions.v3.eval_runner3
uv run python -m versions.v3.eval_runner_fast3
uv run python -m versions.v3.evaluated_json_summary3
```

These commands write `results3.jsonl` and `evaluated_results3.jsonl` in the repository root. Retrieval size is set to `k=2` in `Rag1/tools.py`.

Compare the saved experiment summaries without running any models:

```bash
python3 combined_experiments.py
```

The column labels printed by this comparison are inconsistent with the saved metadata; use the per-file results below until the metadata is corrected. `save_experiment.py` also contains hardcoded metadata that should be corrected before it is used.

### Configuration

No environment variables are required by the active local pipeline. Models and paths are set in code.

| Variable | Used for |
| --- | --- |
| `OPENROUTER_API_KEY` | Read only by the commented-out OpenRouter alternative in `Rag1/agent.py` |
| `OPENAI_API_KEY` | Present in `.env.example`, but not used by the current local pipeline |

## Results / benchmarks

The table below was calculated from the saved per-question evaluations: one PDF and 20 questions per run. Each cell shows the average score (0–1), followed by the number of questions scoring at least 0.7.

| Saved run | Answer relevancy | Faithfulness | Contextual relevancy | Correctness |
| --- | --- | --- | --- | --- |
| [v1](versions/v1/evaluated_results1.jsonl) | 0.87 (17/20) | 0.89 (16/20) | 0.44 (3/20) | 0.70 (16/20) |
| [v2](versions/v2/evaluated_results2.jsonl) | 0.67 (13/20) | 0.89 (16/20) | 0.44 (6/20) | 0.55 (13/20) |
| [v3](versions/v3/evaluated_results3.jsonl) | 0.67 (12/20) | 0.83 (14/20) | 0.41 (3/20) | 0.59 (12/20) |

These are LLM-judge scores on a small dataset. Contextual relevancy is the weakest metric across all three saved runs. The `experiment_v*.jsonl` summary files do not consistently match their version folders or retrieval settings: the averages in v1 match `experiment_v3.jsonl`, and those in v3 match `experiment_v1.jsonl`. The retrieval settings for each saved run therefore need to be confirmed.

<!-- TODO: rerun with confirmed settings and add missing measurements -->
| Additional measurement | Value |
| --- | --- |
| Faithfulness, answer relevancy, contextual relevancy and correctness on N documents, with documented retrieval settings | TODO |
| Median and p95 answer latency per query | TODO |
| Cost per query, or local hardware and evaluation runtime | TODO |

## Project structure

```text
RAG_Evaluation_System_With_DeepEval/
├── Rag1/                          # PDF extraction, indexing, retrieval and agent
├── pdfs/                          # Arctic fox source PDF
├── eval_dataset_questions.jsonl   # 20 questions and expected answers
├── versions/                      # Evaluation scripts and saved v1–v3 results
│   ├── v1/
│   ├── v2/                        # Saved results only
│   └── v3/
├── single_test_evals/             # Individual DeepEval metric examples
├── experiment_v1.jsonl            # Saved experiment summary (also v2 and v3)
├── experiment_v2.jsonl
├── experiment_v3.jsonl
├── .cache/                        # Saved vector index
├── save_experiment.py             # Write an experiment summary
├── combined_experiments.py        # Compare experiment summaries
└── pyproject.toml
```

## Roadmap

1. Replace the duplicated version scripts with one CLI that records the model, retrieval settings and results for each experiment.
2. Improve retrieval by merging and splitting PDF text into more consistent chunks, dropping near-empty heading blocks, and testing reranking.
3. Add a regression check in CI that fails when evaluation scores drop, and track latency and token usage per query.

## Author

[Durvankur Chavan](https://github.com/Durvankur4)
