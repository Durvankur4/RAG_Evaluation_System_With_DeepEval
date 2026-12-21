# RAG Evaluation with DeepEval

A small project for testing how well a RAG pipeline answers questions from a PDF.

It uses an Arctic fox PDF and 20 questions with expected answers. LangChain handles retrieval and answer generation, and DeepEval scores answer relevancy, faithfulness, context relevancy, and correctness.

Everything runs locally with Ollama:

- `nomic-embed-text` for embeddings
- `qwen3:8b` for answers
- `qwen2.5:7b` for evaluation

I had token budget thus the local only option as of now

## Setup

You'll need Python 3.13+, uv, and Ollama. Run these from the project root:

```bash
uv sync
mkdir -p .cache
ollama pull nomic-embed-text
ollama pull qwen3:8b
ollama pull qwen2.5:7b
```

Make sure Ollama is running. If needed, start it with `ollama serve` in another terminal. No API key is required.

## Usage

Ask a question:

```bash
uv run python -c 'from Rag1.agent import ask; print(ask("What is the scientific name of the Arctic fox?"))'
```

Generate answers for the dataset, score them, and print a summary:

```bash
uv run python -m versions.v3.eval_runner3
uv run python -m versions.v3.eval_runner_fast3
uv run python -m versions.v3.evaluated_json_summary3
```

This writes `results3.jsonl` and `evaluated_results3.jsonl` to the project root.

Compare the saved experiment summaries:

```bash
python3 combined_experiments.py
```

## Notes

- The RAG code is in `Rag1/`. Saved runs are in `versions/`.
- Retrieval currently uses `k=2`. Change it in `Rag1/tools.py` to experiment.
- Some saved experiment labels don't match their recorded `k` values.
- Running a new evaluation doesn't update the experiment summaries automatically. Check the paths and metadata in `save_experiment.py` before using it.
