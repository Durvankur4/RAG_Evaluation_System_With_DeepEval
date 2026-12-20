import json
import os

from deepeval.models import OllamaModel

from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig
from deepeval.metrics import (
    GEval,
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams

load_dotenv()

with open("results1.jsonl", "r", encoding="utf-8") as file:
    results = [json.loads(line) for line in file if line.strip()]

question_tests = []

for result in results:
    context = result["context"]
    retrieval_context = [context] if isinstance(context, str) else context

    test_case = LLMTestCase(
        input=result["question"],
        actual_output=result["actual_answer"],
        expected_output=result["expected_answer"],
        retrieval_context=retrieval_context,
    )
    question_tests.append(test_case)

# Create the model once, outside the loop.
model = OllamaModel(
    model="qwen2.5:7b",
    base_url="http://localhost:11434",
    temperature=0,
)

answer_relevancy = AnswerRelevancyMetric(
    threshold=0.7, model=model, async_mode=False, include_reason=False
)
faithfulness = FaithfulnessMetric(
    threshold=0.7, model=model, async_mode=False, include_reason=False
)
contextual_relevancy = ContextualRelevancyMetric(
    threshold=0.7, model=model, async_mode=False, include_reason=False
)

correctness = GEval(
    name="Correctness",
    criteria=(
        "Determine whether the actual output is factually correct "
        "based on the expected output."
    ),
    evaluation_params=[
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
    ],
    threshold=0.7,
    model=model,
    async_mode=False,
)

evaluation_results = evaluate(
    test_cases=question_tests,
    metrics=[
        answer_relevancy,
        faithfulness,
        contextual_relevancy,
        correctness,
    ],
    async_config=AsyncConfig(run_async=False),
    cache_config=CacheConfig(
        use_cache=False,
        write_cache=False,
    ),
)

evaluated_results = []

for original_result, test_result in zip(
    results, evaluation_results.test_results
):
    answer_relevancy_score = None
    faithfulness_score = None
    contextual_relevancy_score = None
    correctness_score = None

    for metric in test_result.metrics_data or []:
        metric_name = metric.name.strip().lower()

        if metric_name == "answer relevancy":
            answer_relevancy_score = metric.score
        elif metric_name == "faithfulness":
            faithfulness_score = metric.score
        elif metric_name == "contextual relevancy":
            contextual_relevancy_score = metric.score
        elif metric_name.startswith("correctness"):
            correctness_score = metric.score

    evaluated_result = {
        **original_result,
        "answer_relevancy": answer_relevancy_score,
        "faithfulness": faithfulness_score,
        "contextual_relevancy": contextual_relevancy_score,
        "correctness": correctness_score,
    }
    evaluated_results.append(evaluated_result)

with open("evaluated_results1.jsonl", "w", encoding="utf-8") as file:
    for result in evaluated_results:
        file.write(json.dumps(result, ensure_ascii=False) + "\n")

print("\nDone! Results saved to evaluated_results1.jsonl")