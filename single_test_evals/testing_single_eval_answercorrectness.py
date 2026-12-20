from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase, SingleTurnParams
import json
from deepeval.models import OllamaModel

test_case = LLMTestCase(
    input="What is the Arctic fox's global conservation status?",
    actual_output="The Arctic fox is classified as Least Concern globally.",
)

metric = AnswerRelevancyMetric(
    threshold=0.7,
    model=OllamaModel(
        model="qwen2.5:7b",
        base_url="http://localhost:11434",
        temperature=0,
    ),
)


metric.measure(test_case=test_case)

print(metric.score)
print(metric.reason)
