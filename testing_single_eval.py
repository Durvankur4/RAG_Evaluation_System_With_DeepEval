from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams
import json
from deepeval.models import OllamaModel

test_case = LLMTestCase(
    input="What is the Arctic fox's global conservation status?",
    actual_output="The Arctic fox is classified as Least Concern globally.",
    expected_output="Least Concern",
)

metric = GEval(
    name="Correctness",
    criteria="Determine whether the actual output is factually correct based on the expected output.",
    evaluation_params= [SingleTurnParams.ACTUAL_OUTPUT,SingleTurnParams.EXPECTED_OUTPUT],
    model=OllamaModel(
        model="qwen2.5:7b",
        base_url="http://localhost:11434",
        temperature=0,
    ),
)

metric.measure(test_case=test_case)

print(metric.score)
print(metric.reason)
