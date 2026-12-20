from deepeval.metrics import ContextualRelevancyMetric
from deepeval.test_case import LLMTestCase
from deepeval.models import OllamaModel

test_case = LLMTestCase(
    input="What is the scientific name of the Arctic fox?",
    actual_output= "The scientific name of the Fennic fox is **Vulpes lagopus**. ",
    retrieval_context = ["\n\n<context>\nArctic fox (Vulpes lagopus), also known as the white fox, polar fox, or snow fox, is a small species of fox native to the Arctic regions of the Northern Hemisphere...\n</context>"]
)

metric = ContextualRelevancyMetric(
    threshold=0.7,
     model = OllamaModel(
        model="qwen2.5:7b",
        base_url="http://localhost:11434",
        temperature=0,
    )
)

metric.measure(test_case)

print(metric.score)
print(metric.reason)
