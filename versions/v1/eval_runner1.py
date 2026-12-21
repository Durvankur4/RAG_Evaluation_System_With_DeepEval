from Rag1.agent import ask
import json

with open("eval_dataset_questions.jsonl","r",encoding="UTF-8") as file:
    test_cases = [json.loads(line) for line in file if line.strip()]

    results = []

    for test_case in test_cases:
        question = test_case["question"]
        expected_ans = test_case["expected_answer"]

        print(f"\nQuestion: {question}")

        rag_result = ask(question)

        result = {
            "question" : question,
            "expected_answer" : expected_ans,
            "actual_answer" : rag_result["answer"],
            "context" : rag_result["context"]
        }

        results.append(result)
        print(f"\nAnswer: {rag_result['answer']}")

with open("results1.jsonl","w",encoding="UTF-8") as file :
    for result in results:
        file.write(json.dumps(result, ensure_ascii=False) + "\n")

print("\nDone! saved to results2.jsonl")
