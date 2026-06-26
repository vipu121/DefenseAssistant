import os
import json
from dotenv import load_dotenv
from backend.services.generation import Generation
from qdrant_client import QdrantClient
from dotenv import load_dotenv
import os
import sys
import argparse
from openai import OpenAI
load_dotenv()


QDRANT_API_KEY=os.getenv("QDRANT_API_KEY")
LLM_API_KEY=os.getenv("LLM_API_KEY")
EMBEDDING_MODEL=os.getenv("EMBEDDING_MODEL")
LLM=os.getenv("LLM")

qdrant_client = QdrantClient(
    url="https://606c5211-b945-4db1-b510-3b6085401744.sa-east-1-0.aws.cloud.qdrant.io",
    api_key=QDRANT_API_KEY
)

llm_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=LLM_API_KEY,
)


DATASET = r"D:\Desktop\Projects\DefenseAssistant\backend\evaluation\dataset\evaluation_dataset2.json"

RESULT_DIR = r"D:\Desktop\Projects\DefenseAssistant\backend\evaluation\results"

RESULT_JSON = os.path.join(
    RESULT_DIR,
    "results2.json"
)

ACCURACY_FILE = os.path.join(
    RESULT_DIR,
    "accuracy2.txt"
)

os.makedirs(
    RESULT_DIR,
    exist_ok=True
)


def evaluate_answer(
    question,
    expected,
    generated
):

    prompt = f"""
You are an impartial evaluator.

Evaluate the generated answer against the expected answer.

QUESTION

{question}

EXPECTED ANSWER

{expected}

GENERATED ANSWER

{generated}

Score the generated answer from 0 to 100.

Scoring Guide

100 = Completely correct.

80-99 = Correct with minor wording differences.

60-79 = Mostly correct but missing some details.

40-59 = Partially correct.

1-39 = Mostly incorrect.

0 = Completely wrong or unrelated.

Return ONLY valid JSON.

{{
    "score": 95,
    "reason": "short explanation"
}}
"""

    response = llm_client.chat.completions.create(

        model=LLM,

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return json.loads(
        response.choices[0].message.content
    )


def load_previous_results():

    if os.path.exists(
        RESULT_JSON
    ):

        with open(
            RESULT_JSON,
            "r",
            encoding="utf-8"
        ) as f:

            return json.load(f)

    return []


def save_results(results):

    with open(
        RESULT_JSON,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            indent=2,
            ensure_ascii=False
        )


def save_accuracy(results):

    if len(results) == 0:
        return

    avg = (
        sum(
            r["score"]
            for r in results
        )
        / len(results)
    )

    with open(
        ACCURACY_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            f"Questions Evaluated : {len(results)}\n"
        )

        f.write(
            f"Average Score      : {avg:.2f}/100\n"
        )

        f.write(
            f"Accuracy           : {avg:.2f}%\n"
        )


def main():

    generator = Generation(

        llm_client=llm_client,

        qdrant_client=qdrant_client,

        collection_name="annualreport",

        embedding_model=EMBEDDING_MODEL,

        llm=LLM
    )

    with open(
        DATASET,
        "r",
        encoding="utf-8"
    ) as f:

        dataset = json.load(f)

    results = load_previous_results()

    completed = {

        r["question"]

        for r in results

    }

    for page in dataset:

        page_no = page["page"]

        for qa in page["questions"]:

            question = qa["question"]

            if question in completed:

                print(
                    f"Skipping: {question}"
                )

                continue

            expected = qa["answer"]

            print()

            print("=" * 70)

            print(
                f"Page : {page_no}"
            )

            print(
                f"Question : {question}"
            )

            try:

                generated = generator.generate_answer(
                    question
                )

            except Exception as e:

                print(e)

                generated = ""

            try:

                evaluation = evaluate_answer(

                    question,

                    expected,

                    generated

                )

                score = evaluation.get(
                    "score",
                    0
                )

                reason = evaluation.get(
                    "reason",
                    ""
                )

            except Exception as e:

                print(e)

                score = 0

                reason = "Evaluation failed."

            print()

            print(
                "Expected :",
                expected
            )

            print()

            print(
                "Generated :",
                generated
            )

            print()

            print(
                "Score :",
                score
            )

            print()

            results.append({

                "page": page_no,

                "question": question,

                "expected_answer": expected,

                "generated_answer": generated,

                "score": score,

                "reason": reason

            })

            save_results(
                results
            )

            save_accuracy(
                results
            )

    print()

    print("=" * 70)

    print("Evaluation Complete.")

    save_accuracy(
        results
    )


if __name__ == "__main__":

    main()