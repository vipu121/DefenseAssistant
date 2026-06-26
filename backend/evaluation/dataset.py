import os
import json
import argparse

import fitz  # PyMuPDF
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
API_KEY=os.getenv("LLM_API_KEY")

MODEL = "openai/gpt-oss-120b:free"

PROMPT = """
You are creating an evaluation dataset for a Retrieval-Augmented Generation (RAG) system.

You will receive the extracted text from ONE page of a technical document.

Your task is to generate up to TWO high-quality question-answer pairs that can be answered ONLY from the provided page.

Requirements

1. Use only the supplied text.
2. Ignore figures, diagrams, photographs, illustrations and graphical content.
3. If the page contains tables, use the information inside the tables.
4. If the page contains insufficient textual information, return an empty list.
5. Questions should be realistic user questions.
6. Prefer questions about:
   - procedures
   - maintenance
   - troubleshooting
   - specifications
   - numerical values
   - warnings
   - definitions
   - comparisons
7. Answers must be directly supported by the page.
8. Do not invent information.
9. Do NOT generate navigation-based, document-structure, or metadata questions. Avoid questions about page numbers, section numbers, chapter numbers, paragraph numbers, table numbers, figure numbers, or where information appears in the document. Generate only content-focused questions that assess understanding of the technical material itself.

Return valid JSON only.

{
    "questions": [
        {
            "question": "...",
            "answer": "..."
        }
    ]
}
"""


client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY,
)





def load_output(path):

    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    return []


def save_output(path, data):

    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False
        )


def main(pdf_path, output_json):

    output = load_output(output_json)

    completed_pages = {
        x["page"]
        for x in output
    }

    doc = fitz.open(pdf_path)



    for page_number in range(len(doc)):

        page = page_number + 1

        if page in completed_pages:

            print(
                f"Skipping page {page}"
            )

            continue

        print(
            f"Processing page {page}"
        )

        page_text = (
            doc[page_number]
            .get_text("text")
            .strip()
        )



        response = client.chat.completions.create(

            model=MODEL,

            messages=[
                {
                    "role": "user",
                    "content":
                        PROMPT
                        + "\n\nPAGE TEXT\n\n"
                        + page_text
                }
            ],

            extra_body={
                "reasoning": {
                    "enabled": True
                }
            }
        )

        print("response:",response)
        message = response.choices[0].message

        content = message.content

        print("Content:", content)

        # Model returned no content
        if content is None or content.strip() == "":

            print(
                f"No questions generated for page {page}"
            )

            output.append({
                "page": page,
                "questions": []
            })

            save_output(
                output_json,
                output
            )


            continue

        try:

            qa = json.loads(content)

        except Exception:

            print(
                f"Invalid JSON on page {page}"
            )

            print(content)

            output.append({
                "page": page,
                "questions": []
            })

            save_output(
                output_json,
                output
            )


            continue

        output.append({

            "page": page,

            "questions": qa.get(
                "questions",
                []
            )

        })

        save_output(
            output_json,
            output
        )



    doc.close()

    print("Done.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pdf",
        required=True
    )

    parser.add_argument(
        "--output",
        default="D:\Desktop\Projects\DefenseAssistant\\backend\evaluation\dataset\evaluation_dataset2.json"
    )

    args = parser.parse_args()

    main(
        args.pdf,
        args.output
    )