import json
import os
import time
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from dotenv import load_dotenv

load_dotenv()
LLM_API_KEY=os.getenv("LLM_API_KEY")
MODEL=os.getenv("LLM")

class SemanticChunker:
    def __init__(
        self,
        input_file,
        output_file,
        api_key,
        model=MODEL,
        window_size=7,
        overlap=3,
        sleep_time=1
    ):
        self.lock = Lock()
        self.input_file = input_file
        self.output_file = output_file

        self.window_size = window_size
        self.overlap = overlap
        self.stride = window_size - overlap

        self.sleep_time = sleep_time
        self.model = model

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=LLM_API_KEY
        )

        self.items = self.load_input()
        self.output = self.load_output()

    # ---------------------------------------------------
    # FILE OPERATIONS
    # ---------------------------------------------------

    def load_input(self):

        with open(
            self.input_file,
            "r",
            encoding="utf-8"
        ) as f:
            return json.load(f)

    def load_output(self):

        if os.path.exists(self.output_file):

            try:
                with open(
                    self.output_file,
                    "r",
                    encoding="utf-8"
                ) as f:
                    return json.load(f)

            except Exception:
                pass

        return {
            "last_processed_index": -1,
            "chunks": []
        }

    def save_output(self):

        with open(
            self.output_file,
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                self.output,
                f,
                indent=2,
                ensure_ascii=False
            )

    # ---------------------------------------------------
    # WINDOWING
    # ---------------------------------------------------
    def process_single_window(self, start):

        window = self.get_window(start)

        page_start, page_end = self.get_page_range(window)

        llm_output = self.process_window(window)

        if "chunks" not in llm_output:
            raise Exception(
                f"LLM did not return chunks field for window {start}"
            )

        generated_chunks = []

        for chunk in llm_output["chunks"]:

            generated_chunks.append({

                "page_start": chunk.get(
                    "page_start",
                    page_start
                ),

                "page_end": chunk.get(
                    "page_end",
                    page_end
                ),

                "header": chunk.get(
                    "header",
                    ""
                ),

                "content": chunk.get(
                    "content",
                    ""
                )
            })

        return start, generated_chunks

    def get_window(self, start):

        return self.items[
            start:start + self.window_size
        ]

    def get_page_range(self, window):

        pages = [
            item["page"]
            for item in window
        ]

        return min(pages), max(pages)



    def build_prompt(self, window):

        window_json = json.dumps(
            window,
            indent=2,
            ensure_ascii=False
        )

        prompt = f"""
        You are an expert document chunking engine for Retrieval-Augmented Generation (RAG).

        You will receive 10 consecutive document items extracted from a PDF.

        INPUT ITEMS

        Each item may be:
        - header
        - text
        - table
        - caption

        Items are already in document order.

        OBJECTIVE

        Convert the input into 3 to 4 high-quality retrieval chunks.

        In the same response, generate contextual descriptions for each chunk similar to Contextual Retrieval.

        CHUNKING RULES

        1. Create 3 to 4 chunks whenever possible if content is available ,otherwise 1 or 2 chunks are enough.
          1.1. Do not create short chunk like one , two ,three words if context is less you can return less number of chunks even it is single chunk
        2. Each chunk must focus on a single topic.
        3. Each chunk must contain only plain text.
        4. If a table is present:
        - Convert the table into natural language text.
        - Preserve all important values, thresholds, measurements, specifications, and technical details.
        - Do not omit information.
        5. If a caption belongs to a table, incorporate it into the chunk content.
        6. If a header exists, use it as the chunk header.
        7. If no header exists, generate a concise semantic header.
        8. Never use generic headers such as:
        - Section
        - Content
        - Information
        - Details
        9. Do not create duplicate chunks.
        10. Do not repeat information across chunks.
        11. Every input item should contribute to exactly one chunk.
        12. Preserve all technical information.
        13. Do not invent facts.
        14. Do not summarize aggressively.
        15. Each chunk must be understandable when retrieved independently.
        16. Optimize chunks for semantic retrieval.
        17. Determine the page range covered by each chunk.

        CONTEXT GENERATION

        After creating ALL chunks:

        Generate a contextual description for EACH chunk.

        The contextual description should explain:

        - How the chunk fits into the surrounding material.
        - What larger topic, procedure, chapter, subsystem, workflow, or discussion it belongs to.
        - How it relates to nearby chunks.
        - What role it plays within the broader document section.

        IMPORTANT

        - Do NOT summarize the chunk itself.
        - Do NOT repeat the chunk content.
        - Do NOT copy neighboring chunk text.
        - Do NOT create new facts.
        - Use information from the entire window to understand document structure.
        - The contextual description should help retrieval systems understand where the chunk belongs within the document.
        - Keep the contextual description concise (roughly 30-100 words).

        OUTPUT RULES

        1. Output valid JSON only.
        2. Output no markdown.
        3. Output no explanations.
        4. Output no comments.
        5. Output no reasoning.
        6. Output no text outside the JSON object.

        OUTPUT SCHEMA

        {{
        "chunks": [
            {{
            "header": "string",
            "content": "string",
            "context": "string",
            "page_start": 1,
            "page_end": 1
            }}
        ]
        }}

        SPECIAL CASE

        If no meaningful chunks can be created:

        {{
        "chunks": []
        }}

        INPUT

        {window_json}
        """
    

        return prompt


    def process_window(self, window):
        # print("here")

        prompt = self.build_prompt(window)
        # print(prompt)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            extra_body={
                "reasoning": {
                    "enabled": True
                }
            }
        )
        # print(response)
        content = response.choices[0].message.content

        # print("\n========== RAW RESPONSE ==========")
        # print(content)
        # print("==================================\n")

        return json.loads(content)

    # ---------------------------------------------------
    # MAIN
    # ---------------------------------------------------

    def run(self, max_workers=5):

        # print(self.output["last_processed_index"])
        # print(self.stride)
        if self.output["last_processed_index"] == -1:
            start_from = 0
        else:
            start_from = (
                self.output["last_processed_index"]
                + self.stride
            )

        print(
            f"Resuming from index {start_from}"
        )

        starts = []

        for start in range(
            start_from,
            len(self.items),
            self.stride
        ):

            starts.append(start)

        print(
            f"Submitting {len(starts)} windows"
        )

        with ThreadPoolExecutor(
            max_workers=max_workers
        ) as executor:

            futures = {

                executor.submit(
                    self.process_single_window,
                    start
                ): start

                for start in starts
            }

            for future in as_completed(futures):

                start = futures[future]

                try:

                    start_idx, chunks = (
                        future.result()
                    )

                    with self.lock:

                        self.output[
                            "chunks"
                        ].extend(
                            chunks
                        )

                        self.output[
                            "last_processed_index"
                        ] = max(
                            self.output[
                                "last_processed_index"
                            ],
                            start_idx
                        )

                        self.save_output()

                    print(
                        f"Completed window "
                        f"{start_idx}"
                    )

                except Exception as e:

                    print(
                        f"Failed window "
                        f"{start}"
                    )

                    print(e)

        print(
            f"Saved "
            f"{len(self.output['chunks'])} "
            f"chunks"
        )