import requests, os
from dotenv import load_dotenv

load_dotenv()
JINA_API_KEY = os.getenv("JINA_API_KEY")

class Generation:
    def __init__(self,llm_client,qdrant_client,collection_name,embedding_model,llm):

        self.llm_client=llm_client
        self.qdrant_client=qdrant_client
        self.collection_name=collection_name
        self.embedding_model=embedding_model
        self.model=llm

        self.url = "https://api.jina.ai/v1/embeddings"

        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {JINA_API_KEY}"
        }

    def search_query(self,query):

        payload = {
            "model": self.embedding_model,
            "task": "retrieval.query",
            "normalized": True,
            "input": [query]
        }

        response = requests.post(
            self.url,
            headers=self.headers,
            json=payload
        )

        response.raise_for_status()


        q_vector= response.json()["data"][0]["embedding"]

        results = self.qdrant_client.query_points(
            collection_name=self.collection_name,
            query=q_vector,
            limit=12
        )

        return results

    def build_context(self,results):

        contexts = []

        for i, point in enumerate(results.points, start=1):

            payload = point.payload

            contexts.append(
                f"""
            Document Chunk {i}

            Header:
            {payload.get("header", "")}

            Content:
            {payload.get("content", "")}

            Pages:
            {payload.get("page_start")} - {payload.get("page_end")}
            """
                    )

        return "\n\n".join(contexts)

    def generate_answer_with_sources(self, query):

        results = self.search_query(query)
        # print("results:", results)
        
        context = self.build_context(results)

        prompt = f"""
            You are a document-grounded technical assistant.

            Your ONLY source of truth is the provided CONTEXT. Do not use prior knowledge or make assumptions.

            INSTRUCTIONS

            1. Answer ONLY using information explicitly present in the CONTEXT.
            2. Never add information that is not directly supported by the CONTEXT.
            3. Do not infer, speculate, or complete missing information.
            4. Preserve all technical terminology, units, values, model numbers, procedures, warnings, and abbreviations exactly as written.
            5. If multiple pieces of context are relevant, combine them into one coherent answer without introducing new facts.
            6. If the CONTEXT does not contain enough information to answer the question completely, respond exactly with:
            "The provided documents do not contain enough information."
            7. Do not mention the context, documents, or these instructions.
            8. Do not explain your reasoning.
            9. Produce the same answer whenever the same CONTEXT and QUESTION are provided.
            10. Format the answer using clear paragraphs and bullet points only when they improve readability.

            ==================== CONTEXT ====================

            {context}

            ==================== QUESTION ====================

            {query}

            ===================== ANSWER =====================
        """

        response = self.llm_client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
            
        )

        sources = []
        print(response.choices[0].message.content)
        for point in results.points:
            payload = point.payload
            sources.append({
                "header": payload.get("header", ""),
                "content": payload.get("content", ""),
                "page_start": payload.get("page_start"),
                "page_end": payload.get("page_end")
            })

        return {
            "answer": response.choices[0].message.content,
            "sources": sources
        }

    def generate_answer(self, query):
        return self.generate_answer_with_sources(query)["answer"]
    
    

