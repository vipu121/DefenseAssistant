from qdrant_client.models import Distance, VectorParams
import json, requests, time, os
from dotenv import load_dotenv
from tqdm import tqdm
from qdrant_client.models import PointStruct

load_dotenv()

INPUT_FILE = "D:\Desktop\Projects\DefenseAssistant\semantic_chunks.json"
OUTPUT_FILE = "chunks_with_embeddings.json"

JINA_API_KEY = os.getenv("JINA_API_KEY")


class Indexer:
    def __init__(self,input_path,out_path,embedding_model,qdrant_clinet):

        self.input_path=input_path
        self.output_path=out_path
        self.embedding_model=embedding_model
        self.Batch_size=50
        self.chunks={}
        self.qdrant_client=qdrant_clinet

        self.url = "https://api.jina.ai/v1/embeddings"

        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {JINA_API_KEY}"
        }


    def prepare_chunks(self):
        try:
            with open(
                self.output_path,
                "r",
                encoding="utf-8"
            ) as f:
                data = json.load(f)

            print(
                f"Resuming from existing file: {self.output_path}"
            )

        except FileNotFoundError:

            with open(
                self.input_path,
                "r",
                encoding="utf-8"
            ) as f:
                data = json.load(f)

            print(
                f"Starting from input file: {self.input_path}"
            )
        self.chunks=data["chunks"]
       
        return data

    def create_embedding(self):

        data=self.prepare_chunks()
        pending_indices = [
            i
            for i, chunk in enumerate(self.chunks)
            if "embedding" not in chunk
        ]

        print(
            f"Remaining chunks: {len(pending_indices)}"
        )

        # --------------------------------------------------
        # Process batches
        # --------------------------------------------------

        for batch_start in range(
            0,
            len(pending_indices),
            self.Batch_size
        ):

            batch_indices = pending_indices[
                batch_start:
                batch_start + self.Batch_size
            ]

            texts = [
                self.chunks[i]["header"]+self.chunks[i]["content"]
                for i in batch_indices
            ]

            payload = {
                "model": self.embedding_model,
                "task": "retrieval.passage",
                "normalized": True,
                "input": texts
            }

            try:

                response = requests.post(
                    self.url,
                    headers=self.headers,
                    json=payload,
                    timeout=120
                )

                response.raise_for_status()

                embeddings = response.json()["data"]

                for idx, emb in zip(
                    batch_indices,
                    embeddings
                ):
                    self.chunks[idx]["embedding"] = (
                        emb["embedding"]
                    )

                # Save after every batch
                with open(
                    self.output_path,
                    "w",
                    encoding="utf-8"
                ) as f:
                    json.dump(
                        data,
                        f,
                        indent=2,
                        ensure_ascii=False
                    )

                print(
                    f"Processed batch "
                    f"{batch_start // self.Batch_size + 1} "
                    f"({len(batch_indices)} chunks)"
                )

                time.sleep(0.5)

            except Exception as e:

                print(
                    f"Failed batch starting at "
                    f"index {batch_start}"
                )

                print(e)

                break
            
    def create_qdrant_collection(self,collection_name,vector_size):

        self.qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE
            )
        )
        print(self.qdrant_client.get_collections())

    def delete_qdrant_collection(self,collection_name):

        self.qdrant_client.delete_collection(
            collection_name=collection_name
        )
        # print(self.qdrant_client.get_collections())

    def all_qdrant_collection(self):
        return self.qdrant_client.get_collections()

    def create_collection_if_not_exists(
        self,
        collection_name,
        vector_size
    ):

        collections = self.qdrant_client.get_collections()

        existing = {
            c.name
            for c in collections.collections
        }

        if collection_name in existing:

            print(
                f"Collection '{collection_name}' already exists"
            )

            return

        self.create_qdrant_collection(collection_name,vector_size)

        print(
            f"Collection '{collection_name}' created"
        )

    def upload_chunk_to_qdrant(self,collection_name,batch_size):

        self.create_collection_if_not_exists(collection_name,1024)

        with open(
            self.output_path,
            "r",
            encoding="utf-8"
        ) as f:
            data = json.load(f)

        chunks = data["chunks"]

        for start in tqdm(
            range(0, len(chunks), batch_size)
        ):

            batch = chunks[
                start:start + batch_size
            ]

            points = []

            for idx, chunk in enumerate(
                batch,
                start=start
            ):

                points.append(
                    PointStruct(
                        id=idx,

                        vector=chunk["embedding"],

                        payload={

                            "header":
                                chunk.get(
                                    "header",
                                    ""
                                ),

                            "content":
                                chunk.get(
                                    "content",
                                    ""
                                ),

                            "chunk_type":
                                chunk.get(
                                    "chunk_type",
                                    ""
                                ),

                            "page_start":
                                chunk.get(
                                    "page_start"
                                ),

                            "page_end":
                                chunk.get(
                                    "page_end"
                                ),

                            "window_start":
                                chunk.get(
                                    "window_start"
                                ),

                            "window_end":
                                chunk.get(
                                    "window_end"
                                )
                        }
                    )
                )

            self.qdrant_client.upsert(
                collection_name=collection_name,
                points=points,
                wait=True
            )

        print(
            f"Uploaded {len(chunks)} chunks"
        )
