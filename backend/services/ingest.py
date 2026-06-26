from qdrant_client import QdrantClient
from backend.services.extract_text import ExtractText
from backend.services.indexer import Indexer
from backend.services.semanticchunker import SemanticChunker
from dotenv import load_dotenv
import os, tqdm
import argparse

load_dotenv()

parser=argparse.ArgumentParser()

QDRANT_API_KEY=os.getenv("QDRANT_API_KEY")
LLM_API_KEY=os.getenv("LLM_API_KEY")
EMBEDDING_MODEL=os.getenv("EMBEDDING_MODEL")
LLM=os.getenv("LLM")

if __name__ == "__main__":

    qdrant_client = QdrantClient(
        url="https://606c5211-b945-4db1-b510-3b6085401744.sa-east-1-0.aws.cloud.qdrant.io",
        api_key=QDRANT_API_KEY
    )

    parser = argparse.ArgumentParser(description="Defense Assistant CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ---------------- Index Command ---------------- #
    index_parser = subparsers.add_parser(
        "index",
        help="Index a PDF into Qdrant"
    )
    index_parser.add_argument(
        "--pdf",
        type=str,
        required=True,
        help="Path to PDF"
    )
    index_parser.add_argument(
        "--collection",
        type=str,
        default="test",
        help="Qdrant collection name"
    )

    # ---------------- Delete Command ---------------- #
    delete_parser = subparsers.add_parser(
        "delete",
        help="Delete a Qdrant collection"
    )
    delete_parser.add_argument(
        "--collection",
        type=str,
        required=True,
        help="Collection name"
    )

    args = parser.parse_args()

    # ====================================================
    # INDEX
    # ====================================================
    if args.command == "index":

        os.makedirs(r"D:\Desktop\Projects\DefenseAssistant\Index", exist_ok=True)

        pdf_name = os.path.basename(args.pdf)
        path = rf"D:\Desktop\Projects\DefenseAssistant\Index\{pdf_name}"
        os.makedirs(path, exist_ok=True)

        docling_items = rf"{path}\chunks.json"
        final_chunks = rf"{path}\semantic_chunks.json"
        embedding_path = rf"{path}\chunks_with_embedding.json"

        Docling = ExtractText(args.pdf, docling_items)
        Docling.extract_text()

        LLMchunks = SemanticChunker(
            docling_items,
            final_chunks,
            LLM_API_KEY,
            LLM,
            10,
            0
        )
        LLMchunks.run()

        Embedder = Indexer(
            final_chunks,
            embedding_path,
            EMBEDDING_MODEL,
            qdrant_client
        )

        Embedder.create_embedding()
        Embedder.upload_chunk_to_qdrant(args.collection, 50)

        print("✅ Indexing completed.")

    # ====================================================
    # DELETE
    # ====================================================
    elif args.command == "delete":

        qdrant_client.delete_collection(
            collection_name=args.collection
        )

        print(f"✅ Collection '{args.collection}' deleted.")