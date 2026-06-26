from qdrant_client import QdrantClient
from dotenv import load_dotenv
import os
import sys
import argparse
from openai import OpenAI
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.services.generation import Generation

load_dotenv()

QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
LLM_API_KEY = os.getenv("LLM_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
LLM = os.getenv("LLM")

# Create client instances
qdrant_client = QdrantClient(
    url="https://606c5211-b945-4db1-b510-3b6085401744.sa-east-1-0.aws.cloud.qdrant.io",
    api_key=QDRANT_API_KEY
)

llm_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=LLM_API_KEY,
)


app = FastAPI(title="Defense Assistant API")

# Setup CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    query: str
    collection_name: str = "airforce"

@app.post("/api/chat")
async def chat_endpoint(request: QueryRequest):
    try:
        generator = Generation(
            llm_client=llm_client,
            qdrant_client=qdrant_client,
            collection_name=request.collection_name,
            embedding_model=EMBEDDING_MODEL,
            llm=LLM
        )
        result = generator.generate_answer_with_sources(request.query)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Serves static files for React frontend (Vite build output)
current_dir = os.path.dirname(os.path.abspath(__file__))
workspace_dir = os.path.dirname(current_dir)
frontend_dist = os.path.join(workspace_dir, "frontend", "dist")

# Mount only when the dist folder exists (after npm run build)
if os.path.exists(frontend_dist):
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")

if __name__ == "__main__":
    if len(sys.argv) > 1 and ("--query" in sys.argv or "-h" in sys.argv or "--help" in sys.argv):
        parser = argparse.ArgumentParser()
        parser.add_argument("--query", type=str, required=True)
        parser.add_argument("--collection_name", type=str, default="airforce")
        args = parser.parse_args()
        

        generator = Generation(
            llm_client=llm_client,
            qdrant_client=qdrant_client,
            collection_name="airforce",
            embedding_model=EMBEDDING_MODEL,
            llm=LLM
        )
        print(generator.generate_answer(args.query))
    else:
        import uvicorn
        print("Starting Defense Assistant server on http://127.0.0.1:8000...")
        uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)

