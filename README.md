# Defense Assistant

Defense Assistant is a document-grounded technical assistant designed for querying and analyzing defense-related documents (such as compliance audit reports). The system is built on a Retrieval-Augmented Generation (RAG) architecture that leverages **Docling** for high-fidelity PDF text/table extraction, **LLM-guided Semantic Chunking** (using a sliding window approach), **Jina Embeddings** for retrieval, and **Qdrant Vector Database** for similarity search.

---

## Architecture Overview

```mermaid
graph TD
    A[Raw PDF Document] --> B[Docling Extraction]
    B -->|Page-by-page JSON| C[Semantic Chunking via LLM]
    C -->|Contextual Chunks| D[Jina Embeddings Generation]
    D -->|1024-dim Cosine Vectors| E[Qdrant Vector DB]
    E --> F[RAG Retrieval & Generation]
    F -->|Top-12 Chunks Context| G[FastAPI Query API]
    G --> H[React/Vite Frontend]
```

1. **PDF Extraction:** Parses layout, headers, text, captions, and converts tables to markdown using `Docling`.
2. **Semantic Chunking:** A sliding window of size **10** (overlap **0**) is sent to OpenRouter LLM to group raw items into 3 to 5 cohesive semantic chunks with concise, self-contained contextual descriptions (30-100 words).
3. **Embeddings:** Vectorizes passage content using `jina-embeddings-v5-text-small` (1024 dimensions, cosine distance).
4. **Vector Store:** Stores document chunks and payloads inside a Qdrant Cloud collection.
5. **Generation:** Retrieves top **12** context chunks and uses greedy decoding (temperature **0.0**) on OpenRouter LLM (`openai/gpt-oss-120b:free`) to compile fully grounded responses.

---

## Directory Structure

```text
DefenseAssistant/
├── backend/
│   ├── evaluation/       # Evaluation scripts and dataset
│   ├── services/         # Extraction, Chunking, Indexing pipelines
│   └── main.py           # FastAPI backend server & CLI entrypoint
├── frontend/
│   ├── src/              # React components and logic
│   ├── package.json      # Node dependency file
│   └── vite.config.js    # Vite packaging config
├── .gitignore            # Git exclusions
├── .env                  # Environment secrets (Qdrant, Jina, OpenRouter)
└── README.md             # Running instructions
```

---

## Setup Instructions

### Prerequisites
* Python 3.10+ (Venv is recommended)
* Node.js (v18+) & npm

### 1. Environment Configuration
Create a `.env` file in the root directory:

```env
JINA_API_KEY="your_jina_api_key"
LLM_API_KEY="your_openrouter_api_key"
QDRANT_API_KEY="your_qdrant_api_key"
LLM="openai/gpt-oss-120b:free"
EMBEDDING_MODEL="jina-embeddings-v5-text-small"
```

### 2. Backend Installation
Setup your virtual environment and install the required Python libraries:

```bash
# Create and activate virtual environment
python -m venv .venv
# On Windows (CMD/Powershell):
.venv\Scripts\activate

# Install backend dependencies
pip install fastapi uvicorn openai qdrant-client python-dotenv docling docling-core pymupdf requests tqdm pydantic
```

### 3. Frontend Installation
Navigate to the `frontend/` folder and install packages:

```bash
cd frontend
npm install
cd ..
```

---

## Execution Guide

### Phase A: PDF Ingestion & Indexing
To extract, chunk, embed, and upload a PDF to Qdrant, run the CLI ingestion script:

```bash
python -m backend.services.ingest index --pdf "path/to/your/document.pdf" --collection "your_collection_name"
```
* **PDF Extraction:** Extracts text/tables and saves them to `Index/<pdf_name>/chunks.json`.
* **Semantic Chunks:** Runs chunking on the LLM and outputs to `Index/<pdf_name>/semantic_chunks.json`.
* **Vector Indexing:** Generates embeddings and uploads to Qdrant under the specified collection name.

To delete a Qdrant collection:
```bash
python -m backend.services.ingest delete --collection "your_collection_name"
```

---

### Phase B: Running the Web App

#### 1. Development Mode (Running Backend & Frontend Separately)
**Start Backend Server:**
```bash
python -m backend.main
```
The FastAPI documentation will be available at `http://127.0.0.1:8000/docs` (default port: `8000`).

**Start Frontend Server:**
```bash
cd frontend
npm run dev
```
Open the local URL displayed in the terminal (usually `http://localhost:5173`) to open the app UI.

#### 2. Production Mode (Single Backend Server hosting Frontend)
Build the frontend production bundle:
```bash
cd frontend
npm run build
cd ..
```
This builds static assets into `frontend/dist`. Run the FastAPI backend:
```bash
python -m backend.main
```
The web application is now fully hosted and available directly at `http://127.0.0.1:8000`.

---

### Phase C: CLI Query Mode
You can query the RAG pipeline directly from the command line without launching the web server:

```bash
python -m backend.main --query "what is the status of the contracts?" --collection_name "your_collection_name"
```

---

## Evaluation Test Suite
To evaluate the RAG pipeline's generation quality:

1. Ensure your evaluation dataset is configured at `backend/evaluation/dataset/evaluation_dataset2.json`.
2. Run the evaluation script:
   ```bash
   python -m backend.evaluation.test
   ```
3. Check the results:
   * **Individual Scores:** Saved in `backend/evaluation/results/results2.json`.
   * **Overall Accuracy:** Saved in `backend/evaluation/results/accuracy2.txt`.
