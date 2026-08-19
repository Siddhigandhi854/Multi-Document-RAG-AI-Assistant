# Multi-Document RAG AI Assistant

A professional, Retrieval-Augmented Generation (RAG) assistant that allows users to upload multiple documents (PDF, DOCX, TXT) and ask questions about them. The system generates answers strictly grounded in the retrieved content, provides precise source citations, and maintains conversational context.

Built with a modular, lightweight, and interview-ready architecture using Python, Streamlit, FAISS, and the Google Gemini API.

---

## Architecture Overview

```mermaid
graph TD
    %% Ingestion Flow
    A[Documents: PDF, DOCX, TXT] --> B[src/ingestion.py]
    B -->|Extract Text & Metadata| C[src/chunking.py]
    C -->|Split into Chunks| D[src/embeddings.py]
    D -->|Generate Embeddings via Gemini API| E[src/vector_store.py]
    E -->|Add vectors to direct FAISS index| F[FAISS Vector Store]
    
    %% Retrieval Flow
    UserQuery[User Query] --> G[src/conversation.py]
    G -->|Condense query with history| H[src/retrieval.py]
    H -->|Similarity Search & Thresholding| F
    F -->|Retrieve Chunks + Scores| I[src/llm.py]
    I -->|Strict Grounded Prompt| J[Gemini API]
    J -->|Grounded Answer + Citations| K[Streamlit UI Dashboard]
```

---

## Key Features & Pipeline Components

### 1. Document Ingestion (`src/ingestion.py`)
- Supports **PDF**, **DOCX**, and **TXT** files.
- Extracts text page-by-page (retaining page numbers for PDFs) or by document sections.
- Normalizes whitespaces, filters out empty files, and raises clear, descriptive errors for extraction failures.

### 2. Configurable Chunking (`src/chunking.py`)
- Implements a custom pure-python `SimpleRecursiveTextSplitter` mimicking standard RAG text splitters.
- Splits documents recursively using paragraph boundaries (`\n\n`), lines (`\n`), word boundaries (` `), and characters.
- Default settings: `chunk_size = 800` characters (~120-160 words) and `chunk_overlap = 120` characters. This ensures coherent paragraph chunks while carrying context over chunk boundaries.

### 3. Embeddings & Vector Database (`src/embeddings.py` & `src/vector_store.py`)
- Employs Google's TPU-accelerated `text-embedding-004` model.
- Vector store is built directly on `faiss.IndexFlatIP` (Inner Product) to avoid heavy framework overhead.
- Document and query vectors are L2-normalized upon indexing and searching. In normalized hyperspace, the **Inner Product is mathematically identical to Cosine Similarity**.
- Chunks and metadata caches are saved locally to disk (`.faiss_store/`) to avoid re-embedding files.

### 4. Semantic Retrieval & Similarity Thresholding (`src/retrieval.py`)
- Retrieves the top-K relevant chunks based on Cosine Similarity.
- Implements an optional similarity threshold slider (default: `0.30`).
- If no chunks meet the similarity threshold, the search query is flagged as *insufficient context*. The LLM generation is bypassed entirely, and the system responds with a grounded warning, preventing hallucinations.

### 5. Grounded RAG Prompt (`src/prompts.py`)
- Uses strict prompt instructions directing the Gemini model to answer *only* using the supplied context.
- Instructs the model to declare if the answer is missing from the documents and to cite exact filenames and page numbers.

### 6. Conversational Memory (`src/conversation.py`)
- Maintains chat history.
- Uses a **query condensation** step: if conversation history exists, the user's follow-up question is rewritten into a self-contained search query before querying the vector store (e.g., resolving pronouns like "it" or "this").

### 7. Evaluation Framework (`evaluation/`)
- Contains a test dataset (`questions.json`) mapping queries to expected documents and answers.
- `evaluate_retrieval.py` calculates offline performance metrics:
  - **Hit Rate**: % of queries where the correct document was retrieved in Top-K.
  - **Mean Reciprocal Rank (MRR)**: Evaluates the rank order quality of retrieval.
  - **Key Point Recall**: Verifies if expected answer points are present in the context.

---

## Technical Design Decisions

- **Why Gemini Embeddings over local Sentence Transformers?**
  Installing local PyTorch and Sentence Transformers packages downloads ~2GB of binaries. In local environments running newer Python releases (e.g., Python 3.14) on Windows with Unicode path names (such as em-dashes `—`), PyTorch wheels are not available, and compiling older numpy/pillow versions fails due to build-system encoding bugs. Moving embeddings to Gemini's API keeps the package list 100% pre-compiled, lightweight, fast, and stable across all platforms.
- **Why Direct FAISS instead of LangChain wrappers?**
  Eliminating the heavy `langchain` and `langchain-community` frameworks speeds up container startup, removes dependency resolution backtracking, and shows interviewers that you understand low-level vector indexing, L2 normalization, and metric calculations.

---

## Setup & Installation

### Prerequisites
- Python 3.10 to 3.14
- Google Gemini API Key

### Installation Steps
1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/multi-document-rag-ai.git
   cd multi-document-rag-ai
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On macOS/Linux:
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Configure environment variables:
   Create a `.env` file in the root directory (use `.env.example` as a template):
   ```bash
   GEMINI_API_KEY=your_api_key_here
   ```

---

## Running the Project

### 1. Launch the Streamlit Web App
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser to view the clean, professional dashboard.

### 2. Run Automated Unit Tests
Verify the pipeline modules (ingestion, chunking, retrieval math, query condensation, and LLM configuration) run offline without errors:
```bash
python -m pytest tests/
```

### 3. Run Retrieval Evaluation
Builds the sample documents index and evaluates search accuracy against the test dataset:
```bash
python evaluation/evaluate_retrieval.py
```

---

## Limitations & Future Improvements
- **Offline LLM Generation**: The generation phase still requires the Gemini API. Future iterations could support local models (e.g. Llama 3 via Ollama) for complete offline privacy.
- **Advanced Text Extraction**: Complex tables or scanned images in PDFs are currently ignored. Adding OCR (e.g. PyTesseract) would enhance document coverage.
- **Hallucination Evaluation**: The evaluation script focuses on retrieval. Future updates can include LLM-as-a-judge frameworks (e.g., Ragas) to evaluate answer groundedness.
