# Advanced Retrieval-Augmented Generation (RAG) Application

An intelligent document question-answering system built using **Python, FAISS, Sentence Transformers, LangChain, and Google Gemini**.

This project implements a modular Retrieval-Augmented Generation (RAG) pipeline that retrieves relevant information from documents and uses a Large Language Model (LLM) to generate context-aware responses.

The application transforms documents into vector embeddings, stores them in a persistent FAISS index, and performs semantic retrieval to provide relevant context for user queries. Google Gemini processes the retrieved context to generate responses.

## Key Features

- **PDF Document Processing:** Extracts text from PDF documents for knowledge-base creation.
- **Intelligent Text Chunking:** Splits large documents into manageable chunks using Recursive Character Text Splitter.
- **Semantic Embeddings:** Generates dense vector embeddings using Sentence Transformers.
- **FAISS Vector Database:** Uses Facebook AI Similarity Search (FAISS) for efficient vector similarity search.
- **Persistent Storage:** Saves FAISS indexes and document metadata locally for reuse.
- **Semantic Search:** Retrieves relevant document chunks based on query embeddings.
- **Google Gemini Integration:** Uses Gemini to generate context-aware responses from retrieved document content.
- **Configurable Retrieval:** Supports Top-K document retrieval.
- **Modular Architecture:** Separates document loading, embedding generation, vector storage, and query processing.

## Architecture

The application consists of two major pipelines: document ingestion and query processing.

### 1. Document Ingestion Pipeline

```text
       SOURCE DOCUMENTS (PDF)
                  |
                  v
           DOCUMENT LOADER
                  |
                  v
           TEXT EXTRACTION
                  |
                  v
            TEXT CHUNKING
                  |
                  v
         EMBEDDING GENERATION
                  |
                  v
          FAISS VECTOR INDEX
                  |
                  v
        METADATA SERIALIZATION
                  |
                  v
          PERSISTENT STORAGE
```

### 2. Query Processing Pipeline

```text
             USER QUERY
                  |
                  v
           QUERY EMBEDDING
                  |
                  v
          FAISS VECTOR SEARCH
                  |
                  v
         TOP-K DOCUMENT RETRIEVAL
                  |
                  v
          CONTEXT PREPARATION
                  |
                  v
             GOOGLE GEMINI
                  |
                  v
          CONTEXTUAL RESPONSE
```

## Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python 3.11 |
| LLM Provider | Google Gemini |
| LLM Integration | LangChain Google GenAI |
| Embedding Model | all-MiniLM-L6-v2 |
| Embedding Library | Sentence Transformers |
| Vector Search | FAISS |
| Numerical Processing | NumPy |
| Metadata Serialization | Pickle |
| Text Splitting | LangChain Text Splitters |
| Environment Configuration | python-dotenv |
| Package Management | uv |
| Development Environment | VS Code, Jupyter Notebook |

## Embedding Model

This project uses:

**`sentence-transformers/all-MiniLM-L6-v2`**

The model converts textual content into dense numerical vector representations.

- Embedding dimensions: 384
- Model type: Sentence Transformer
- Output: Dense vector embeddings
- Application: Semantic document retrieval

## Vector Database Implementation

The project implements a custom `FaissVectorStore` class using FAISS.

### Indexing Strategy

```python
self.index = faiss.IndexFlatL2(dim)
```

`IndexFlatL2` performs exact nearest-neighbor search using Euclidean (L2) distance.

### Storage Mechanism

The vector store maintains two persistent files:

| File | Purpose |
|---|---|
| `faiss.index` | Stores the FAISS vector index |
| `metadata.pkl` | Stores corresponding document metadata |

### Retrieval Process

When a user submits a query:

1. The query is converted into an embedding using Sentence Transformers.
2. FAISS searches the vector index using L2 distance.
3. The Top-K nearest vectors are retrieved.
4. Corresponding document metadata is extracted.
5. Retrieved content is passed to the RAG pipeline.
6. Google Gemini generates a response using the retrieved context.

## Project Structure

```text
RAG/
│
├── data/
│   ├── ipc_act.pdf
│   └── sample.txt
│
├── faiss_store/
│   ├── faiss.index
│   └── metadata.pkl
│
├── notebook/
│   └── document.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── embedding.py
│   ├── search.py
│   └── vectorstore.py
│
├── app.py
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── uv.lock
└── README.md
```

*Note: `faiss_store/` contains generated files and is not required to be committed to GitHub. It is recreated through the document ingestion pipeline.*

### Module Responsibilities

| Module | Responsibility |
|---|---|
| `data_loader.py` | Loads and extracts document content |
| `embedding.py` | Handles document chunking and embedding generation |
| `vectorstore.py` | Manages FAISS indexing, searching, saving, and loading |
| `search.py` | Handles query-based retrieval and Gemini integration |
| `app.py` | Application entry point |
| `document.ipynb` | Development and experimentation |

## Installation and Setup

### Prerequisites

- Python 3.11
- Git
- uv package manager
- Google Gemini API key

### 1. Clone the Repository

```bash
git clone https://github.com/varunkumara-y/RAG.git

cd RAG
```

### 2. Create a Virtual Environment

```bash
uv venv
```

Activate the environment on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

Using uv:

```bash
uv sync
```

Alternatively:

```bash
uv pip install -r requirements.txt
```

Ensure your dependencies include the packages required by your implementation:

```bash
uv add faiss-cpu numpy sentence-transformers
uv add langchain langchain-text-splitters
uv add langchain-google-genai python-dotenv
uv add langchain-pymupdf
```

### 4. Configure Google Gemini API

Create a `.env` file in the project root directory.

Add your Google Gemini API key and model configuration:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=your_supported_gemini_model
```

The application checks for `GOOGLE_API_KEY` or `GEMINI_API_KEY` and reads the model name from `GEMINI_MODEL`.

Obtain an API key from [Google AI Studio](https://aistudio.google.com/apikey).

**Security:** Never commit your `.env` file or expose your API key on GitHub.

### 5. Add Source Documents

Place your PDF documents inside the `data/` directory.

Example:

```text
data/
├── ipc_act.pdf
└── sample.txt
```

### 6. Build the Vector Store

Run the document ingestion pipeline to:

1. Load documents.
2. Split documents into chunks.
3. Generate embeddings.
4. Create the FAISS index.
5. Save the index and metadata locally.

The generated vector store is saved in:

```text
faiss_store/
├── faiss.index
└── metadata.pkl
```

### 7. Run the Application

```bash
uv run python app.py
```

Ensure that the application builds or loads the vector store before processing queries.

## Example Usage

The current example knowledge base uses the Indian Penal Code (IPC) Act PDF.

### Example Questions

- Explain the difference between theft and robbery.
- What are the essential elements of theft?
- Explain the concept of criminal trespass.
- What is the difference between culpable homicide and murder?
- Explain the provisions related to criminal breach of trust.

### Vector Store Usage

```python
from src.vectorstore import FaissVectorStore

store = FaissVectorStore("faiss_store")

# Build the vector database
store.build_from_documents(documents)

# Search using a query
results = store.query(
    "Explain the difference between theft and robbery.",
    top_k=3
)

for result in results:
    print(result["metadata"])
    print(result["distance"])
```

### RAG Query Usage

```python
from src.search import RAGSearch

rag = RAGSearch()

response = rag.search_and_summarize(
    "Explain the difference between theft and robbery.",
    top_k=5
)

print(response)
```

## Retrieval Configuration

The query pipeline supports configurable retrieval parameters.

| Parameter | Description |
|---|---|
| `top_k` | Number of relevant document chunks to retrieve |
| `embedding_model` | Sentence Transformer model used for embeddings |
| `persist_dir` | Directory containing the persistent FAISS index |
| `GEMINI_MODEL` | Google Gemini model configured through environment variables |

### Retrieval Distance

FAISS `IndexFlatL2` returns L2 distances, where smaller values indicate closer vectors.

These values are distances, not similarity scores. Any distance threshold should be interpreted according to the retrieval implementation.

## Future Enhancements

- Hybrid search combining semantic and keyword retrieval.
- Cross-encoder-based reranking.
- Metadata filtering and advanced retrieval strategies.
- Support for multiple document formats.
- Improved source-level citations and page tracking.
- Retrieval evaluation using Precision@K, Recall@K, and MRR.
- Conversational memory and context-aware retrieval.
- Streaming response generation.
- Web-based user interface.
- Docker-based deployment.

## Limitations and Considerations

- FAISS `IndexFlatL2` performs exact search and may become computationally expensive for very large indexes.
- The embedding model must remain consistent when building and querying the index.
- The vector database must be rebuilt when source documents or embedding configurations change.
- Generated answers should be verified against original documents, especially for legal information.
- This application is an information retrieval tool, not a substitute for professional legal advice.

## Author

**Varun Kumara Y**

GitHub: [varunkumara-y](https://github.com/varunkumara-y)

Project Repository: [Advanced RAG Application](https://github.com/varunkumara-y/RAG)

---

If you find this project useful, consider giving the repository a ⭐ on GitHub.
