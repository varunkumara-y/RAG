from src.data_loader import load_all_documents
from src.embedding import EmbeddingPipeline
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch

# Example usage
if __name__ == "__main__":
    rag_search = RAGSearch()
    query = "Explain the difference between theft and robbery."
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)