import re
from collections import defaultdict
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.bm25 = None
        self.docs: list[Document] = []
        self.doc_ids: list[str] = []
        self.refresh_bm25()

    def refresh_bm25(self):
        data = self.vector_store._collection.get(include=["documents", "metadatas"])
        self.doc_ids = data["ids"]
        self.docs = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(data["documents"], data["metadatas"])
        ]
        if self.docs:
            tokenized_corpus = [tokenize(d.page_content) for d in self.docs]
            self.bm25 = BM25Okapi(tokenized_corpus)
        else:
            self.bm25 = None

    def search(self, query: str, top_k: int = 5, fetch_k: int = 15, rrf_k: int = 60) -> list[Document]:
        # 1. Dense vector search (ChromaDB)
        vector_results = self.vector_store.similarity_search(query, k=fetch_k)

        # 2. Sparse keyword search (BM25)
        bm25_results = []
        if self.bm25:
            scores = self.bm25.get_scores(tokenize(query))
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:fetch_k]
            bm25_results = [self.docs[i] for i in top_indices if scores[i] > 0]

        rrf_scores = defaultdict(float)
        doc_map: dict[str, Document] = {}

        for result_list in (vector_results, bm25_results):
                    for rank, doc in enumerate(result_list):
                        # Use content + source as a stable deduplication key
                        key = f"{doc.metadata.get('source', '')}::{doc.page_content}"
                        doc_map[key] = doc
                        rrf_scores[key] += 1.0 / (rrf_k + rank + 1)

        ranked_keys = sorted(rrf_scores, key=lambda k: rrf_scores[k], reverse=True)[:top_k]
        return [doc_map[k] for k in ranked_keys]