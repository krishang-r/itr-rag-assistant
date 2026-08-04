"""Retrieval: embed a query, score it against the indexed chunks, return the best.

    python -m src.retrieve "Can I claim HRA in the new regime?" --top-k 3

`RAGRetriever.retrieve()` returns a list of `(Document, score)` tuples ordered by
descending cosine similarity. It is a *list of tuples*, not a list of dicts - the
notebook version's type hint claimed otherwise, and any caller indexing it as
`doc['content']` got a TypeError (storyline.md §10).

Scoring is done in numpy over the whole collection rather than through Chroma's own
`collection.query()`. For a 150-chunk corpus that is instant and keeps the exact
cosine score visible, which the Phase 4 evaluation needs. It is O(n) per query and
should become `collection.query()` at a corpus size where that matters.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
from langchain_core.documents import Document
from sklearn.metrics.pairwise import cosine_similarity

from src.ingest import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MODEL,
    EmbeddingManager,
    VectorStore,
    collection_name_for,
)


class RAGRetriever:
    def __init__(self, vectorstore: VectorStore, embedding_manager: EmbeddingManager):
        self.vectorstore = vectorstore
        self.embedding_manager = embedding_manager
        self._cache: dict[str, Any] | None = None

    def _load_collection(self) -> dict[str, Any]:
        """Pull documents + embeddings once and reuse them across queries."""
        if self._cache is None:
            raw = self.vectorstore.collection.get(
                include=["documents", "embeddings", "metadatas"]
            )
            self._cache = {
                "documents": raw["documents"],
                "embeddings": np.array(raw["embeddings"]),
                "metadatas": raw["metadatas"],
            }
        return self._cache

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        similarity_threshold: float = 0.0,
        verbose: bool = False,
    ) -> list[tuple[Document, float]]:
        if verbose:
            print(f"Retrieving for: {query!r} (top_k={top_k}, threshold={similarity_threshold})")

        collection = self._load_collection()
        if len(collection["documents"]) == 0:
            return []

        query_embedding = self.embedding_manager.generate_embeddings([query], verbose=False)[0]
        similarities = cosine_similarity([query_embedding], collection["embeddings"])[0]

        results: list[tuple[Document, float]] = []
        for i, score in enumerate(similarities):
            if score >= similarity_threshold:
                doc = Document(
                    page_content=collection["documents"][i],
                    metadata=collection["metadatas"][i],
                )
                results.append((doc, float(score)))

        results.sort(key=lambda pair: pair[1], reverse=True)
        return results[:top_k]


def build_retriever(
    model_name: str = DEFAULT_MODEL,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> RAGRetriever:
    """Open the existing collection for the given config and wrap it in a retriever."""
    embedder = EmbeddingManager(model_name)
    store = VectorStore(collection_name=collection_name_for(model_name, chunk_size, chunk_overlap))
    if store.collection.count() == 0:
        raise RuntimeError(
            f"Collection {store.collection_name!r} is empty. Run: python -m src.ingest"
        )
    return RAGRetriever(store, embedder)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    args = parser.parse_args()

    retriever = build_retriever(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    results = retriever.retrieve(args.query, top_k=args.top_k, similarity_threshold=args.threshold)

    print(f"\nQuery: {args.query}\n")
    for rank, (doc, score) in enumerate(results, 1):
        print(f"[{rank}] score={score:.3f}  {doc.metadata.get('source_file')}")
        print(f"    {doc.page_content[:220].strip()}...")
        print()


if __name__ == "__main__":
    main()
