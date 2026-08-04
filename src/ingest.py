"""Ingestion: raw_text/*.txt -> chunks -> embeddings -> ChromaDB.

Extracted from src/notebook.ipynb; the notebook stays as the exploration log, this
module is the reproducible path.

    python -m src.ingest                                  # defaults (500/100)
    python -m src.ingest --chunk-size 1000 --chunk-overlap 200
    python -m src.ingest --reset                          # drop the collection first

Design notes (see storyline.md §9-§10 for how each was learned the hard way):

* Each .txt carries a provenance header above a 72-dash separator. That is citation
  metadata, not answer text, so it is lifted into Document.metadata and never
  reaches the embeddings.
* Files are globbed in sorted order: filesystem order is not stable, and document
  order determines chunk order, which determines what lands in the store.
* Chunk ids are deterministic (`<source_file>:<n>`) and writes use upsert, so
  re-running is idempotent rather than appending a second copy of the corpus.
* The collection name encodes model + chunking strategy + size, so two chunking
  experiments cannot silently merge into one index.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterable

import chromadb
import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
TEXT_DIR = ROOT / "data" / "raw_text"
VECTOR_DIR = ROOT / "data" / "vector_store"

HEADER_SEP = "-" * 72
DEFAULT_MODEL = "all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 100


def collection_name_for(model_name: str, chunk_size: int, chunk_overlap: int) -> str:
    """A collection is defined by its model + chunking; put that in the name."""
    short = model_name.split("/")[-1].replace("-", "").lower()
    return f"itr_{short}_fixed{chunk_size}_{chunk_overlap}"


# --------------------------------------------------------------------------- load


def load_docs(doc_directory: Path | str = TEXT_DIR, verbose: bool = True) -> list[Document]:
    """Read every .txt into a Document, with the provenance header split into metadata."""
    directory = Path(doc_directory)
    all_docs: list[Document] = []

    # sorted(): filesystem order is not stable across machines or rewrites.
    files = [p for p in sorted(directory.glob("**/*.txt")) if not p.name.startswith(".")]
    if verbose:
        print(f"Found {len(files)} files in {directory}")

    for path in files:
        text = path.read_text(encoding="utf-8")
        metadata: dict[str, Any] = {"source": str(path), "source_file": path.name}

        if HEADER_SEP in text:
            header, body = text.split(HEADER_SEP, 1)
            for line in header.strip().splitlines():
                if ": " in line:
                    key, value = line.split(": ", 1)
                    metadata[key.strip()] = value.strip()
            text = body

        all_docs.append(Document(page_content=text.strip(), metadata=metadata))
        if verbose:
            print(f"  {path.name}: {len(text.split())} words")

    if verbose:
        print(f"Total documents loaded: {len(all_docs)}")
    return all_docs


# --------------------------------------------------------------------------- split


def split_docs(
    documents: Iterable[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    verbose: bool = True,
) -> list[Document]:
    """Split into chunks. NOTE: length_function=len counts CHARACTERS, not tokens."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    splits = splitter.split_documents(list(documents))
    if verbose:
        print(f"Created {len(splits)} chunks (size={chunk_size}, overlap={chunk_overlap})")
    return splits


# ----------------------------------------------------------------------- embedding


class EmbeddingManager:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self.model: SentenceTransformer | None = None
        self._load_model()

    def _load_model(self) -> None:
        if self.model is None:
            print(f"Loading model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            # get_embedding_dimension(): the older get_sentence_embedding_dimension()
            # is a deprecated alias that raises FutureWarning.
            print(f"Model loaded. Embedding dimension: {self.model.get_embedding_dimension()}")

    def generate_embeddings(self, texts: list[str], verbose: bool = True) -> np.ndarray:
        if self.model is None:
            self._load_model()
        if verbose:
            print(f"Generating embeddings for {len(texts)} texts...")
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        if verbose:
            print(f"Embeddings shape: {embeddings.shape}")
        return embeddings


# -------------------------------------------------------------------- vector store


class VectorStore:
    def __init__(self, collection_name: str, persist_directory: Path | str = VECTOR_DIR,
                 description: str = ""):
        self.collection_name = collection_name
        self.persist_directory = str(persist_directory)
        self.description = description or f"ITR corpus, collection {collection_name}"
        self.client = None
        self.collection = None
        self._initialize_store()

    def _initialize_store(self) -> None:
        try:
            Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=self.persist_directory)
            # NOTE: metadata= applies only at creation. Chroma ignores it for a
            # collection that already exists, so editing this description does
            # nothing until the collection is deleted (see .reset()).
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": self.description},
            )
            print(f"Vector store ready. Collection: {self.collection_name}")
            print(f"Existing documents in collection: {self.collection.count()}")
        except Exception as exc:
            print(f"Error initializing vector store: {exc}")
            raise

    def reset(self) -> None:
        """Drop and recreate the collection - the only way to change its metadata."""
        try:
            self.client.delete_collection(self.collection_name)
            print(f"Deleted collection {self.collection_name}")
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name, metadata={"description": self.description}
        )

    def add_documents(self, documents: list[Document], embeddings: np.ndarray) -> None:
        if len(documents) != embeddings.shape[0]:
            raise ValueError("Number of documents and embeddings must match.")

        # Deterministic per-file ids: re-running overwrites the same rows instead
        # of appending a second copy of the corpus under fresh uuid4()s.
        ids: list[str] = []
        per_file: dict[str, int] = {}
        for doc in documents:
            source = doc.metadata.get("source_file", "unknown")
            index = per_file.get(source, 0)
            per_file[source] = index + 1
            ids.append(f"{source}:{index}")

        self.collection.upsert(
            ids=ids,
            metadatas=[doc.metadata for doc in documents],
            documents=[doc.page_content for doc in documents],
            embeddings=[e.tolist() for e in embeddings],
        )
        print(f"Upserted {len(documents)} chunks. Total in collection: {self.collection.count()}")


# ------------------------------------------------------------------------- driver


def build_index(
    text_dir: Path | str = TEXT_DIR,
    model_name: str = DEFAULT_MODEL,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    reset: bool = False,
) -> tuple[VectorStore, EmbeddingManager]:
    docs = load_docs(text_dir)
    chunks = split_docs(docs, chunk_size, chunk_overlap)

    embedder = EmbeddingManager(model_name)
    store = VectorStore(
        collection_name=collection_name_for(model_name, chunk_size, chunk_overlap),
        description=(f"ITR corpus (official Income Tax Dept HTML pages), "
                     f"{model_name}, fixed-size chunks {chunk_size}/{chunk_overlap}"),
    )
    if reset:
        store.reset()

    embeddings = embedder.generate_embeddings([c.page_content for c in chunks])
    store.add_documents(chunks, embeddings)
    return store, embedder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--reset", action="store_true", help="drop the collection first")
    args = parser.parse_args()

    build_index(
        model_name=args.model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        reset=args.reset,
    )


if __name__ == "__main__":
    main()
