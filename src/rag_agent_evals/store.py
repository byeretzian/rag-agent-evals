"""Chroma-backed retriever.

Uses Chroma's built-in local embedding model (all-MiniLM-L6-v2, ONNX), so ingesting and
the retrieval evals need no API key and cost nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import chromadb

from rag_agent_evals.config import Settings
from rag_agent_evals.documents import Chunk


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    distance: float


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[RetrievedChunk]: ...


class ChromaStore:
    def __init__(self, settings: Settings) -> None:
        self._client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        self.collection_name = settings.collection_name

    def _collection(self):
        return self._client.get_or_create_collection(
            self.collection_name, metadata={"hnsw:space": "cosine"}
        )

    def reset(self) -> None:
        if self.collection_name in [c.name for c in self._client.list_collections()]:
            self._client.delete_collection(self.collection_name)

    def add(self, chunks: list[Chunk], batch_size: int = 128) -> None:
        collection = self._collection()
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            collection.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[c.metadata() for c in batch],
            )

    def count(self) -> int:
        return self._collection().count()

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        collection = self._collection()
        if collection.count() == 0:
            raise RuntimeError(
                f"Collection {self.collection_name!r} is empty. Run `rag-evals ingest` first "
                "with the same RAG_CHUNK_SIZE / RAG_CHUNK_OVERLAP."
            )
        res = collection.query(query_texts=[query], n_results=k)
        out = []
        for cid, doc, meta, dist in zip(
            res["ids"][0],
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
            strict=True,
        ):
            chunk = Chunk(
                id=cid,
                page=meta["page"],
                title=meta["title"],
                heading=meta["heading"] or None,
                url=meta["url"],
                text=doc,
            )
            out.append(RetrievedChunk(chunk, dist))
        return out
