"""Persistent, policy-scoped dense and BM25 retrieval backed by local Qdrant."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
import uuid

from qdrant_client import QdrantClient, models

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # A clear error is raised only when lexical search is used.
    BM25Okapi = None


COLLECTION_NAME = "claimguard_policies"
DEFAULT_VECTOR_SIZE = 3072


def _get(item, key, default=None):
    return item.get(key, default) if isinstance(item, dict) else getattr(item, key, default)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


class VectorStore:
    def __init__(self, path: str | Path = "./qdrant_data", embedder=None,
                 vector_size: int | None = None):
        self.path = str(path)
        self.client = QdrantClient(location=":memory:") if self.path == ":memory:" else QdrantClient(path=self.path)
        self.embedder = embedder
        self.vector_size = vector_size
        self._collection_ready = False
        if self.client.collection_exists(COLLECTION_NAME):
            self._collection_ready = True
            info = self.client.get_collection(COLLECTION_NAME)
            size = info.config.params.vectors.size
            if self.vector_size and size != self.vector_size:
                raise ValueError(f"Existing Qdrant collection uses vector size {size}, not {self.vector_size}")
            self.vector_size = size

    def close(self):
        self.client.close()

    def _embed(self, texts: list[str]):
        if self.embedder is None:
            raise RuntimeError("An embedding provider is required; configure Gemini or inject an offline embedder")
        if callable(self.embedder):
            result = self.embedder(texts)
        elif hasattr(self.embedder, "embed_documents"):
            result = self.embedder.embed_documents(texts)
        elif hasattr(self.embedder, "embed"):
            result = self.embedder.embed(texts)
        else:
            raise TypeError("embedder must be callable or expose embed/ embed_documents")
        return result

    def _ensure_collection(self, vector_size: int):
        if self._collection_ready:
            if vector_size != self.vector_size:
                raise ValueError(f"Embedding size {vector_size} does not match collection size {self.vector_size}")
            return
        self.vector_size = self.vector_size or vector_size
        if vector_size != self.vector_size:
            raise ValueError(f"Embedding size {vector_size} does not match configured size {self.vector_size}")
        self.client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(size=self.vector_size, distance=models.Distance.COSINE),
        )
        self._collection_ready = True

    @staticmethod
    def _payload(policy_id, chunk):
        return {
            "policy_id": policy_id,
            "source_document": _get(chunk, "source_document", ""),
            "page": int(_get(chunk, "page", 1)),
            "section": _get(chunk, "section", "Page 1"),
            "chunk_id": _get(chunk, "chunk_id", ""),
            "policy_hash": _get(chunk, "policy_hash", ""),
            "text": _get(chunk, "text", ""),
            "display_name": _get(chunk, "display_name", ""),
        }

    def upsert_policy(self, policy_id: str, chunks, embeddings=None) -> int:
        chunks = list(chunks)
        if not chunks:
            self.delete_policy(policy_id)
            return 0
        if embeddings is None:
            embeddings = self._embed([_get(chunk, "text", "") for chunk in chunks])
        vectors = [list(map(float, vector)) for vector in embeddings]
        if len(vectors) != len(chunks):
            raise ValueError("The embedding count must match the number of chunks")
        if not vectors[0]:
            raise ValueError("Embeddings must contain at least one dimension")
        self._ensure_collection(len(vectors[0]))
        if any(len(vector) != self.vector_size for vector in vectors):
            raise ValueError("All embeddings must have the collection vector size")
        points = []
        for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
            payload = self._payload(policy_id, chunk)
            identity = f"{policy_id}:{payload['chunk_id'] or index}"
            points.append(models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, identity)),
                                             vector=vector, payload=payload))
        self.client.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
        # Replace semantics: stale points from an earlier, longer version disappear.
        active = {point.id for point in points}
        for old in self.client.scroll(collection_name=COLLECTION_NAME,
                                      scroll_filter=self._policy_filter(policy_id),
                                      with_payload=False, limit=10000)[0]:
            if old.id not in active:
                self.client.delete(collection_name=COLLECTION_NAME,
                                   points_selector=models.PointIdsList(points=[old.id]), wait=True)
        return len(points)

    @staticmethod
    def _policy_filter(policy_id: str):
        return models.Filter(must=[models.FieldCondition(key="policy_id", match=models.MatchValue(value=policy_id))])

    def _all_points(self, policy_id: str):
        if not self._collection_ready:
            return []
        points, _ = self.client.scroll(collection_name=COLLECTION_NAME,
                                       scroll_filter=self._policy_filter(policy_id),
                                       with_payload=True, limit=10000)
        return points

    def list_policies(self) -> list[dict]:
        groups = defaultdict(list)
        if self._collection_ready:
            offset = None
            while True:
                points, offset = self.client.scroll(collection_name=COLLECTION_NAME, offset=offset,
                                                     with_payload=True, limit=1000)
                for point in points:
                    groups[point.payload["policy_id"]].append(point.payload)
                if offset is None:
                    break
        result = []
        for policy_id, payloads in sorted(groups.items()):
            first = payloads[0]
            result.append({"policy_id": policy_id,
                           "display_name": first.get("display_name") or policy_id.replace("_", " ").title(),
                           "source_document": first.get("source_document", ""),
                           "chunk_count": len(payloads), "is_synthetic": policy_id == "policy_v1",
                           "policy_hash": first.get("policy_hash", "")})
        return result

    def get_policy_chunks(self, policy_id: str) -> list[dict]:
        points = self._all_points(policy_id)
        def document_order(point):
            match = re.search(r"_p(\d+)_c(\d+)$", point.payload.get("chunk_id", ""))
            return (point.payload.get("page", 0),
                    int(match.group(2)) if match else 0,
                    point.payload.get("chunk_id", ""))

        points.sort(key=document_order)
        return [dict(point.payload) for point in points]

    def delete_policy(self, policy_id: str) -> bool:
        if not self._collection_ready:
            return False
        existed = bool(self._all_points(policy_id))
        self.client.delete(collection_name=COLLECTION_NAME,
                           points_selector=models.FilterSelector(filter=self._policy_filter(policy_id)), wait=True)
        return existed

    def hybrid_search(self, policy_id: str, query: str, query_vector=None, top_k: int = 6) -> list[dict]:
        if top_k <= 0:
            return []
        if not self._collection_ready:
            return []
        if query_vector is None:
            query_vector = self._embed([query])[0]
        query_vector = list(map(float, query_vector))
        chunks = self.get_policy_chunks(policy_id)
        if not chunks:
            return []
        dense = self.client.query_points(collection_name=COLLECTION_NAME, query=query_vector,
                                         query_filter=self._policy_filter(policy_id),
                                         with_payload=True, limit=len(chunks)).points
        if BM25Okapi is None:
            raise ImportError("Install rank-bm25 to use hybrid policy search")
        corpus = [_tokens(f"{chunk.get('section', '')} {chunk.get('text', '')}") for chunk in chunks]
        bm25_scores = BM25Okapi(corpus).get_scores(_tokens(query))
        dense_by_id = {point.payload["chunk_id"]: float(point.score) for point in dense}
        dense_order = sorted(chunks, key=lambda c: (-dense_by_id.get(c["chunk_id"], float("-inf")), c["chunk_id"]))
        bm_order = sorted(range(len(chunks)), key=lambda i: (-float(bm25_scores[i]), chunks[i]["chunk_id"]))
        dense_rank = {chunk["chunk_id"]: rank for rank, chunk in enumerate(dense_order, 1)}
        bm_rank = {chunks[index]["chunk_id"]: rank for rank, index in enumerate(bm_order, 1)}
        results = []
        for index, chunk in enumerate(chunks):
            chunk_id = chunk["chunk_id"]
            results.append({**chunk, "chunk": dict(chunk),
                            "dense_score": dense_by_id.get(chunk_id, 0.0),
                            "bm25_score": float(bm25_scores[index]),
                            "rrf_score": 1 / (60 + dense_rank[chunk_id]) + 1 / (60 + bm_rank[chunk_id])})
        results.sort(key=lambda item: (-item["rrf_score"], item["chunk_id"]))
        return results[:top_k]

