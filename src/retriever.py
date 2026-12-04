import os
import re
from pathlib import Path

import numpy as np

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None
try:
    from google import genai
except ImportError:
    genai = None
try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

from src.chunker import PolicyChunk, load_and_chunk_policy


EMBEDDING_MODEL = "gemini-embedding-001"


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


class HybridPolicyRetriever:
    def __init__(self, policy_path: str = "data/policy_v1.md",
                 cache_path: str = "data/embeddings_cache.npz"):
        if BM25Okapi is None or genai is None or load_dotenv is None:
            raise ImportError("Install rank-bm25, google-genai, and python-dotenv to retrieve policies")
        load_dotenv()
        self.chunks, self.policy_hash = load_and_chunk_policy(policy_path)
        self.cache_path = Path(cache_path)
        self.client = None
        cached = self._load_cache()
        if cached is None:
            self.embeddings = self._embed([chunk.text for chunk in self.chunks])
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.cache_path, policy_hash=self.policy_hash,
                                chunk_ids=np.array([c.chunk_id for c in self.chunks]),
                                embeddings_matrix=self.embeddings)
        else:
            self.embeddings = cached
        corpus = [f"{chunk.section} {chunk.text}" for chunk in self.chunks]
        self.bm25 = BM25Okapi([_tokens(text) for text in corpus])

    def _load_cache(self):
        if not self.cache_path.exists():
            return None
        with np.load(self.cache_path, allow_pickle=False) as cache:
            ids = [str(item) for item in cache["chunk_ids"]]
            expected = [chunk.chunk_id for chunk in self.chunks]
            if str(cache["policy_hash"].item()) != self.policy_hash or ids != expected:
                return None
            matrix = cache["embeddings_matrix"]
            if matrix.shape[0] != len(self.chunks):
                return None
            return matrix

    def _embed(self, contents: list[str]) -> np.ndarray:
        if self.client is None:
            self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        response = self.client.models.embed_content(model=EMBEDDING_MODEL, contents=contents)
        return np.asarray([item.values for item in response.embeddings], dtype=float)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        query_vector = self._embed([query])[0]
        return self._rank_query_vector(query, query_vector, top_k)

    def _rank_query_vector(self, query: str, query_vector: np.ndarray,
                           top_k: int) -> list[dict]:
        norms = np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_vector)
        similarities = np.divide(self.embeddings @ query_vector, norms,
                                 out=np.zeros(len(self.chunks)), where=norms != 0)
        vec_order = np.argsort(-similarities, kind="stable")
        bm25_scores = np.asarray(self.bm25.get_scores(_tokens(query)))
        bm25_order = np.argsort(-bm25_scores, kind="stable")
        vec_ranks = {int(idx): rank for rank, idx in enumerate(vec_order, 1)}
        bm25_ranks = {int(idx): rank for rank, idx in enumerate(bm25_order, 1)}
        ranked = []
        for idx in range(len(self.chunks)):
            vr, br = vec_ranks[idx], bm25_ranks[idx]
            ranked.append({"chunk": self.chunks[idx], "rrf_score": 1 / (60 + vr) + 1 / (60 + br),
                           "vec_rank": vr, "bm25_rank": br})
        ranked.sort(key=lambda result: -result["rrf_score"])
        return ranked[:max(0, top_k)]

    def retrieve_for_claim(self, treatment: str, bill_categories: list[str],
                           endorsements: list[str] | None = None,
                           top_k_per_query: int = 3) -> list[PolicyChunk]:
        categories = ", ".join(bill_categories)
        active = ", ".join(endorsements or []) or "none stated"
        queries = [
            f"{treatment} waiting period and disease-specific sub-limits",
            f"permanent exclusions and non-payable items for {treatment}, bill categories {categories}",
            f"room rent limit, proportionate deduction, associated medical expenses for {treatment}",
            f"deductible, co-payment, sum insured and active endorsements {active}",
            "definitions, precedence hierarchy, mandatory order of claim deductions",
        ]
        best: dict[str, tuple[float, int, PolicyChunk]] = {}
        sequence = 0

        try:
            query_vectors = self._embed(queries)
            if query_vectors.ndim != 2 or query_vectors.shape[0] != len(queries):
                raise ValueError("Batch embedding response did not contain all query vectors")
            ranked_queries = [
                self._rank_query_vector(query, query_vectors[index], top_k_per_query)
                for index, query in enumerate(queries)
            ]
        except Exception:
            # Preserve availability with the established single-query path if
            # the embedding API does not support or complete the batch request.
            ranked_queries = [self.search(query, top_k_per_query) for query in queries]

        for query_results in ranked_queries:
            for result in query_results:
                chunk = result["chunk"]
                score = result["rrf_score"]
                old = best.get(chunk.chunk_id)
                if old is None or score > old[0]:
                    best[chunk.chunk_id] = (score, sequence, chunk)
                sequence += 1
        selected = sorted(best.values(), key=lambda item: (-item[0], item[1]))[:12]
        return [item[2] for item in selected]
