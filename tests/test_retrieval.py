import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from src.chunker import load_and_chunk_policy

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "data/policy_v1.md"


def test_chunker_keeps_pages_sections_and_verbatim_text():
    chunks, _ = load_and_chunk_policy(str(POLICY))
    source = POLICY.read_text(encoding="utf-8")
    assert {chunk.page for chunk in chunks} == set(range(1, 9))
    assert all(chunk.text in source for chunk in chunks)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)


class FakeBM25:
    def __init__(self, corpus):
        self.corpus = corpus

    def get_scores(self, query):
        return np.array([sum(token in doc for token in query) for doc in self.corpus])


class FakeClient:
    def __init__(self):
        self.calls = 0
        self.models = self

    def embed_content(self, model, contents):
        assert model == "gemini-embedding-001"
        self.calls += 1
        items = []
        for text in contents:
            vector = np.zeros(64)
            for token in re.findall(r"[a-z0-9_]+", text.lower()):
                vector[sum(token.encode()) % len(vector)] += 1
            items.append(types.SimpleNamespace(values=vector.tolist()))
        return types.SimpleNamespace(embeddings=items)


@pytest.fixture
def retriever_module(monkeypatch):
    import src.retriever as retriever
    monkeypatch.setattr(retriever, "BM25Okapi", FakeBM25)
    monkeypatch.setattr(retriever, "load_dotenv", lambda: None)
    client = FakeClient()
    monkeypatch.setattr(retriever, "genai", types.SimpleNamespace(
        Client=lambda api_key: client))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    return retriever, client


def section_numbers(chunks):
    return {int(re.search(r"Section (\d+)", chunk.section).group(1)) for chunk in chunks}


def test_cataract_retrieval_covers_relevant_sections(tmp_path, retriever_module):
    module, _ = retriever_module
    retriever = module.HybridPolicyRetriever(str(POLICY), str(tmp_path / "cache.npz"))
    sections = section_numbers(retriever.retrieve_for_claim("Cataract surgery", ["room", "surgery_doctor"]))
    assert {2, 4, 5, 7} <= sections


def test_cosmetic_surgery_retrieves_exclusions(tmp_path, retriever_module):
    module, _ = retriever_module
    retriever = module.HybridPolicyRetriever(str(POLICY), str(tmp_path / "cache.npz"))
    assert 3 in section_numbers(retriever.retrieve_for_claim("cosmetic surgery", ["surgery_doctor"]))


def test_consumables_waiver_retrieves_nonpayables_and_room_waiver(tmp_path, retriever_module):
    module, _ = retriever_module
    retriever = module.HybridPolicyRetriever(str(POLICY), str(tmp_path / "cache.npz"))
    sections = section_numbers(retriever.retrieve_for_claim(
        "hospital treatment", ["consumables"], ["room_rent_waiver"]))
    assert {3, 4} <= sections


def test_embedding_cache_is_created_and_reused(tmp_path, retriever_module):
    module, client = retriever_module
    cache = tmp_path / "nested/cache.npz"
    module.HybridPolicyRetriever(str(POLICY), str(cache))
    assert cache.exists()
    initial_calls = client.calls
    module.HybridPolicyRetriever(str(POLICY), str(cache))
    assert client.calls == initial_calls
