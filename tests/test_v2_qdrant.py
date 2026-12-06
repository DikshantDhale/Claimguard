import re
import types

from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app import app, get_policy_registry
from src.pdf_loader import load_and_chunk_document
from src.policy_registry import PolicyRegistry
from src.vector_store import VectorStore


class FakeEmbedder:
    def embed(self, texts):
        vectors = []
        for text in texts:
            vector = [0.0] * 32
            for token in re.findall(r"[a-z0-9_]+", text.lower()):
                vector[sum(token.encode()) % len(vector)] += 1.0
            vectors.append(vector)
        return vectors


def make_chunk(policy_id, chunk_id, text, policy_hash=None, page=1):
    return {
        "policy_id": policy_id,
        "source_document": f"{policy_id}.md",
        "page": page,
        "section": "Benefits",
        "chunk_id": chunk_id,
        "policy_hash": policy_hash or f"hash-{policy_id}",
        "text": text,
    }


def test_pdf_loader_preserves_page_numbers_and_rejects_scanned_pdf(tmp_path, monkeypatch):
    pdf_path = tmp_path / "policy.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.add_blank_page(width=72, height=72)
    with pdf_path.open("wb") as output:
        writer.write(output)

    import pypdf

    class TextPage:
        def __init__(self, text):
            self.text = text

        def extract_text(self):
            return self.text

    monkeypatch.setattr(pypdf, "PdfReader", lambda _: types.SimpleNamespace(pages=[
        TextPage("## Coverage\n\n" + "room rent benefit " * 150),
        TextPage("## Exclusions\n\nCosmetic surgery is excluded."),
    ]))
    chunks = load_and_chunk_document(pdf_path, "test_policy", max_chars=300, overlap=40)
    assert {chunk.page for chunk in chunks} == {1, 2}
    assert all(chunk.policy_id == "test_policy" for chunk in chunks)
    assert all(chunk.policy_hash and chunk.chunk_id for chunk in chunks)
    assert chunks[0].section == "Coverage"
    assert all(len(chunk.text) <= 300 for chunk in chunks)
    assert chunks[0].text[-20:] in chunks[1].text

    monkeypatch.undo()
    try:
        load_and_chunk_document(pdf_path)
    except ValueError as error:
        assert "OCR" in str(error)
    else:
        raise AssertionError("image-only PDF should be rejected")

    markdown_path = tmp_path / "marked_policy.md"
    markdown_path.write_text("[PAGE 1]\n## One\n\nFirst clause.\n\n[PAGE 2]\n## Two\n\nSecond clause.",
                             encoding="utf-8")
    markdown_chunks = load_and_chunk_document(markdown_path, "marked_policy")
    assert [chunk.page for chunk in markdown_chunks] == [1, 2]
    assert [chunk.section for chunk in markdown_chunks] == ["One", "Two"]


def test_vector_store_scopes_hybrid_search_and_returns_rrf_scores(tmp_path):
    store = VectorStore(":memory:", embedder=FakeEmbedder())
    chunks_a = [make_chunk("policy_a", "a1", "room rent cashless hospital coverage"),
                make_chunk("policy_a", "a2", "maternity waiting period exclusions")]
    chunks_b = [make_chunk("policy_b", "b1", "room rent cashless hospital coverage")]
    store.upsert_policy("policy_a", chunks_a)
    store.upsert_policy("policy_b", chunks_b)

    results = store.hybrid_search("policy_a", "room rent", FakeEmbedder().embed(["room rent"])[0], top_k=6)
    assert results
    assert {result["policy_id"] for result in results} == {"policy_a"}
    assert all({"dense_score", "bm25_score", "rrf_score"} <= result.keys() for result in results)
    assert results[0]["rrf_score"] >= results[-1]["rrf_score"]


def test_vector_store_upsert_list_chunks_delete():
    store = VectorStore(":memory:", embedder=FakeEmbedder())
    store.upsert_policy("policy_a", [make_chunk("policy_a", "a1", "first clause")])
    store.upsert_policy("policy_a", [make_chunk("policy_a", "a2", "replacement clause")])
    assert store.get_policy_chunks("policy_a")[0]["chunk_id"] == "a2"
    assert store.list_policies()[0]["chunk_count"] == 1
    assert store.delete_policy("policy_a") is True
    assert store.get_policy_chunks("policy_a") == []
    assert store.delete_policy("policy_a") is False


def test_preload_skips_embedding_when_policy_hash_is_already_indexed(tmp_path):
    policy = tmp_path / "policy_v1.md"
    policy.write_text("# Cover\n\nRoom rent is covered.\n", encoding="utf-8")

    class CountingEmbedder(FakeEmbedder):
        def __init__(self):
            self.calls = []

        def embed(self, texts):
            self.calls.append(list(texts))
            return super().embed(texts)

    embedder = CountingEmbedder()
    store = VectorStore(":memory:", embedder=embedder)
    registry = PolicyRegistry(store=store, embedder=embedder, data_dir=tmp_path)
    registry.ensure_preloaded()
    registry.ensure_preloaded()
    assert len(embedder.calls) == 1
    store.close()


def test_policy_endpoints_upload_list_and_delete(tmp_path):
    store = VectorStore(":memory:", embedder=FakeEmbedder())
    registry = PolicyRegistry(store=store, embedder=FakeEmbedder(), data_dir=tmp_path)
    app.dependency_overrides[get_policy_registry] = lambda: registry
    try:
        with TestClient(app) as client:
            uploaded = client.post("/api/policies/upload", files={
                "file": ("sample.md", b"# Hospital cover\n\nRoom rent is covered.", "text/markdown")
            })
            assert uploaded.status_code == 200, uploaded.text
            policy_id = uploaded.json()["policy_id"]
            assert policy_id == "sample"
            listed = client.get("/api/policies")
            assert listed.status_code == 200
            assert any(item["policy_id"] == "sample" for item in listed.json()["policies"])
            deleted = client.delete(f"/api/policies/{policy_id}")
            assert deleted.status_code == 200
            assert deleted.json() == {"deleted": True, "policy_id": "sample"}
            protected = client.delete("/api/policies/policy_v1")
            assert protected.status_code == 403
    finally:
        app.dependency_overrides.clear()

