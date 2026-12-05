"""Policy document catalog and ingestion lifecycle for the v2 vector store."""

from __future__ import annotations

from pathlib import Path
import re
import tempfile

from src.embeddings import GeminiEmbedder
from src.pdf_loader import load_and_chunk_document
from src.vector_store import VectorStore


ROOT = Path(__file__).resolve().parents[1]


class PolicyRegistry:
    def __init__(self, store: VectorStore | None = None, embedder=None,
                 data_dir: str | Path | None = None):
        self.data_dir = Path(data_dir) if data_dir else ROOT / "data"
        self.policies_dir = self.data_dir / "policies"
        self.store = store or VectorStore(path=ROOT / "qdrant_data", embedder=embedder or GeminiEmbedder())
        self.embedder = embedder or self.store.embedder or GeminiEmbedder()
        if self.store.embedder is None:
            self.store.embedder = self.embedder

    def _index_file(self, path: Path, policy_id: str, display_name: str | None = None) -> dict:
        chunks = load_and_chunk_document(path, policy_id=policy_id, source_document=path.name)
        policy_hash = chunks[0].policy_hash
        label = display_name or policy_id.replace("_", " ").title()
        existing = next((p for p in self.store.list_policies() if p["policy_id"] == policy_id), None)
        if existing and existing["policy_hash"] == policy_hash:
            existing["display_name"] = label
            return existing
        embeddings = self.embedder.embed([chunk.text for chunk in chunks])
        payload_chunks = [{**chunk.to_dict(), "display_name": label} for chunk in chunks]
        self.store.upsert_policy(policy_id, payload_chunks, embeddings)
        return {"policy_id": policy_id,
                "display_name": display_name or policy_id.replace("_", " ").title(),
                "source_document": path.name, "chunk_count": len(chunks),
                "is_synthetic": policy_id == "policy_v1", "policy_hash": policy_hash}

    def ensure_preloaded(self) -> list[dict]:
        benchmark = self.data_dir / "policy_v1.md"
        if benchmark.is_file():
            self._index_file(benchmark, "policy_v1", "Synthetic benchmark policy")
        if self.policies_dir.is_dir():
            for path in sorted(self.policies_dir.iterdir()):
                if path.is_file() and path.suffix.lower() == ".pdf":
                    self._index_file(path, path.stem)
        return self.list_policies()

    def list_policies(self) -> list[dict]:
        metadata = self.store.list_policies()
        for item in metadata:
            if item["policy_id"] == "policy_v1":
                item["display_name"] = "Synthetic benchmark policy"
            elif not item.get("display_name"):
                item["display_name"] = item["policy_id"].replace("_", " ").title()
        return metadata

    def upload_bytes(self, filename: str, contents: bytes, policy_id: str | None = None,
                     display_name: str | None = None) -> dict:
        suffix = Path(filename).suffix.lower()
        if suffix not in {".pdf", ".md", ".txt"}:
            raise ValueError("Only PDF, Markdown, and plain text policy files are supported")
        safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(filename).stem).strip("_").lower()
        policy_id = policy_id or safe_stem
        if not policy_id or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", policy_id):
            raise ValueError("policy_id may contain only letters, numbers, underscores, and hyphens")
        if policy_id == "policy_v1":
            raise PermissionError("policy_v1 is reserved for the synthetic benchmark policy")
        with tempfile.NamedTemporaryFile(suffix=suffix) as temporary:
            temporary.write(contents)
            temporary.flush()
            return self._index_file(Path(temporary.name), policy_id, display_name or Path(filename).stem)

    def delete_policy(self, policy_id: str) -> bool:
        if policy_id == "policy_v1":
            raise PermissionError("The synthetic benchmark policy cannot be deleted")
        return self.store.delete_policy(policy_id)

