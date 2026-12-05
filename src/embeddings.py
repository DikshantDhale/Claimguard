"""Gemini embedding adapter used by policy ingestion and query embedding."""

from __future__ import annotations

import os


EMBEDDING_MODEL = "gemini-embedding-001"


class GeminiEmbedder:
    def __init__(self, client=None, batch_size: int = 100):
        self.client = client
        self.batch_size = batch_size

    def _client(self):
        if self.client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise RuntimeError("Install the official google-genai SDK to embed policy documents") from exc
            try:
                from dotenv import load_dotenv
                load_dotenv()
            except ImportError:
                pass
            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is required to index policy documents")
            self.client = genai.Client(api_key=api_key)
        return self.client

    def embed(self, texts: list[str]) -> list[list[float]]:
        result = []
        client = self._client()
        for start in range(0, len(texts), self.batch_size):
            response = client.models.embed_content(model=EMBEDDING_MODEL,
                                                   contents=texts[start:start + self.batch_size])
            result.extend([list(item.values) for item in response.embeddings])
        if len(result) != len(texts):
            raise RuntimeError("Gemini returned an incomplete embedding batch")
        return result

    def __call__(self, texts: list[str]) -> list[list[float]]:
        return self.embed(texts)

