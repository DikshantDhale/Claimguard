"""Gemini embedding adapter used by policy ingestion and query embedding."""

from __future__ import annotations

import os
import re
import time


EMBEDDING_MODEL = "gemini-embedding-001"


class GeminiEmbedder:
    def __init__(self, client=None, batch_size: int = 100):
        self.client = client
        # The free tier accepts at most 100 texts/minute. Keep each request
        # small regardless of a caller's requested batch size.
        self.batch_size = min(max(1, batch_size), 25)

    @staticmethod
    def _retry_delay(exc: Exception, retry_number: int) -> float:
        """Use a server retryDelay when exposed, otherwise exponential backoff."""
        details = getattr(exc, "details", None)
        candidates = [str(exc), str(details)]
        for candidate in candidates:
            match = re.search(r"retryDelay\s*[=:]\s*['\"]?([0-9]+(?:\.[0-9]+)?)\s*s", candidate, re.I)
            if match:
                return float(match.group(1))
        return min(15 * (2 ** (retry_number - 1)), 65)

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        message = f"{type(exc).__name__} {exc} {getattr(exc, 'status', '')} {getattr(exc, 'code', '')}".lower()
        return ("429" in message or "resource_exhausted" in message or
                "503" in message or "service_unavailable" in message)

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
        for start in range(0, len(texts), 25):
            batch = texts[start:start + 25]
            for retry_number in range(1, 5):
                try:
                    response = client.models.embed_content(model=EMBEDDING_MODEL, contents=batch)
                    break
                except Exception as exc:
                    if not self._is_retryable(exc) or retry_number == 4:
                        raise
                    delay = self._retry_delay(exc, retry_number)
                    print(f"[embeddings] Rate limit hit, waiting {delay:g}s before retry...")
                    time.sleep(delay)
            result.extend([list(item.values) for item in response.embeddings])
            if len(texts) > 50 and start + 25 < len(texts):
                time.sleep(0.1)
        if len(result) != len(texts):
            raise RuntimeError("Gemini returned an incomplete embedding batch")
        return result

    def __call__(self, texts: list[str]) -> list[list[float]]:
        return self.embed(texts)

