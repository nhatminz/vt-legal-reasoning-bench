"""Client for the OpenAI-compatible embedding endpoint used by Lebench."""

import numpy as np

from shared.evaluation.config import api_base_url

from .network import post_json


class APIEmbedder:
    def __init__(self, base_url, model, api_key="EMPTY", timeout=120, max_retries=3, backoff=2):
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Embedding requires a model name")
        self.url = api_base_url(base_url, "EMBEDDING_BASE_URL") + "/embeddings"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff

    def embed(self, texts):
        payload = {"model": self.model, "input": texts, "encoding_format": "float"}

        def validate(result, _):
            data = result.get("data") if isinstance(result, dict) else None
            if (not isinstance(data, list) or any(not isinstance(item, dict) or type(item.get("index")) is not int
                                                  or not isinstance(item.get("embedding"), list) for item in data)):
                raise ValueError("Malformed embedding response")
            ordered = sorted(data, key=lambda item: item["index"])
            if [item["index"] for item in ordered] != list(range(len(texts))):
                raise ValueError("Embedding server returned incomplete or duplicate indexes")
            vectors = np.asarray([item["embedding"] for item in ordered], dtype=np.float32)
            if vectors.ndim != 2 or not np.isfinite(vectors).all():
                raise ValueError("Invalid embedding response vectors")
            return vectors

        vectors, _ = post_json(self.url, payload, api_key=self.api_key, timeout=self.timeout,
                               max_retries=self.max_retries, backoff=self.backoff, validate=validate)
        return vectors
