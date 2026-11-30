"""The embedding model, through Ollama's native embed API (text, images and audio in one request), which the Core ML
server speaks too, or OpenAI's /v1/embeddings on CodeRunner's llama.cpp embedding server (text only).

Inputs are sent in batches: one request with 64 short texts costs little more than one with a single
text, and indexing a home folder is mostly short texts (names, passages). The model is kept loaded while
CodeRunner runs, so a search does not wait for it, and recent query vectors are reused.
"""

from __future__ import annotations

import asyncio
import collections
import math
from typing import Any, Awaitable, Callable

import httpx

from .kinds import embedding_profile

TEXT_BATCH = 64
MEDIA_BATCH = 8            # pictures and sound are heavy: fewer per request
PARALLEL = 4               # requests in flight: a runtime with several sequence slots embeds them together
KEEP_ALIVE = "1h"
QUERY_CACHE = 256


def _unit(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


class Embedder:
    def __init__(self, base_url: str, model: str, *, timeout: float = 300.0, transport=None,
                 keep_alive: str = KEEP_ALIVE, parallel: int = PARALLEL, api: str = "ollama", digest: str = ""):
        """api "openai": a llama.cpp server, which names its weights only through `digest` (their SHA-256)."""
        self.base_url = base_url.rstrip("/").removesuffix("/v1")
        self.model = model
        self.keep_alive = keep_alive
        self.api, self.digest = api, digest
        self._slots = asyncio.Semaphore(max(1, parallel))
        self._client = httpx.AsyncClient(timeout=timeout, trust_env=False, transport=transport)
        self._capabilities: set[str] | None = None
        self._queries: collections.OrderedDict[str, list[float]] = collections.OrderedDict()
        profile = embedding_profile(model)
        self.query_prefix = profile["query"]
        self.doc_prefix = profile["doc"]
        self.code_prefix = profile.get("code", "")      # questions about code, against code passages
        self.recover: Callable[[], Awaitable[bool]] | None = None    # starts a dead server again; set by the daemon

    async def capabilities(self) -> set[str]:
        if self._capabilities is None and self.api == "openai":
            self._capabilities = {"embedding"}          # text only: pictures and sound are found by name
        if self._capabilities is None:
            try:
                response = await self._client.post(f"{self.base_url}/api/show", json={"model": self.model})
                response.raise_for_status()
                self._capabilities = set(response.json().get("capabilities") or [])
            except (httpx.HTTPError, ValueError):
                self._capabilities = set()
        return self._capabilities

    async def fingerprint(self) -> str:
        """The model and the exact weights: vectors from different weights cannot be compared. An index built
        through Ollama names Ollama's digest, so one built on llama.cpp's server is made anew, never mixed."""
        if self.api == "openai":
            return f"{self.model}@{self.digest[:12]}" if self.digest else self.model
        try:
            response = await self._client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            wanted = {self.model, f"{self.model}:latest"}
            digest = next((m.get("digest", "") for m in response.json().get("models", [])
                           if m.get("name") in wanted or m.get("model") in wanted), "")
        except (httpx.HTTPError, ValueError):
            digest = ""
        # A digest in parts ("text:...|media:...", CodeRunner's Core ML server) is kept whole: the index compares them.
        return f"{self.model}@{digest if '|' in digest else digest[:12]}" if digest else self.model

    async def _request(self, inputs: list[Any]) -> list[list[float]]:
        if self.api == "openai":
            if any(isinstance(item, dict) for item in inputs):
                raise ValueError("this embedding server reads text only")
            path, body = "/v1/embeddings", {"model": self.model, "input": inputs}
        else:
            path, body = "/api/embed", {"model": self.model, "input": inputs, "keep_alive": self.keep_alive}
        try:
            response = await self._client.post(f"{self.base_url}{path}", json=body)
        except httpx.TransportError:
            # The server is gone (killed under memory pressure): start it again once, then retry.
            if self.recover is None or not await self.recover():
                raise
            response = await self._client.post(f"{self.base_url}{path}", json=body)
        response.raise_for_status()
        if self.api == "openai":
            rows = sorted(response.json()["data"], key=lambda row: row.get("index", 0))
            return [_unit(row["embedding"]) for row in rows]
        return [_unit(vector) for vector in response.json()["embeddings"]]

    async def embed(self, inputs: list[Any]) -> list[list[float]]:
        """Vectors for texts, {"image": b64} and {"audio": b64} inputs, in order, in as few requests as fit."""
        batches: list[list[Any]] = []
        for item in inputs:
            media = isinstance(item, dict)
            if not batches or len(batches[-1]) >= (MEDIA_BATCH if media else TEXT_BATCH) \
                    or isinstance(batches[-1][0], dict) != media:
                batches.append([])
            batches[-1].append(item)

        async def send(batch: list[Any]) -> list[list[float]]:
            async with self._slots:
                return await self._request(batch)
        return [vector for done in await asyncio.gather(*map(send, batches)) for vector in done]

    async def query(self, text: str, prefix: str | None = None) -> list[float]:
        [vector] = await self.queries(text, [self.query_prefix if prefix is None else prefix])
        return vector

    async def queries(self, text: str, prefixes: list[str]) -> list[list[float]]:
        """The question under each prompt, asked in one request: one wait on a busy model instead of one each."""
        prompts = [prefix + text for prefix in prefixes]
        missing = [prompt for prompt in prompts if prompt not in self._queries]
        if missing:
            for prompt, vector in zip(missing, await self._request(missing)):
                self._queries[prompt] = vector
        for prompt in prompts:
            self._queries.move_to_end(prompt)
        while len(self._queries) > QUERY_CACHE:
            self._queries.popitem(last=False)
        return [self._queries[prompt] for prompt in prompts]

    async def warm(self) -> None:
        """Load the model now, so the first search does not wait for it."""
        try:
            await self._request([self.query_prefix + "warm up"])
        except httpx.HTTPError:
            pass

    async def aclose(self) -> None:
        await self._client.aclose()
