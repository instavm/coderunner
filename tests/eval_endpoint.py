"""Request routing for local benchmark CLIs using a developer's private model server.

The caller chooses the loopback port it owns and the configured inference endpoint.
Never forward unrelated browser traffic, follow redirects, or reset a shared slot.
"""
from __future__ import annotations

import httpx

_READ = frozenset({"/v1/models", "/props", "/health", "/slots", "/metrics"})
_INFER = frozenset({"/v1/chat/completions", "/v1/completions", "/v1/responses",
                    "/v1/embeddings", "/apply-template", "/completion", "/tokenize"})


def route(request: httpx.Request, port: int, endpoint: httpx.URL, key: str) -> bool:
    """Bind one request in place. The sender must disable redirects for a match."""
    url = request.url
    if url.scheme != "http" or url.host != "127.0.0.1" or url.port != port:
        return False
    if (endpoint.scheme not in {"http", "https"} or not endpoint.host or endpoint.userinfo
            or endpoint.query or endpoint.fragment or endpoint.path.rstrip("/") not in {"", "/v1"}):
        raise ValueError("Expected the configured inference server origin or its /v1 endpoint")
    allowed = _READ if request.method == "GET" else _INFER if request.method == "POST" else ()
    if url.path not in allowed or url.raw_path != url.path.encode() or url.userinfo:
        raise ValueError("Unexpected model API operation")
    request.url = endpoint.copy_with(path=url.path)
    request.headers["Host"] = endpoint.netloc.decode("ascii")
    request.headers.pop("Cookie", None)
    request.headers.pop("Authorization", None)
    if key:
        request.headers["Authorization"] = "Bearer " + key
    return True
