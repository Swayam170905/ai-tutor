"""Thin wrappers over Ollama. FAKE_MODELS=1 gives a deterministic offline stand-in for tests."""

import hashlib
import re

import httpx
import numpy as np

from . import config as C

DIM = 256


class ModelUnavailable(RuntimeError):
    pass


def _request(endpoint, model, payload, timeout):
    try:
        response = httpx.post(
            f"{C.OLLAMA_URL}/api/{endpoint}",
            json={"model": model, **payload},
            timeout=timeout,
        )
        response.raise_for_status()
        return response.json()
    except httpx.TimeoutException as exc:
        raise ModelUnavailable("Ollama timed out. Try again once the model is loaded.") from exc
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            raise ModelUnavailable(f"Model {model} is missing. Run ollama pull {model}.") from exc
        raise ModelUnavailable(f"Ollama could not run {model}. Check the Ollama terminal and try again.") from exc
    except (httpx.RequestError, ValueError) as exc:
        raise ModelUnavailable("Ollama is unavailable. Start Ollama and try again.") from exc


def _fake_embed(text: str) -> np.ndarray:
    v = np.zeros(DIM, dtype="float32")

    for w in re.findall(r"[a-z]+", text.lower()):
        if len(w) < 3:
            continue
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0

    return v


def embed(texts: list[str]) -> np.ndarray:
    """Return L2-normalised float32 matrix (n, d). Normalised => dot product == cosine."""

    if C.FAKE_MODELS:
        m = np.stack([_fake_embed(t) for t in texts])
    else:
        # nomic-embed-text expects task prefixes; callers add 'search_document: ' / 'search_query: '
        result = _request("embed", C.EMBED_MODEL, {"input": texts}, timeout=120)
        m = np.array(result["embeddings"], dtype="float32")

    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1

    return m / n


def embed_chunks(chunks):
    return np.vstack([
        embed(["search_document: " + chunk["text"] for chunk in chunks[start:start + 16]])
        for start in range(0, len(chunks), 16)
    ])


def chat(system: str, user: str) -> str:
    if C.FAKE_MODELS:
        return "[fake-llm] " + user[-200:]

    result = _request(
        "chat",
        C.CHAT_MODEL,
        {
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 220},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        },
        timeout=180,
    )
    return result["message"]["content"].strip()
