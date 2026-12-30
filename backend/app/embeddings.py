"""Real semantic-search embeddings (optional, local, lazy).

When the optional ``fastembed`` package is installed (see
backend/requirements-optional.txt) and ``EMBEDDINGS`` is not ``off``,
documents are embedded with a small local ONNX model
(``BAAI/bge-small-en-v1.5``, ~130 MB, downloaded once on first use) and
semantic search ranks by embedding cosine similarity. Without it, search
falls back to TF-IDF and the API/UI label it honestly as
``semantic_tfidf`` — TF-IDF is lexical, not semantic, and is never
presented as embeddings.

Tests inject a fake embedder via :func:`set_embedder`.
"""

import logging
import math
import os
import threading

log = logging.getLogger("docintel.embeddings")

_model = None
_model_failed = False
_lock = threading.Lock()
_fake = None  # test injection: fn(list[str]) -> list[list[float]]


def set_embedder(fn) -> None:
    global _fake
    _fake = fn


def model_name() -> str:
    return os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")


def _enabled() -> bool:
    return os.getenv("EMBEDDINGS", "auto").strip().lower() != "off"


def _get_model():
    global _model, _model_failed
    if _model is not None or _model_failed:
        return _model
    with _lock:
        if _model is not None or _model_failed:
            return _model
        try:
            from fastembed import TextEmbedding

            _model = TextEmbedding(model_name=model_name())
            log.info("embedding model loaded: %s", model_name())
        except Exception as e:  # not installed / download blocked: TF-IDF fallback
            log.warning("embeddings unavailable (%s); TF-IDF fallback", type(e).__name__)
            _model_failed = True
    return _model


def available() -> bool:
    """True if real embeddings can run (fake embedder counts in tests)."""
    if _fake is not None:
        return True
    if not _enabled():
        return False
    import importlib.util

    return importlib.util.find_spec("fastembed") is not None and not _model_failed


def status() -> dict:
    avail = available()
    return {
        "embeddings_available": avail,
        "embedding_model": model_name() if avail else None,
        "embedding_model_loaded": _model is not None or _fake is not None,
        "embedding_note": (
            "model downloads lazily on first semantic search"
            if avail and _model is None and _fake is None
            else None
        ),
        "semantic_backend": "embeddings" if avail else "tfidf_fallback",
    }


def embed(texts: list[str]) -> list[list[float]] | None:
    """Embed texts; None when unavailable (caller falls back to TF-IDF)."""
    if not texts:
        return []
    if _fake is not None:
        return _fake(texts)
    if not _enabled():
        return None
    model = _get_model()
    if model is None:
        return None
    try:
        return [[float(x) for x in vec] for vec in model.embed(texts)]
    except Exception as e:
        log.warning("embedding failed (%s)", type(e).__name__)
        return None


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
