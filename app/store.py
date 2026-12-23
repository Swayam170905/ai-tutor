"""Per-topic persistence for chunk text and embeddings."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from . import config as C


def tdir(topic_id: str) -> str:
    if not topic_id.isalnum():  # blocks path traversal like ../../etc
        raise ValueError("bad topicId")

    return C.DATA_DIR / topic_id


def save(topic_id, chunks, vectors):
    destination = tdir(topic_id)
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=C.DATA_DIR) as staging:
        draft = Path(staging) / topic_id
        draft.mkdir()
        with (draft / "chunks.json").open("w", encoding="utf-8") as file:
            json.dump(chunks, file)
        np.save(draft / "vectors.npy", vectors)
        os.rename(draft, destination)


_cache = {}


def load(topic_id):
    if topic_id in _cache:
        return _cache[topic_id]

    d = tdir(topic_id)

    if not (d / "chunks.json").is_file() or not (d / "vectors.npy").is_file():
        return None

    with (d / "chunks.json").open(encoding="utf-8") as file:
        chunks = json.load(file)
    obj = (chunks, np.load(d / "vectors.npy"))

    _cache[topic_id] = obj

    return obj
