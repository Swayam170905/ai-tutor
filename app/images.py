import json
import re
from pathlib import Path

import numpy as np

from . import config as C, llm


def load_images(path=C.ROOT_DIR / "data" / "images.json"):
    with Path(path).open(encoding="utf-8") as file:
        items = json.load(file)

    for it in items:
        if not (C.STATIC_DIR / "images" / it["filename"]).is_file():
            raise FileNotFoundError(f"Missing diagram: {it['filename']}")

    return items


def image_text(it):  # what we embed: title + keywords + description
    return f"search_document: {it['title']}. {', '.join(it['keywords'])}. {it['description']}"


def build_image_index(items):
    return llm.embed([image_text(i) for i in items])


def pick_image(query, answer_text, items, img_vecs, grounded=True):
    """ONE best image or None. Score = 0.6*sim(query) + 0.4*sim(answer) + keyword bonus."""

    if not grounded or not items:
        return None

    qv = llm.embed([
        "search_query: " + query,
        "search_query: " + answer_text[:500]
    ])

    s = 0.6 * (img_vecs @ qv[0]) + 0.4 * (img_vecs @ qv[1])

    for j, it in enumerate(items):
        # The question must name a concept shown by the diagram.
        if any(re.search(rf"\b{re.escape(keyword)}", query, re.IGNORECASE)
               for keyword in it["keywords"]):
            s[j] += 0.03
        else:
            s[j] = -np.inf

    j = int(np.argmax(s))

    if s[j] < C.IMG_MIN_SIM:
        return None

    return {
        **items[j],
        "url": f"/static/images/{items[j]['filename']}",
        "score": round(float(s[j]), 3),
    }
