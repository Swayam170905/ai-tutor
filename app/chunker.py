"""Sentence-aware chunking with overlap. Keeps page + section metadata."""

import re

from . import config as C

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
HEAD = re.compile(r"^(\d{1,2}\.\d(?:\.\d)?)\s+([A-Za-z].{2,80})$")
ACTIVITY = re.compile(r"^Activity\s+_*\s*(\d{1,2}\.\d+)$")


def _words(s):
    return len(s.split())


def chunk_pages(pages, target_words=C.CHUNK_WORDS, overlap_words=C.OVERLAP_WORDS):
    chunks, section = [], "Introduction"
    buf = []
    has_new_text = False
    seen_pages = set()

    def flush():
        nonlocal buf, has_new_text
        if not has_new_text:
            return

        text = " ".join(sentence for sentence, _ in buf)
        if _words(text) >= 15:
            chunks.append(
                {
                    "id": f"c{len(chunks):03d}",
                    "text": text,
                    "pages": sorted({page for _, page in buf}),
                    "section": section,
                }
            )

        # overlap: carry the tail sentences forward
        tail, n = [], 0
        for sentence, page in reversed(buf):
            if n + _words(sentence) > overlap_words:
                break
            n += _words(sentence)
            tail.insert(0, (sentence, page))
        buf = tail
        has_new_text = False

    for p in pages:
        # Sound.pdf has a duplicated page. Retain physical page numbers for citations.
        if p["text"] in seen_pages:
            continue
        seen_pages.add(p["text"])

        # join hard-wrapped lines into paragraphs, but keep headings on their own
        lines, para = p["text"].split("\n"), []
        units = []
        for ln in lines:
            activity = ACTIVITY.match(ln)
            if activity or HEAD.match(ln):
                if para:
                    units.append(" ".join(para))
                    para = []
                label = f"Activity {activity[1]}" if activity else ln
                units.append(("H", label))
                if activity:
                    para.append(label + ".")
            else:
                para.append(ln)
        if para:
            units.append(" ".join(para))

        for u in units:
            if isinstance(u, tuple):
                flush()
                buf = []
                section = u[1]
                continue

            for s in SENT.split(u):
                s = s.strip()
                if not s:
                    continue

                # very long 'sentences' (bullet lists, formulas) -> hard split by words
                if _words(s) > target_words:
                    w = s.split()
                    parts = [
                        " ".join(w[i : i + target_words])
                        for i in range(0, len(w), target_words)
                    ]
                else:
                    parts = [s]

                for part in parts:
                    buf.append((part, p["page"]))
                    has_new_text = True
                    if sum(_words(sentence) for sentence, _ in buf) >= target_words:
                        flush()

    flush()
    return chunks
