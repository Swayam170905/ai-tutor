"""Compare 80, 140 and 250 word targets using the golden set's evidence phrases."""

import argparse
import json

import numpy as np

from app import chunker, config as C, extract, llm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf")
    args = parser.parse_args()
    pages = extract.extract_pages(args.pdf)
    golden = json.loads((C.ROOT_DIR / "tests/golden.json").read_text(encoding="utf-8"))
    cases = [case for case in golden if "evidence" in case]
    queries = llm.embed(["search_query: " + case["q"] for case in cases])

    for size in (80, 140, 250):
        chunks = chunker.chunk_pages(pages, target_words=size)
        vectors = llm.embed_chunks(chunks)
        passages = [" ".join(chunk["text"].casefold().split()) for chunk in chunks]
        hits = 0
        missed = []
        print(f"Size {size}:")
        for case, query in zip(cases, queries):
            scores = vectors @ query
            top = np.argsort(-scores)[:C.TOP_K]
            if any(all(phrase in passages[index] for phrase in case["evidence"]) for index in top):
                hits += 1
            else:
                missed.append(case["q"])
            print(f"  {scores[top[0]]:.3f}  {case['q']}")
        print(f"  {len(chunks)} chunks. Evidence in top {C.TOP_K}: {hits}/{len(cases)}.")
        if missed:
            print("  Missed: " + " | ".join(missed))


if __name__ == "__main__":
    main()
