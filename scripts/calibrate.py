"""Compare best cosine scores for chapter and unrelated questions."""

import argparse

from app import chunker, extract, llm

IN_SCOPE = [
    "How is sound produced?",
    "What is frequency?",
    "Why can't sound travel in vacuum?",
    "What is an echo?",
    "What are ultrasound uses?",
]
OUT_OF_SCOPE = [
    "Who won the cricket world cup?",
    "How do I bake a cake?",
    "What is the capital of France?",
    "Explain photosynthesis",
    "Write a python loop",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf")
    args = parser.parse_args()
    chunks = chunker.chunk_pages(extract.extract_pages(args.pdf))
    vectors = llm.embed_chunks(chunks)
    queries = llm.embed(["search_query: " + q for q in IN_SCOPE + OUT_OF_SCOPE])
    scores = (queries @ vectors.T).max(axis=1)
    inside = scores[:len(IN_SCOPE)]
    outside = scores[len(IN_SCOPE):]
    print("In scope:    ", [round(float(score), 3) for score in inside])
    print("Out of scope:", [round(float(score), 3) for score in outside])
    if min(inside) > max(outside):
        print(f"Midpoint:      {(min(inside) + max(outside)) / 2:.3f}")
    else:
        print("The score ranges overlap. Inspect the retrieved chunks before setting a threshold.")


if __name__ == "__main__":
    main()
