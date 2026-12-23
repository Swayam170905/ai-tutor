"""Evaluate answer gating, expected answer terms and diagram selection."""

import argparse
import json

from app import chunker, config as C, extract, images, llm, rag


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf")
    parser.add_argument("--show-answers", action="store_true")
    args = parser.parse_args()

    chunks = chunker.chunk_pages(extract.extract_pages(args.pdf))
    vectors = llm.embed_chunks(chunks)
    items = images.load_images()
    image_vectors = images.build_image_index(items)
    golden = json.loads((C.ROOT_DIR / "tests/golden.json").read_text(encoding="utf-8"))

    gate_count = content_count = image_count = required_answers = 0
    for index, case in enumerate(golden, start=1):
        question = case["q"]
        result = rag.answer(question, chunks, vectors)
        image = images.pick_image(question, result["answer"], items, image_vectors, result["grounded"])
        image_id = image["id"] if image else None
        score = f"{image['score']:.3f}" if image else "-"
        expects_answer = not case.get("expect_refusal", False)
        gate_ok = result["grounded"] == expects_answer
        if expects_answer:
            expected = case["expect_words"]
            text = " ".join(result["answer"].casefold().split())
            content_ok = result["grounded"] and all(term.casefold() in text for term in expected)
            required_answers += 1
            content_count += content_ok
        else:
            content_ok = result["answer"] == rag.REFUSAL
        image_ok = image_id == case["expect_image"]
        gate_count += gate_ok
        image_count += image_ok
        print(
            f"{index:2}  {result['top_score']:.3f}  "
            f"{'pass' if gate_ok else 'FAIL':4}  {'pass' if content_ok else 'FAIL':4}  "
            f"{image_id or '-':7}  {score:5}  {'pass' if image_ok else 'FAIL'}  {question}"
        )
        if args.show_answers:
            print("    " + " ".join(result["answer"].split()))
    print(f"answer-gating {gate_count}/{len(golden)}")
    print(f"answer-content keywords {content_count}/{required_answers}")
    print(f"diagram accuracy {image_count}/{len(golden)}")


if __name__ == "__main__":
    main()
