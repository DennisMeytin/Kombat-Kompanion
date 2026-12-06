"""Score the retriever on the test questions in eval/questions.json.

For each question, the test set lists the source pages (document titles) that contain the answer.
A question counts as a hit at k if any of those pages is among the top k retrieved passages.

Metrics:
- Hit@3: right page in the top 3 (what search.py shows).
- Hit@6: right page in the top 6 (what answer.py gives Claude).
- MRR: mean reciprocal rank of the first right page (1 = always first, 0 = never in the top 6).
Off-topic questions have no right page; for those it reports the top score, which should be low.

Usage:
    python src/evaluate.py             # summary plus one line per question
    python src/evaluate.py --misses    # only list the questions that missed at 6
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

from search import load_index, search

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "eval" / "questions.json"
K = 6


def first_hit_rank(results: list[tuple[float, dict]], expected: list[str]) -> int | None:
    for rank, (_, c) in enumerate(results, 1):
        if c["title"] in expected:
            return rank
    return None


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    only_misses = "--misses" in sys.argv
    index = load_index()
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))

    known_titles = {c["title"] for c in index["chunks"]}
    for q in questions:
        for title in q["expected"]:
            if title not in known_titles:
                raise SystemExit(f"Question {q['id']}: expected page not in the index: {title!r}")

    by_type = defaultdict(list)
    print(f"{'#':>3}  {'type':9} {'rank':>4}  question")
    for q in questions:
        results = search(index, q["question"], k=K)
        if not q["expected"]:
            top = results[0][0] if results else 0.0
            if not only_misses:
                print(f"{q['id']:>3}  {q['type']:9}    -  {q['question']}  (off-topic; top score {top:.2f})")
            continue
        rank = first_hit_rank(results, q["expected"])
        by_type[q["type"]].append(rank)
        if only_misses and rank is not None:
            continue
        shown = str(rank) if rank else "miss"
        top_title = results[0][1]["title"] if results else "(nothing)"
        print(f"{q['id']:>3}  {q['type']:9} {shown:>4}  {q['question']}"
              + ("" if rank == 1 else f"   [top: {top_title}]"))

    def scores(ranks: list[int | None]) -> str:
        n = len(ranks)
        hit3 = sum(1 for r in ranks if r and r <= 3)
        hit6 = sum(1 for r in ranks if r)
        mrr = sum(1 / r for r in ranks if r) / n
        return f"Hit@3 {hit3:>2}/{n:<2}  Hit@6 {hit6:>2}/{n:<2}  MRR {mrr:.2f}"

    all_ranks = [r for ranks in by_type.values() for r in ranks]
    print(f"\nAll answerable questions   {scores(all_ranks)}")
    for qtype in sorted(by_type):
        print(f"  {qtype:24} {scores(by_type[qtype])}")


if __name__ == "__main__":
    main()
