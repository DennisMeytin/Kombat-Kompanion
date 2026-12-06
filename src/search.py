"""Ask a question and get back the most relevant wiki passages, with sources.

This is the retrieval half of the RAG chatbot. The final version passes these
passages to Claude to write a grounded answer; for now it shows what the model
would be given, which is the part that decides whether answers can be right.

Usage:
    python src/search.py "what should I spend souls on"
    python src/search.py            # interactive mode
"""

import sys
import textwrap
from datetime import date
from pathlib import Path

import joblib
from sklearn.metrics.pairwise import linear_kernel

INDEX_PATH = Path(__file__).resolve().parent.parent / "data" / "index" / "tfidf_index.joblib"
TOP_K = 3
MIN_SCORE = 0.05  # below this, treat the question as not covered by the sources


def load_index() -> dict:
    if not INDEX_PATH.exists():
        raise SystemExit("No index found. Run src/scrape_wiki.py then src/build_index.py first.")
    return joblib.load(INDEX_PATH)


def search(index: dict, query: str, k: int = TOP_K) -> list[tuple[float, dict]]:
    q = index["vectorizer"].transform([query])
    scores = linear_kernel(q, index["matrix"]).ravel()  # cosine similarity (TF-IDF rows are L2-normalized)
    top = scores.argsort()[::-1][:k]
    return [(float(scores[i]), index["chunks"][i]) for i in top if scores[i] >= MIN_SCORE]


SOURCE_LABELS = {
    "fandom_wiki": "Fandom wiki",
    "official_help_center": "Official help center",
    "summary_official": "Summary of official FAQ",
    "summary_reddit": "Summary of Reddit post",
    "summary_patch_notes": "Summary of patch notes",
}


def provenance(c: dict) -> str:
    """Source type plus the most relevant date, flagging time-limited content that has ended."""
    parts = [SOURCE_LABELS.get(c.get("source", ""), c.get("source", "source"))]
    if c.get("posted"):
        parts.append(f"posted {c['posted']}")
    if c.get("valid_until"):
        ended = c["valid_until"] < date.today().isoformat()
        parts.append(f"{'ENDED' if ended else 'runs until'} {c['valid_until']}")
    parts.append(f"collected {c.get('collected') or c.get('scraped_at', '')[:10]}")
    return ", ".join(parts)


def show(query: str, results: list[tuple[float, dict]]) -> None:
    print(f"\nQ: {query}")
    if not results:
        print("  No good match in the wiki data. (The chatbot will say it doesn't know.)")
        return
    for rank, (score, c) in enumerate(results, 1):
        body = c["text"].split("\n", 1)[-1]
        snippet = textwrap.shorten(" ".join(body.split()), 300, placeholder=" ...")
        print(f"\n  [{rank}] {c['title']} > {c['section']}   (score {score:.2f})")
        print(textwrap.indent(textwrap.fill(snippet, 88), "      "))
        print(f"      Source: {c['url']}")
        print(f"      ({provenance(c)})")


def main() -> None:
    index = load_index()
    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:])
        show(q, search(index, q))
        return
    print("Kombat Kompanion: retrieval demo. Ask a question (blank line to quit).")
    while q := input("\n> ").strip():
        show(q, search(index, q))


if __name__ == "__main__":
    main()
