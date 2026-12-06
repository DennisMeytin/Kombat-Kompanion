"""Ask a question and get back the most relevant wiki passages, with sources.

This is the retrieval half of the RAG chatbot. The final version passes these
passages to Claude to write a grounded answer; for now it shows what the model
would be given, which is the part that decides whether answers can be right.

Usage:
    python src/search.py "what should I spend souls on"
    python src/search.py --method tfidf "what should I spend souls on"   # tfidf, embed or hybrid
    python src/search.py            # interactive mode
"""

import sys
import textwrap
from datetime import date
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics.pairwise import linear_kernel

import embeddings

INDEX_PATH = Path(__file__).resolve().parent.parent / "data" / "index" / "tfidf_index.joblib"
TOP_K = 3
MIN_SCORE = 0.05  # below this, treat the question as not covered by the sources


METHODS = ("tfidf", "embed", "hybrid")
DEFAULT_METHOD = "embed"  # best on the evaluation set; see README
RRF_K = 60        # standard constant for reciprocal rank fusion
FUSION_DEPTH = 50  # how many results from each retriever take part in the fusion


def load_index() -> dict:
    if not INDEX_PATH.exists():
        raise SystemExit("No index found. Run src/scrape_wiki.py then src/build_index.py first.")
    index = joblib.load(INDEX_PATH)
    if embeddings.EMBEDDINGS_PATH.exists():
        index["vectors"], index["embed_model"] = embeddings.load(index["chunks"])
    return index


def tfidf_scores(index: dict, query: str) -> np.ndarray:
    q = index["vectorizer"].transform([query])
    return linear_kernel(q, index["matrix"]).ravel()  # cosine similarity (TF-IDF rows are L2-normalized)


def embed_scores(index: dict, query: str) -> np.ndarray:
    if "vectors" not in index:
        raise SystemExit("No embeddings found. Run src/build_index.py (without --no-embeddings).")
    return index["vectors"] @ embeddings.embed_query(query, index["embed_model"])  # cosine (normalized)


def search(index: dict, query: str, k: int = TOP_K, method: str = DEFAULT_METHOD) -> list[tuple[float, dict]]:
    """Top-k passages as (score, chunk).

    tfidf:  keyword match; passages under MIN_SCORE are dropped.
    embed:  meaning match with neural embeddings.
    hybrid: both rankings merged with reciprocal rank fusion. Each passage scores the sum of
            1 / (RRF_K + rank) over the two lists, so it rewards passages that both retrievers
            rank highly, and still keeps exact-name hits that only keyword search finds.
    """
    chunks = index["chunks"]
    if method == "tfidf":
        scores = tfidf_scores(index, query)
        top = scores.argsort()[::-1][:k]
        return [(float(scores[i]), chunks[i]) for i in top if scores[i] >= MIN_SCORE]
    if method == "embed":
        scores = embed_scores(index, query)
        top = scores.argsort()[::-1][:k]
        return [(float(scores[i]), chunks[i]) for i in top]
    if method == "hybrid":
        fused: dict[int, float] = {}
        for scores in (tfidf_scores(index, query), embed_scores(index, query)):
            for rank, i in enumerate(scores.argsort()[::-1][:FUSION_DEPTH], 1):
                fused[int(i)] = fused.get(int(i), 0.0) + 1 / (RRF_K + rank)
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [(fused[i], chunks[i]) for i in top]
    raise ValueError(f"Unknown method {method!r}; use one of {METHODS}")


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
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    method = DEFAULT_METHOD
    if "--method" in args:
        i = args.index("--method")
        method = args[i + 1]
        del args[i:i + 2]
    index = load_index()
    if args:
        q = " ".join(args)
        show(q, search(index, q, method=method))
        return
    print(f"Kombat Kompanion: retrieval demo ({method}). Ask a question (blank line to quit).")
    while q := input("\n> ").strip():
        show(q, search(index, q, method=method))


if __name__ == "__main__":
    main()
