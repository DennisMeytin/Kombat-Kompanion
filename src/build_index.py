"""Chunk the scraped wiki pages and build a searchable retrieval index.

Pipeline step 2 of the RAG system:
    data/raw/*.json  ->  chunks (by section, ~1,000 characters, with overlap)
                     ->  TF-IDF vectors  ->  data/index/

This first version uses TF-IDF (keyword-weighted) vectors as a baseline retriever.
The final version will swap in neural embeddings plus a vector database and compare
the two (see README, "Planned approach").

Usage:
    python src/build_index.py
"""

import json
import re
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
INDEX_DIR = ROOT / "data" / "index"

CHUNK_CHARS = 1000      # target chunk size
OVERLAP_PARAS = 1       # carry the last paragraph into the next chunk for context


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split page text on the '## Heading' markers the scraper inserts."""
    parts = re.split(r"^## (.+)$", text, flags=re.M)
    sections = [("Overview", parts[0])]
    sections += [(parts[i].strip(), parts[i + 1]) for i in range(1, len(parts) - 1, 2)]
    return [(h, body.strip()) for h, body in sections if body.strip()]


def chunk_section(body: str) -> list[str]:
    """Pack paragraphs into chunks of about CHUNK_CHARS, overlapping by one paragraph."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    chunks, current = [], []
    for p in paras:
        if current and sum(len(x) for x in current) + len(p) > CHUNK_CHARS:
            chunks.append("\n\n".join(current))
            current = current[-OVERLAP_PARAS:] if OVERLAP_PARAS else []
        current.append(p)
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def build_chunks() -> list[dict]:
    chunks = []
    for path in sorted(RAW_DIR.glob("*.json")):
        page = json.loads(path.read_text(encoding="utf-8"))
        for heading, body in split_sections(page["text"]):
            for i, text in enumerate(chunk_section(body)):
                chunks.append({
                    "id": f"{page['title']}#{heading}#{i}",
                    "title": page["title"],
                    "section": heading,
                    "url": page["url"],
                    "scraped_at": page["scraped_at"],
                    # Prefix the page title so a chunk about "Scorpion" still
                    # matches a query for Scorpion even if the body never names him.
                    "text": f"{page['title']} - {heading}\n{text}",
                })
    return chunks


def main() -> None:
    chunks = build_chunks()
    if not chunks:
        raise SystemExit(f"No pages found in {RAW_DIR}. Run src/scrape_wiki.py first.")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),   # unigrams + bigrams ("faction wars", "alliance credits")
        sublinear_tf=True,
        min_df=1,
    )
    matrix = vectorizer.fit_transform(c["text"] for c in chunks)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "matrix": matrix, "chunks": chunks},
                INDEX_DIR / "tfidf_index.joblib")

    pages = len({c["title"] for c in chunks})
    sizes = sorted(len(c["text"]) for c in chunks)
    print(f"Indexed {len(chunks)} chunks from {pages} pages "
          f"(median chunk {sizes[len(sizes) // 2]} chars, vocabulary {len(vectorizer.vocabulary_):,} terms)")
    print(f"Saved to {INDEX_DIR / 'tfidf_index.joblib'}")


if __name__ == "__main__":
    main()
