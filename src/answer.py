"""Ask Kombat Kompanion a question and get a written answer with sources.

This is the full RAG loop: search.py finds the most relevant passages, then
Claude writes an answer using only those passages, citing each claim as [1],
[2], ... If the passages don't cover the question, it says it doesn't know
instead of guessing.

Needs an Anthropic API key in a .env file in the project root (see .env.example):
    ANTHROPIC_API_KEY=...

Usage:
    python src/answer.py "should I ascend dark raiden"
    python src/answer.py --show-passages "how do survivor multipliers stack"
    python src/answer.py            # interactive mode
"""

import os
import sys
from datetime import date
from pathlib import Path

import anthropic

from search import SOURCE_LABELS, load_index, provenance, search

ROOT = Path(__file__).resolve().parent.parent
MODEL = "claude-opus-5-5"
K_PASSAGES = 6  # more than search.py shows, since TF-IDF often ranks the best passage 3rd or lower

SYSTEM_PROMPT = """\
You are Kombat Kompanion, a helper for players of the mobile game Mortal Kombat Mobile \
(new, returning and current players). You answer questions about which characters to get, \
which equipment to prioritize, game modes, and where to spend or save currencies.

Answer using only the numbered passages you are given. Each passage says where it comes from:
- "Official help center" and "Summary of official FAQ" are from the game's publisher.
- "Fandom wiki" is a community wiki. It can be out of date, and it has no pages for some newer characters.
- "Summary of Reddit post" is community opinion or community testing. Say so when you use it \
(for example "according to the community tier list").
- Text marked "Player note (project author)" is the project author's own experience. Present it as \
a player's experience, not as fact.

Rules:
- If the question is not about Mortal Kombat Mobile, say in one sentence that you only help with \
Mortal Kombat Mobile, and stop.
- Cite every claim with the passage number in square brackets, like [2] or [2][5]. Never write \
ranges such as [2-6]. Only cite passages you actually used.
- If the passages don't answer the question, say plainly that you don't have that information, and \
mention what related information you do have, if any. Never fill gaps from your own memory of the \
game, because the game changes often and the passages are the only reliable source here.
- Pay attention to dates. You are told today's date. If a passage describes an event or offer whose \
end date has passed (marked ENDED), say it has ended. If a passage is tied to a game version or is \
old, mention that it may be outdated. If the question asks about "now" or "the latest" and the \
passages can't tell you what is current, say so.
- If passages disagree, say so and prefer the official and more recent one.
- Keep answers short and practical: a direct answer first, then the key reasons. Use a short list \
when it helps. Use plain words; explain game terms the first time (for example, "FX means Fusion 10").
"""


def load_api_key() -> None:
    """Load ANTHROPIC_API_KEY from .env into the environment, without printing it."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.strip().partition("=")
            if sep and name.strip() == "ANTHROPIC_API_KEY":
                os.environ["ANTHROPIC_API_KEY"] = value.strip().strip('"').strip("'")
                return
    raise SystemExit("No API key found. Put ANTHROPIC_API_KEY=... in a .env file in the project root.")


def format_passages(results: list[tuple[float, dict]]) -> str:
    blocks = []
    for n, (_, c) in enumerate(results, 1):
        body = c["text"].split("\n", 1)[-1].strip()
        blocks.append(
            f"[{n}] {c['title']} > {c['section']}\n"
            f"Source: {provenance(c)}\n"
            f"URL: {c['url']}\n\n{body}"
        )
    return "\n\n---\n\n".join(blocks)


def ask_claude(client: anthropic.Anthropic, question: str, results: list[tuple[float, dict]]) -> str:
    if results:
        passages = format_passages(results)
    else:
        passages = "(No passages matched this question.)"
    user_message = (
        f"Today's date: {date.today().isoformat()}\n\n"
        f"Passages:\n\n{passages}\n\n"
        f"Question: {question}"
    )
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        output_config={"effort": "medium"},
        # If a safety filter declines the request, the API retries it on a fallback model.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": user_message}],
    )
    if response.stop_reason == "refusal":
        return "Sorry, I can't help with that question."
    return "".join(block.text for block in response.content if block.type == "text").strip()


def cited_sources(answer: str, results: list[tuple[float, dict]]) -> list[str]:
    """One line per cited page; passages from the same page are grouped, e.g. [1][2][4]."""
    pages: dict[str, dict] = {}
    for n, (_, c) in enumerate(results, 1):
        if f"[{n}]" in answer:
            page = pages.setdefault(c["url"], {"nums": [], "chunk": c})
            page["nums"].append(n)
    lines = []
    for url, page in pages.items():
        c = page["chunk"]
        label = SOURCE_LABELS.get(c.get("source", ""), "source")
        nums = "".join(f"[{n}]" for n in page["nums"])
        lines.append(f"  {nums} {c['title']} ({label}): {url}")
    return lines


def answer(client: anthropic.Anthropic, index: dict, question: str, show_passages: bool = False) -> None:
    results = search(index, question, k=K_PASSAGES)
    if show_passages:
        print("\nPassages given to Claude:")
        for n, (score, c) in enumerate(results, 1):
            print(f"  [{n}] {c['title']} > {c['section']}   (score {score:.2f})")
    try:
        text = ask_claude(client, question, results)
    except anthropic.AuthenticationError:
        raise SystemExit("The API key was rejected. Check ANTHROPIC_API_KEY in .env.")
    except anthropic.RateLimitError:
        print("Rate limited by the API. Wait a moment and try again.")
        return
    except anthropic.APIStatusError as e:
        print(f"API error ({e.status_code}): {e.message}")
        return
    except anthropic.APIConnectionError:
        print("Couldn't reach the API. Check your internet connection.")
        return
    print()
    print(text)
    sources = cited_sources(text, results)
    if sources:
        print("\nSources:")
        print("\n".join(sources))


def main() -> None:
    args = sys.argv[1:]
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252, which garbles dashes
    show_passages = "--show-passages" in args
    args = [a for a in args if a != "--show-passages"]
    load_api_key()
    client = anthropic.Anthropic()
    index = load_index()
    if args:
        answer(client, index, " ".join(args), show_passages)
        return
    print("Kombat Kompanion. Ask a question (blank line to quit).")
    while q := input("\n> ").strip():
        answer(client, index, q, show_passages)


if __name__ == "__main__":
    main()
