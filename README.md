# Kombat Kompanion

**An AI helper for Mortal Kombat Mobile players, built with Retrieval-Augmented Generation (RAG).**

> Unofficial fan project for a university AI/ML course. Not affiliated with or endorsed by
> Warner Bros. Games or NetherRealm Studios. Game information comes from the community-run
> [Mortal Kombat Mobile Fandom wiki](https://mortalkombatx-mobile.fandom.com/) (CC BY-SA).

**Status:** Project proposal and initial prototype (milestone 1). The final project is due December 18.

## Summary

Kombat Kompanion is a RAG chatbot that helps new, returning and current Mortal Kombat Mobile
players find game information in one place, with sources cited. The proposal is in Section 1.
The initial work, in Section 2, is a Fandom wiki scraper using the MediaWiki API (291 pages
collected), section-based chunking, and a TF-IDF retrieval demo, with first results and lessons
learned. Next steps are embeddings with ChromaDB, Claude-generated answers with citations, an
evaluation question set, and a Streamlit chat app.

---

## 1. Project proposal

### Description

Kombat Kompanion is a chatbot that answers questions about Mortal Kombat Mobile:
which characters to build, which equipment to prioritize, where each currency is
best spent (and where it is wasted), and how the game modes work. It answers from
real community sources and links to each source it used, so players can check the answer.

### Why this project

I have played Mortal Kombat Mobile on and off since 2016. After a long break I came
back and was completely lost: new characters, new systems, new currencies, and changed
rules. The information exists, but it is scattered across the Fandom wiki, the official
patch notes, Reddit and Discord, and finding the answer to one simple question means
checking all of them.

New, returning and current players all run into this. A chatbot that can answer a
plain-English question in one place, and show where the answer came from, solves the
problem directly. It is also a natural fit for RAG: the knowledge is too specific and
changes too often for an LLM to know reliably on its own, so the model has to be
grounded in up-to-date sources.

### Objectives

1. **Collect** game knowledge from permitted sources into a local dataset, with the source URL and collection date kept for every page.
2. **Retrieve** the passages relevant to a player's question accurately.
3. **Answer** with an LLM that uses only the retrieved passages, cites them, and says "I don't know" when the sources don't cover the question instead of making something up.
4. **Evaluate** the system with a fixed set of test questions, measuring retrieval accuracy, answer correctness, and whether it refuses when it should.
5. **Deliver** a simple chat interface any player can use.

### Planned approach

The system is a standard RAG pipeline:

```
 Fandom wiki (MediaWiki API) ──┐
                               ├─> clean text ─> chunk by section ─> embed ─> vector store
 Community summaries ──────────┘                                               │
 (patch notes, Reddit posts)                                                   v
 Player question ─> embed ─> retrieve top-k passages ─> Claude writes answer with citations
```

| Stage | Prototype (now) | Final version (Dec 18) |
|---|---|---|
| Data collection | Fandom wiki via its MediaWiki API, about 300 pages: characters, equipment, currencies, challenges, buffs and debuffs | Same, plus hand-written summaries of patch notes and selected Reddit posts, and a refresh script |
| Chunking | Split by section heading, about 1,000 characters, one-paragraph overlap | Tune chunk size based on evaluation results |
| Retrieval | TF-IDF keyword vectors and cosine similarity (scikit-learn) | Neural embeddings (sentence-transformers) in a vector database (ChromaDB), compared against the TF-IDF baseline |
| Generation | Not yet: the demo shows the retrieved passages | Claude via the Anthropic API, with a system prompt that requires citations and refusal when the sources don't cover a question |
| Interface | Command line | Streamlit chat app |
| Evaluation | Spot checks | A test set of about 30 questions with known answers |

### Technologies

- **Python 3.12**
- **requests** and **BeautifulSoup**: wiki API access and HTML cleanup
- **scikit-learn**: TF-IDF baseline retriever
- **sentence-transformers** and **ChromaDB** (planned): embeddings and vector store
- **Anthropic API (Claude)** (planned): answer generation
- **Streamlit** (planned): chat interface

### Data sources and ground rules

Every source was checked before use. These rules apply to the whole project:

| Source | Decision | Reason |
|---|---|---|
| [MK Mobile Fandom wiki](https://mortalkombatx-mobile.fandom.com/) | **Used**, through the official MediaWiki API | The wiki's robots.txt allows API access. Content is CC BY-SA, so every answer credits and links its source. About 500 articles, actively maintained. |
| [mortalkombatmobile.com](https://mortalkombatmobile.com/) (official patch notes) | **Not scraped** | Its robots.txt disallows all crawlers (`Disallow: /`). Instead, I will write short summaries of recent patch notes myself, each linking to the original post. |
| Reddit (MK Mobile community) | **Used, as hand-picked post summaries** | Community guides and advice threads are some of the most useful information for returning players. Reddit's robots.txt blocks scraping, and its API requires approval and restricts AI use of content, so there is no automated collection. Instead I pick helpful, current posts and write short summaries in my own words, each with a link to the post and the post's date. Usernames are not included. |
| Discord | **Not used yet** | Discord's terms prohibit scraping and self-bots on every server, public or private. I am asking the community server's moderators whether selected guide channels can be summarized and credited in the same way as Reddit. It will only be added with their written permission. |

**Do:**

- Use official APIs and respect each site's robots.txt and terms.
- Rate-limit requests (one per second) and identify the scraper with a clear user agent.
- Keep the source URL and collection date with every passage, and cite sources in every answer.
- Have the bot say it doesn't know when the sources don't cover a question.
- Show how old the information is, since the game changes often. Skip community posts whose advice is out of date.
- Credit community content by linking the original post, without naming or quoting individual users.

**Don't:**

- Scrape sites that disallow it (the official site, Reddit, Discord), or use community content without permission where it is required.
- Republish scraped content wholesale. The bot summarizes and links back.
- Give advice on cheats, exploits, account sharing or anything else against the game's rules.
- Present the project as official.

### Expected outcomes

- A working chatbot that answers common player questions accurately, with source links.
- A measured comparison of keyword (TF-IDF) and embedding-based retrieval on the same test questions.
- Evidence about where RAG helps and where it fails here, for example outdated wiki pages or questions that need information from several pages at once.
- Documentation good enough for anyone to rebuild the dataset and run the bot.

### Timeline

| Dates | Work |
|---|---|
| Dec 4 | Proposal, scraper, baseline index and retrieval demo (this milestone) |
| Dec 5–9 | Embeddings and ChromaDB, Claude answer generation, patch-note and Reddit post summaries |
| Dec 10–13 | Test question set, evaluation, chunking and prompt tuning |
| Dec 14–16 | Streamlit chat interface |
| Dec 17–18 | Final results, README write-up, submission |

---

## 2. Initial work (milestone 1)

What exists now:

1. **`src/scrape_wiki.py`**: Collects pages from the Fandom wiki through the MediaWiki API, cleans the HTML into plain text (keeping infobox stats like "Rarity: Diamond"), and saves each page as JSON with its URL, revision ID, collection time and license.
2. **`src/build_index.py`**: Splits pages into section-based chunks and builds a TF-IDF index.
3. **`src/search.py`**: Takes a question and returns the top passages with their source links. If nothing matches well, it says so, which is the behaviour the final chatbot will build on.

### How to run

```powershell
git clone <this repo>
cd kombat-kompanion
python -m pip install -r requirements.txt

python src/scrape_wiki.py              # ~5-8 minutes (one request per second)
python src/build_index.py
python src/search.py "what are koins used for"
python src/search.py                   # interactive mode
```

Scraped data is not committed to the repo (`data/` is in `.gitignore`), so the
scraper has to be run first. To try it quickly, `python src/scrape_wiki.py --limit 40` fetches a small sample.

The Anthropic API key is not needed yet. When the generation step is added, copy
`.env.example` to `.env` and put the key there. `.env` is ignored by git.

### First results

The first full run (December 4) collected **291 wiki pages**, split into **2,044 chunks** (median 466 characters), with a vocabulary of about 40,600 terms. The scrape took about 6 minutes at one request per second.

Three spot-check questions against the TF-IDF baseline:

| Question | Top result | Verdict |
|---|---|---|
| "what are koins used for" | **Koins** page, overview section (score 0.22) | Correct. Exactly the passage a player needs. |
| "how do I get equipment" | Trivia section of one equipment card (score 0.14) | **Miss.** The Equipment page answers this, but it says "obtained", not "get". Keyword matching can't connect words with the same meaning. |
| "what is the best pizza topping" (off-topic) | Strategy sections that contain the word "best" (score 0.14) | **Should have returned nothing.** Common words push unrelated passages over the "not covered" cutoff. |

Example output:

```text
> python src/search.py "what are koins used for"

  [1] Koins > Overview   (score 0.22)
      Koins are an in-game currency used for buying all the bronze and silver characters, as
      well as certain gold characters, such as Raiden/Thunder God. Koins are also used to buy
      a few packs, Upgrades, support cards, and buy through Challenge Mode. ...
      Source: https://mortalkombatx-mobile.fandom.com/wiki/Koins  (scraped 2026-12-05)
```

**What this tells me for the rest of the project:**

1. **Keyword retrieval isn't enough.** Players ask in everyday words ("get", "best", "worth it") that don't match the wiki's wording. This supports the plan to use semantic embeddings, and the evaluation will measure how much they help.
2. **Refusal needs more than a score cutoff.** A single similarity threshold can't reliably tell "off-topic" from "on-topic but worded differently". The final version will also have Claude judge whether the retrieved passages actually answer the question.
3. **Small chunks make weak results.** Many top hits are short "Trivia" lines with little useful content. The next step is to filter or merge very small sections and tune chunk size.
4. **The wiki covers the basics well, but not "what should I do" advice.** It describes characters and items but rarely says what to prioritize. That advice will come from combining facts across pages in the LLM step, plus the patch-note and Reddit summaries, which is where most practical "spend this, skip that" advice lives. This is the main risk to watch.

---

## 3. Results and conclusions

To be completed for the final submission on December 18.

## Credits

Game information: [Mortal Kombat Mobile Fandom wiki](https://mortalkombatx-mobile.fandom.com/) contributors, licensed
[CC BY-SA](https://www.fandom.com/licensing). Mortal Kombat is a trademark of Warner Bros. Entertainment Inc.
