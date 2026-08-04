# ITR Assistant

A retrieval-augmented question-answering system over **official Income Tax Department of
India** pages. Ask a question about filing an income tax return; get an answer drawn only
from government sources, with the source URL and the date that page was captured.

![The app, before asking](docs/app-home.png)

Built end to end: scraping and corpus cleaning, chunking, embeddings, a vector store,
retrieval, generation, and a measured evaluation baseline. The interesting parts are
written up in [`storyline.md`](storyline.md) — what broke, why, and what the fix was.

---

## Why the interface shows what it shows

Three things are deliberately on screen, each because the evaluation showed it is where the
system actually fails.

![An answered question, with sources](docs/app-answer.png)

**The capture date, next to every source.** The corpus is a point-in-time snapshot of rules
that change with every Budget. An answer with no date looks equally authoritative whether
it is current or a year stale, so `accessed_on` travels from the scraper all the way to the
citation.

**The retrieved passages and their similarity scores.** The single worst failure found in
evaluation was a confident *"the context does not contain that"* for a question the corpus
does answer — the right passage was simply ranked 9th. Showing what the model was given
turns that from a mystery into something diagnosable in one glance.

![Retrieved passages with similarity scores](docs/app-passages.png)

**A weak-match warning** when the top similarity falls below 0.45, so a thin retrieval is
flagged before the answer is trusted.

---

## Quick start

```bash
# 1. environment
conda activate itr_rag_env          # or your venv
pip install -r requirements.txt

# 2. API keys — copy .env.example to .env and fill in
#    GOOGLE_API_KEY_1=...           (numbered keys let the evaluation
#    GOOGLE_API_KEY_2=...            spread its cost across several
#    GOOGLE_API_KEY_3=...            free-tier quotas)

# 3. fetch the corpus, then build the index
python -m src.scrape
python -m src.ingest --reset

# 4. run the app
python -m streamlit run app.py
```

> **Use `python -m streamlit`, not bare `streamlit`.** The bare command resolves through
> `PATH` and may pick a different interpreter than the one you activated — which surfaces
> as a confusing `ModuleNotFoundError` for a package that `pip` insists is installed.

Command-line equivalents:

```bash
python -m src.retrieve "Can I claim HRA in the new regime?" --top-k 3
python -m src.generate "Can I claim HRA in the new regime?"
python -m src.evaluate                    # retrieval scoring, free, no API calls
```

---

## The corpus

Five official pages targeted, four in the index — **8,699 words**, chunked to **150 chunks**
at 500 characters with 100 overlap.

| Document | Words |
|---|---:|
| `salaried-return-applicable.txt` | 4,434 |
| `itr1-sahaj-faq.txt` | 2,351 |
| `new-vs-old-regime-faq.txt` | 1,676 |
| `downloads.txt` | 238 |

**Only `incometax.gov.in` / `incometaxindia.gov.in` are indexed.** Aggregator sites
(ClearTax, Tax2win, …) were used only to sanity-check answers while writing the evaluation
questions — never indexed. See [`sources.md`](sources.md) for URLs and access dates.

One target page sits behind an Akamai bot filter and returns 403 to any scripted request.
Rather than defeat it, the scraper prefers a manually saved copy in `data/raw_html/` if one
is present, and the failure is recorded in `sources.md` rather than hidden.

### Cleaning was not optional

The extracted text needed real repair before it was safe to index. Two examples, both found
by reading the files line by line rather than trusting word counts:

- A genuine 3-column data table was flattened into loose paragraphs and lost a column, so
  the corpus stated the old-regime surcharge above ₹5 crore was **25%** when the source says
  **37%**. A wrong number with an official citation attached is the worst possible output.
- Three income-tax slab tables — for under-60, 60–80 and 80+ — lost the captions that were
  the only thing distinguishing them, leaving what looked like three contradictory copies of
  one table.

Details in [`storyline.md` §8](storyline.md).

---

## Architecture

```
incometax.gov.in
      │  src/scrape.py      fetch, cache HTML, strip chrome, keep tables + Q&A structure
      ▼
data/raw_text/*.txt         provenance header + cleaned body
      │  src/ingest.py      header → metadata, chunk, embed (all-MiniLM-L6-v2, 384-d)
      ▼
data/vector_store/          ChromaDB, deterministic ids, idempotent upsert
      │  src/retrieve.py    cosine similarity → (Document, score) tuples
      ▼
src/generate.py             context + prompt → Gemini → answer + sources
      │
      ▼
app.py                      Streamlit UI
```

| File | Role |
|---|---|
| [`src/scrape.py`](src/scrape.py) | Fetch and clean official pages into `data/raw_text/` |
| [`src/ingest.py`](src/ingest.py) | Load, chunk, embed, upsert into ChromaDB |
| [`src/retrieve.py`](src/retrieve.py) | Embed a query, rank chunks by cosine similarity |
| [`src/generate.py`](src/generate.py) | Prompt, call Gemini, return answer **and** sources |
| [`src/evaluate.py`](src/evaluate.py) | Score retrieval and answers against the eval set |
| [`app.py`](app.py) | Streamlit front end |
| [`storyline.md`](storyline.md) | Build log: every failure and its fix |

Three design decisions worth stating, each a fix for a bug that actually happened:

- **The provenance header never reaches the embeddings.** It is split off at load time into
  `Document.metadata`, so `source_url` and `accessed_on` are available for citation without
  polluting the vector space.
- **Chunk ids are deterministic** (`<source_file>:<n>`) and writes use `upsert`, so re-running
  ingestion overwrites rather than appending a second copy of the corpus.
- **The collection name encodes model + chunk size + overlap**
  (`itr_allminilml6v2_fixed500_100`), so two chunking experiments cannot silently merge into
  one index.

---

## Evaluation

23 hand-written questions in [`eval/eval_questions.json`](eval/eval_questions.json) — 21
answerable, 2 deliberately **out of corpus** to test whether the system refuses rather than
invents. Each carries an expected answer, the source document and the source section.

### Retrieval — automatic, free to re-run

Scored with no LLM calls, so it can be re-run after every chunking change.

| Metric | top-3 |
|---|---|
| Correct **document** retrieved | **20/21 (95.2%)** |
| Correct **section** retrieved | **17/21 (81.0%)** |
| Correct document ranked #1 | 17/21 |

```bash
python -m src.evaluate --top-k 3     # writes eval/baseline_retrieval.{md,csv}
```

### Answers — generated, then graded by hand

| Verdict | Count |
|---|---|
| correct | **16 / 23** |
| partial | 2 |
| wrong | 5 |

Not auto-graded: with 23 questions, a model grading a model puts a second unvalidated
system between you and the truth.

**Three of the five failures were harness bugs, not system failures.** `response.content`
from a reasoning-capable Gemini model is a list of content blocks, not a string, and
`max_tokens` has to cover reasoning tokens too — so three answers were silently truncated
mid-sentence. With those fixed the honest baseline is nearer **19/23 (~83%)**. Both bugs are
now guarded: type and emptiness assertions, `finish_reason` capture, and a truncation flag
printed per question.

Because the free tier is the binding constraint, the evaluation splits questions into sets
and spends one API key per set:

```bash
python -m src.evaluate --answers --list-sets   # show the split, call nothing
python -m src.evaluate --answers --set 1       # spend only key 1
```

Sets are deterministic, results save after every question, and re-runs skip work already
paid for.

---

## Known limitations

**Table retrieval is the weak point.** Asking *"What are the income tax slab rates for AY
2026-27 under the new regime?"* returns prose *about* the regime; the slab table itself ranks
9th and never reaches the model, which then correctly reports it cannot answer. The cause is
structural: table rows are pipes and digits (`Up to ₹2,50,000 | Nil | …`) with almost no
lexical overlap with a natural-language question, while the paragraph beside them contains
every word the question uses. A sentence-embedding model matches prose to prose, so the
paragraph that *mentions* slabs beats the table that *contains* them. Fixing the corpus was
necessary and not sufficient.

**Document-level retrieval accuracy flatters the system.** 95.2% counts the right *file*
being retrieved, which means little when one file holds thirty unrelated FAQs. One graded
failure scored as a retrieval hit and was only caught by reading the generated answer.

**Answers can omit which regime a figure belongs to.** Two graded answers gave a correct
deduction limit without saying it applies only under the old regime — while the new regime
is the default. Not false, but incomplete in a way that matters to someone actually filing.

**The corpus is a snapshot.** Every document carries `accessed_on`. Tax rules change with
each Budget; re-run `python -m src.scrape && python -m src.ingest --reset` to refresh.

**Not tax advice.** Answers come only from the indexed pages and may be incomplete or out of
date. Check the cited source before acting on anything here.

---

## Project layout

```
├── app.py                  Streamlit UI
├── src/
│   ├── scrape.py           corpus acquisition + cleaning
│   ├── ingest.py           chunk → embed → ChromaDB
│   ├── retrieve.py         similarity search
│   ├── generate.py         prompt + Gemini + citations
│   ├── evaluate.py         retrieval and answer scoring
│   └── notebook.ipynb      exploration log (src/*.py is the reproducible path)
├── eval/
│   ├── eval_questions.json 23 questions with expected answers and sources
│   ├── baseline_retrieval.{md,csv}
│   └── baseline_answers.{json,md}
├── data/
│   ├── raw_html/           cached pages exactly as fetched
│   ├── raw_text/           cleaned corpus (what is indexed)
│   └── vector_store/       ChromaDB
├── sources.md              auto-generated provenance table
└── storyline.md            build log: failures, causes, fixes
```

`data/` and `eval/` outputs are gitignored — the pages belong to the Income Tax Department,
and `sources.md` plus `python -m src.scrape` regenerate them.

## Stack

Python 3.12 · sentence-transformers (`all-MiniLM-L6-v2`) · ChromaDB · LangChain
(`langchain-text-splitters`, `langchain-core`) · Google Gemini · Streamlit
