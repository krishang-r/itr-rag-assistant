# Corpus sources

Only **official Income Tax Department** pages are indexed. Aggregator sites
(ClearTax, Tax2win, etc.) were used only to sanity-check answers while building
the eval set - they are **not** part of the corpus.

> **Known limitation:** tax rules change every year (slabs, limits, due dates).
> Every document below is a point-in-time snapshot taken on the access date
> shown. Answers may go stale after the next Budget / AY rollover; re-run
> `python -m src.scrape` and re-ingest to refresh.

| # | Document | Source URL | Accessed | Words | Status |
|---|---|---|---|---|---|
| 1 | File ITR-1 (Sahaj) Online - FAQs | <https://www.incometax.gov.in/iec/foportal/help/e-filing-itr1-form-sahaj-faq> | 2026-07-26 | 2393 | ok |
| 2 | FAQs on New Tax vs Old Tax Regime | <https://www.incometax.gov.in/iec/foportal/help/new-tax-vs-old-tax-regime-faqs> | 2026-07-26 | 1688 | ok |
| 3 | Salaried Individuals for AY 2026-27 | <https://www.incometax.gov.in/iec/foportal/help/individual/return-applicable-1> | 2026-07-26 | 4382 | ok |
| 4 | deductions | <https://www.incometaxindia.gov.in/w/deductions> | - | 0 | FAILED (HTTPError: 403 Client Error: Forbidden for url: https://www.incometaxindia.gov.in/w/deductions) |
| 5 | Downloads | <https://www.incometax.gov.in/iec/foportal/downloads> | 2026-07-26 | 211 | ok |

## Notes

- `data/raw_html/` holds the cached HTML exactly as fetched; `data/raw_text/`
  holds the cleaned text that is actually ingested. Neither is committed —
  the pages belong to the Income Tax Department, so this table carries the
  URLs and `python -m src.scrape` regenerates both directories.
- `www.incometaxindia.gov.in` sits behind a bot filter that rejects scripted
  requests (HTTP 403). Save that page from the browser as
  `data/raw_html/<slug>.html` and re-run the scraper to parse it locally.
- Each .txt file carries its source URL and access date in a header block, so
  provenance survives into chunking and can be shown as a citation.
