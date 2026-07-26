"""Scrape official Income Tax Department pages into clean .txt files for the RAG corpus.

Only official government sources (incometax.gov.in / incometaxindia.gov.in) are indexed.
Aggregator/blog sites are deliberately excluded - see sources.md.

Usage:
    python -m src.scrape                # fetch everything in SOURCES
    python -m src.scrape --only slabs   # fetch sources whose slug contains "slabs"

Pages behind a bot-filter (Akamai 403) cannot be fetched programmatically. Save them
manually from the browser (Cmd+S -> "Web Page, Complete") into data/raw_html/<slug>.html
and re-run: the scraper picks up the local copy automatically.
"""

from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

ROOT = Path(__file__).resolve().parent.parent
RAW_HTML_DIR = ROOT / "data" / "raw_html"
TEXT_DIR = ROOT / "data" / "raw_text"
SOURCES_MD = ROOT / "sources.md"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

REQUEST_DELAY_SEC = 2.0  # be polite to a government server
TIMEOUT_SEC = 30

# Content containers, most specific first. incometax.gov.in (Drupal) puts the page
# body in section#pad_0; incometaxindia.gov.in (Liferay) uses journal-content-article.
CONTENT_SELECTORS = [
    "section#pad_0",
    "div.journal-content-article",
    "div.field--name-body",
    "[role=main]",
    "main",
    "article",
]

# Chrome, nav, contact blocks and other boilerplate that survives the container pick.
DROP_SELECTORS = [
    "script", "style", "noscript", "nav", "header", "footer", "form",
    "section.block-callus2", "section#block-mainnavigation-2",
    "div.breadcrumb", "ul.pagination", ".sr-only", ".skip-link",
]


@dataclass(frozen=True)
class Source:
    slug: str
    url: str
    note: str


SOURCES: list[Source] = [
    Source(
        "itr1-sahaj-faq",
        "https://www.incometax.gov.in/iec/foportal/help/e-filing-itr1-form-sahaj-faq",
        "Official FAQs on filing ITR-1 (Sahaj) online.",
    ),
    Source(
        "new-vs-old-regime-faq",
        "https://www.incometax.gov.in/iec/foportal/help/new-tax-vs-old-tax-regime-faqs",
        "Official FAQs comparing the new and old tax regimes.",
    ),
    Source(
        "salaried-return-applicable",
        "https://www.incometax.gov.in/iec/foportal/help/individual/return-applicable-1",
        "Salaried individuals: which return/forms apply, slabs, due dates (AY 2026-27).",
    ),
    Source(
        "deductions",
        "https://www.incometaxindia.gov.in/w/deductions",
        "Deductions on which tax benefit can be claimed. NOTE: this host blocks "
        "automated requests (403); save it manually to data/raw_html/deductions.html. "
        "Largely overlaps the 'Tax deductions' section of the salaried page above "
        "(section 24(b) and the Chapter VI-A table), which IS in the corpus.",
    ),
    Source(
        "downloads",
        "https://www.incometax.gov.in/iec/foportal/downloads",
        "Offline utilities / ITR forms download page (AY-wise).",
    ),
]


# --------------------------------------------------------------------------- fetch


def fetch_html(source: Source) -> tuple[str, str]:
    """Return (html, provenance). Prefers a manually saved local copy if present."""
    local = RAW_HTML_DIR / f"{source.slug}.html"
    if local.exists():
        return local.read_text(encoding="utf-8", errors="ignore"), f"local file {local.name}"

    response = requests.get(source.url, headers=HEADERS, timeout=TIMEOUT_SEC)
    response.raise_for_status()
    response.encoding = response.encoding or "utf-8"
    # Cache the raw HTML so re-parsing never needs to re-hit the server.
    RAW_HTML_DIR.mkdir(parents=True, exist_ok=True)
    local.write_text(response.text, encoding="utf-8")
    return response.text, "live fetch"


# --------------------------------------------------------------------------- parse


def pick_content(soup: BeautifulSoup) -> Tag:
    """Pick the densest matching content container, falling back to <body>."""
    best: Tag | None = None
    best_len = 0
    for selector in CONTENT_SELECTORS:
        for element in soup.select(selector):
            length = len(element.get_text(" ", strip=True))
            if length > best_len:
                best, best_len = element, length
        if best_len > 500:  # a specific selector matched real content; stop here
            break
    return best or soup.body or soup


def strip_boilerplate(container: Tag) -> None:
    for selector in DROP_SELECTORS:
        for element in container.select(selector):
            element.decompose()


def flatten_layout_tables(container: Tag) -> None:
    """Unwrap tables used purely for layout (Word-exported single-cell rows).

    The portal wraps whole sections in <table class="MsoTableGrid"> with one
    colspan'd cell per row. Rendering those as tables mangles the text and makes
    the real data tables nested inside them get emitted twice.
    """
    for table in reversed(container.find_all("table")):
        rows = table.find_all("tr")
        if not rows:
            table.unwrap()
            continue
        widest = max(len(row.find_all(["th", "td"])) for row in rows)
        classes = table.get("class") or []
        is_layout = (
            widest <= 1
            or "MsoTableGrid" in classes          # Word-exported wrapper
            or table.find("table") is not None    # wraps the real table
        )
        if not is_layout:
            continue  # a real data table
        for tag in table.find_all(["td", "th", "tr", "tbody", "thead", "tfoot"]):
            if tag.find_parent("table") is table:  # leave nested real tables intact
                tag.unwrap()
        table.unwrap()


def clean(text: str) -> str:
    return re.sub(r"[ \t\xa0]+", " ", text.replace("​", "")).strip()


def is_question(text: str, element: Tag) -> bool:
    """FAQ questions are numbered and fully bold: <p><strong>3. Do I need ...</strong></p>."""
    if not re.match(r"^(Q\.?\s*)?\d+[.)]\s+\S", text):
        return False
    bold = element.find(["strong", "b"])
    return bold is not None and len(clean(bold.get_text(" "))) >= len(text) * 0.8


def render_table(table: Tag) -> str:
    rows: list[str] = []
    for tr in table.find_all("tr"):
        cells = [clean(td.get_text(" ")) for td in tr.find_all(["th", "td"])]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def render(container: Tag) -> str:
    """Flatten the container into markdown-ish text that keeps Q&A and list structure."""
    blocks: list[str] = []
    seen_tables: set[int] = set()

    for element in container.find_all(["h1", "h2", "h3", "h4", "h5", "p", "li", "table"]):
        # Skip nodes nested inside a table we already rendered.
        if element.find_parent("table") is not None:
            continue

        if element.name == "table":
            if id(element) in seen_tables:
                continue
            seen_tables.add(id(element))
            rendered = render_table(element)
            if rendered:
                blocks.append(rendered)
            continue

        # A <p>/<li> can wrap a data table; that table is rendered on its own pass,
        # so exclude its text here instead of emitting the rows twice.
        if element.find("table") is not None:
            text = clean(" ".join(
                node for node in element.strings
                if node.find_parent("table") is None
            ))
        else:
            text = clean(element.get_text(" "))
        if not text:
            continue

        if element.name.startswith("h"):
            level = min(int(element.name[1]) + 1, 6)
            blocks.append(f"{'#' * level} {text}")
        elif element.name == "li":
            # Accordion FAQs render each question as a bare <li> followed by <p> answers.
            if text.endswith("?") and len(text) > 15:
                blocks.append(f"## {text}")
            else:
                blocks.append(f"- {text}")
        elif is_question(text, element):
            blocks.append(f"## {text}")
        else:
            blocks.append(text)

    # Collapse consecutive repeats / restatements (the portal duplicates blocks
    # inside print wrappers and nested markup).
    deduped: list[str] = []
    for block in blocks:
        if deduped and (block == deduped[-1] or block in deduped[-1]):
            continue
        if deduped and deduped[-1] in block:
            deduped[-1] = block
            continue
        deduped.append(block)

    body = "\n\n".join(deduped)
    return re.sub(r"\n{3,}", "\n\n", body).strip()


def page_title(soup: BeautifulSoup, fallback: str) -> str:
    if soup.title and soup.title.string:
        return clean(soup.title.string).split(" | ")[0]
    heading = soup.find("h1")
    return clean(heading.get_text(" ")) if heading else fallback


# --------------------------------------------------------------------------- write


def write_text(source: Source, title: str, body: str, accessed: str, provenance: str) -> Path:
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    path = TEXT_DIR / f"{source.slug}.txt"
    header = (
        f"title: {title}\n"
        f"source_url: {source.url}\n"
        f"source_type: official (Income Tax Department, Government of India)\n"
        f"accessed_on: {accessed}\n"
        f"retrieved_via: {provenance}\n"
        f"note: {source.note}\n"
        f"{'-' * 72}\n\n"
    )
    path.write_text(header + body + "\n", encoding="utf-8")
    return path


def write_sources_md(rows: list[dict]) -> None:
    lines = [
        "# Corpus sources",
        "",
        "Only **official Income Tax Department** pages are indexed. Aggregator sites",
        "(ClearTax, Tax2win, etc.) were used only to sanity-check answers while building",
        "the eval set - they are **not** part of the corpus.",
        "",
        "> **Known limitation:** tax rules change every year (slabs, limits, due dates).",
        "> Every document below is a point-in-time snapshot taken on the access date",
        "> shown. Answers may go stale after the next Budget / AY rollover; re-run",
        "> `python -m src.scrape` and re-ingest to refresh.",
        "",
        "| # | Document | Source URL | Accessed | Words | Status |",
        "|---|---|---|---|---|---|",
    ]
    for i, row in enumerate(rows, 1):
        lines.append(
            f"| {i} | {row['title']} | <{row['url']}> | {row['accessed']} | "
            f"{row['words']} | {row['status']} |"
        )
    lines += [
        "",
        "## Notes",
        "",
        "- `data/raw_html/` holds the cached HTML exactly as fetched; `data/raw_text/`",
        "  holds the cleaned text that is actually ingested. Neither is committed —",
        "  the pages belong to the Income Tax Department, so this table carries the",
        "  URLs and `python -m src.scrape` regenerates both directories.",
        "- `www.incometaxindia.gov.in` sits behind a bot filter that rejects scripted",
        "  requests (HTTP 403). Save that page from the browser as",
        "  `data/raw_html/<slug>.html` and re-run the scraper to parse it locally.",
        "- Each .txt file carries its source URL and access date in a header block, so",
        "  provenance survives into chunking and can be shown as a citation.",
        "",
    ]
    SOURCES_MD.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- driver


def scrape(sources: list[Source] = SOURCES, verbose: bool = True) -> list[dict]:
    accessed = date.today().isoformat()
    rows: list[dict] = []

    for i, source in enumerate(sources):
        if i:
            time.sleep(REQUEST_DELAY_SEC)
        try:
            html, provenance = fetch_html(source)
        except Exception as exc:  # noqa: BLE001 - report and keep going
            status = f"FAILED ({type(exc).__name__}: {exc})"
            if verbose:
                print(f"[fail] {source.slug}: {status}")
            rows.append({"title": source.slug, "url": source.url, "accessed": "-",
                         "words": 0, "status": status})
            continue

        soup = BeautifulSoup(html, "html.parser")
        container = pick_content(soup)
        strip_boilerplate(container)
        flatten_layout_tables(container)
        body = render(container)
        title = page_title(soup, source.slug)
        path = write_text(source, title, body, accessed, provenance)

        words = len(body.split())
        status = "ok" if words > 200 else "ok (thin - check manually)"
        if verbose:
            print(f"[ok]   {source.slug}: {words} words -> {path.relative_to(ROOT)} ({provenance})")
        rows.append({"title": title, "url": source.url, "accessed": accessed,
                     "words": words, "status": status})

    write_sources_md(rows)
    if verbose:
        print(f"\nWrote {SOURCES_MD.relative_to(ROOT)}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="substring filter on the source slug")
    args = parser.parse_args()
    selected = [s for s in SOURCES if not args.only or args.only in s.slug]
    if not selected:
        raise SystemExit(f"no source matches --only {args.only!r}")
    scrape(selected)


if __name__ == "__main__":
    main()
