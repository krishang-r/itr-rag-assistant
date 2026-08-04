"""Phase 4: score the baseline against eval/eval_questions.json.

Two metrics, deliberately kept separate because they fail for different reasons:

  Retrieval accuracy - did the correct source chunk appear in the top-k?
      Scored automatically from `source_doc` / `source_section` in the eval set.
      No LLM calls, no API key, free and repeatable.

  Answer accuracy   - is the generated answer actually correct?
      Requires generation. `--answers` calls Gemini once per question and writes
      the answer next to the expected summary for MANUAL scoring. It does not
      auto-grade: with 23 questions, a model grading a model adds a second
      unvalidated system between you and the truth.

    python -m src.evaluate                      # retrieval only (free)
    python -m src.evaluate --top-k 5
    python -m src.evaluate --answers --list-sets   # show the split, call nothing
    python -m src.evaluate --answers --set 1        # spend only key 1
    python -m src.evaluate --answers                # all sets, one key each

Free-tier quota is the constraint on the answer half, so the questions are split
into sets and each set is answered with its own API key (GOOGLE_API_KEY_1,
GOOGLE_API_KEY_2, ... in .env - see .env.example).

Three properties make an exhausted quota cheap rather than fatal:

* **Deterministic sets.** Set N is always the same questions, so resuming never
  re-asks a question that was already paid for.
* **Save after every question.** Results go to eval/baseline_answers.json as they
  arrive; a 429 on question 7 keeps questions 1-6.
* **Resume by default.** A re-run skips ids already present (--overwrite to force),
  and if a key dies mid-set the run rotates to the next available key.

Run one set per day with `--set N` if the free tier is tight.

Outputs eval/baseline_retrieval.{md,csv}, and eval/baseline_answers.{json,md} when
--answers is used.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.ingest import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from src.retrieve import build_retriever

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval"
QUESTIONS = EVAL_DIR / "eval_questions.json"
ANSWERS_JSON = EVAL_DIR / "baseline_answers.json"


def load_questions() -> list[dict[str, Any]]:
    return json.loads(QUESTIONS.read_text(encoding="utf-8"))


# ------------------------------------------------------------------- api keys

def discover_api_keys() -> list[tuple[str, str]]:
    """Find every Google API key in the environment, as (env_var_name, value).

    Looks for GOOGLE_API_KEY_1, GOOGLE_API_KEY_2, ... in numeric order, then falls
    back to a bare GOOGLE_API_KEY. Names are returned so logs can say *which* key
    was used without ever printing the secret.
    """
    numbered: list[tuple[int, str, str]] = []
    for name, value in os.environ.items():
        match = re.fullmatch(r"GOOGLE_API_KEY_(\d+)", name)
        if match and value.strip():
            numbered.append((int(match.group(1)), name, value.strip()))
    numbered.sort()

    keys = [(name, value) for _, name, value in numbered]
    if not keys:
        solo = os.getenv("GOOGLE_API_KEY", "").strip()
        if solo:
            keys = [("GOOGLE_API_KEY", solo)]
    return keys


def assign_sets(questions: list[dict[str, Any]], n_sets: int) -> list[list[dict[str, Any]]]:
    """Split questions into n contiguous, deterministic sets.

    Deterministic matters: a set has to mean the same questions on every run, or
    resuming after an exhausted key would re-ask questions already paid for.
    """
    n_sets = max(1, n_sets)
    total = len(questions)
    base, extra = divmod(total, n_sets)
    sets, start = [], 0
    for i in range(n_sets):
        size = base + (1 if i < extra else 0)
        sets.append(questions[start:start + size])
        start += size
    return sets


def is_quota_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(s in text for s in
               ("429", "quota", "resource_exhausted", "resourceexhausted", "rate limit"))


# ------------------------------------------------------------------ section match


def _normalise(text: str) -> str:
    """Lowercase, strip punctuation and collapse whitespace, for loose comparison."""
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()


def _section_key(source_section: str) -> str:
    """'Q1. What are the types...' -> 'what are the types...' (drop the number prefix)."""
    stripped = re.sub(r"^\s*Q?\s*\d+\s*[.)]?\s*", "", source_section)
    return re.sub(r"\s+", " ", _normalise(stripped))


def section_hit(chunk_text: str, source_section: str) -> bool:
    """True if the chunk looks like it contains the expected section heading.

    Chunking splits headings away from their bodies, so this is a proxy: it asks
    whether a distinctive run of the section title survives inside the chunk.
    """
    key = _section_key(source_section)
    if not key:
        return False
    haystack = re.sub(r"\s+", " ", _normalise(chunk_text))
    if key in haystack:
        return True
    # Fall back to a distinctive window of the title, since a chunk boundary may
    # have cut the heading in half.
    words = key.split()
    if len(words) >= 6:
        for start in (0, len(words) // 2):
            window = " ".join(words[start:start + 6])
            if window and window in haystack:
                return True
    return False


# ---------------------------------------------------------------------- scoring


def evaluate_retrieval(retriever, questions: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for q in questions:
        results = retriever.retrieve(q["question"], top_k=top_k)
        retrieved_files = [doc.metadata.get("source_file") for doc, _ in results]
        top_score = round(results[0][1], 3) if results else 0.0

        if q.get("answerable", True):
            doc_hit = q["source_doc"] in retrieved_files
            sec_hit = any(section_hit(doc.page_content, q["source_section"]) for doc, _ in results)
            rank = (retrieved_files.index(q["source_doc"]) + 1) if doc_hit else None
        else:
            # Out-of-corpus: there is no correct document. What matters is whether
            # the top match is weak enough that the generator should refuse.
            doc_hit = None
            sec_hit = None
            rank = None

        rows.append({
            "id": q["id"],
            "question_type": q["question_type"],
            "answerable": q.get("answerable", True),
            "expected_doc": q["source_doc"],
            "expected_section": q["source_section"],
            "doc_hit": doc_hit,
            "section_hit": sec_hit,
            "doc_rank": rank,
            "top_score": top_score,
            "retrieved": retrieved_files,
            "question": q["question"],
        })
    return rows


def summarise(rows: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    answerable = [r for r in rows if r["answerable"]]
    doc_hits = sum(1 for r in answerable if r["doc_hit"])
    sec_hits = sum(1 for r in answerable if r["section_hit"])
    rank1 = sum(1 for r in answerable if r["doc_rank"] == 1)
    return {
        "top_k": top_k,
        "answerable": len(answerable),
        "doc_hits": doc_hits,
        "doc_pct": round(100 * doc_hits / len(answerable), 1) if answerable else 0.0,
        "section_hits": sec_hits,
        "section_pct": round(100 * sec_hits / len(answerable), 1) if answerable else 0.0,
        "rank1": rank1,
        "out_of_corpus": [r for r in rows if not r["answerable"]],
    }


# ----------------------------------------------------------------------- output


def write_retrieval_report(rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = EVAL_DIR / "baseline_retrieval.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["id", "question_type", "answerable", "expected_doc", "doc_hit",
                        "section_hit", "doc_rank", "top_score", "retrieved", "question"],
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "retrieved": " | ".join(str(f) for f in row["retrieved"])})

    def mark(value: Any) -> str:
        if value is None:
            return "n/a"
        return "yes" if value else "**NO**"

    lines = [
        f"# Baseline retrieval (top-{summary['top_k']})",
        "",
        "Automatically scored from `eval/eval_questions.json`. No LLM involved.",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Answerable questions | {summary['answerable']} |",
        f"| Correct **document** in top-{summary['top_k']} | "
        f"{summary['doc_hits']}/{summary['answerable']} ({summary['doc_pct']}%) |",
        f"| Correct **section** in top-{summary['top_k']} | "
        f"{summary['section_hits']}/{summary['answerable']} ({summary['section_pct']}%) |",
        f"| Correct document ranked #1 | {summary['rank1']}/{summary['answerable']} |",
        "",
        "`section_hit` is the stricter metric: the right *file* being retrieved means",
        "little when a file holds 30 unrelated FAQs.",
        "",
        "**Known limitation of `section_hit`:** it matches the eval set's `source_section`",
        "text against the chunk. Where `source_section` quotes a real heading (the FAQ",
        "files) that works. Where it *describes* a location instead - e.g. \"Tax deductions",
        "specified under Chapter VIA - Section 80C, 80CCC, 80CCD(1)\" - there is no such",
        "string in the document and the check reports a miss even when retrieval succeeded.",
        "So treat `section_hit` as a lower bound, and read the misses individually before",
        "concluding anything.",
        "",
        "| id | type | expected doc | doc hit | section hit | rank | top score | retrieved (top-k) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        retrieved = ", ".join(str(f).replace(".txt", "") for f in r["retrieved"])
        lines.append(
            f"| {r['id']} | {r['question_type']} | {str(r['expected_doc']).replace('.txt','')} | "
            f"{mark(r['doc_hit'])} | {mark(r['section_hit'])} | {r['doc_rank'] or '-'} | "
            f"{r['top_score']} | {retrieved} |"
        )

    if summary["out_of_corpus"]:
        lines += [
            "",
            "## Out-of-corpus questions",
            "",
            "These have no correct document. The number to watch is the top similarity:",
            "a high score means the retriever is confidently offering irrelevant context,",
            "which is what pushes a generator into answering when it should refuse.",
            "",
            "| id | top score | retrieved |",
            "|---|---|---|",
        ]
        for r in summary["out_of_corpus"]:
            retrieved = ", ".join(str(f).replace(".txt", "") for f in r["retrieved"])
            lines.append(f"| {r['id']} | {r['top_score']} | {retrieved} |")

    (EVAL_DIR / "baseline_retrieval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {csv_path.relative_to(ROOT)} and baseline_retrieval.md")


def load_existing_answers() -> dict[str, dict[str, Any]]:
    """Answers already generated, keyed by question id, so a rerun can resume."""
    if ANSWERS_JSON.exists():
        try:
            return {r["id"]: r for r in json.loads(ANSWERS_JSON.read_text(encoding="utf-8"))}
        except Exception:
            return {}
    return {}


def save_answers(records: dict[str, dict[str, Any]]) -> None:
    """Written after every question: a quota error must not discard finished work."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records.values(), key=lambda r: r["id"])
    ANSWERS_JSON.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")


def generate_answers(
    retriever,
    questions: list[dict[str, Any]],
    top_k: int,
    keys: list[tuple[str, str]],
    n_sets: int,
    only_set: int | None,
    model_name: str | None,
    overwrite: bool,
) -> dict[str, dict[str, Any]]:
    """Answer each set with its own API key, saving after every question."""
    from src.generate import GeminiLLM, answer_question

    sets = assign_sets(questions, n_sets)
    records = {} if overwrite else load_existing_answers()

    print(f"\n{len(questions)} questions -> {len(sets)} sets, {len(keys)} key(s) available")
    for i, subset in enumerate(sets, 1):
        key_name = keys[(i - 1) % len(keys)][0]
        ids = f"{subset[0]['id']}-{subset[-1]['id']}" if subset else "(empty)"
        marker = "  <-- running" if only_set in (None, i) else "  (skipped)"
        print(f"  set {i}: {len(subset):2d} questions [{ids}]  key={key_name}{marker}")

    for set_index, subset in enumerate(sets, 1):
        if only_set is not None and set_index != only_set:
            continue
        if not subset:
            continue

        # Each set gets its own key so one exhausted quota costs one set, not the run.
        start = (set_index - 1) % len(keys)
        rotation = [keys[(start + offset) % len(keys)] for offset in range(len(keys))]
        key_pos = 0
        key_name, key_value = rotation[key_pos]

        kwargs = {"api_key": key_value}
        if model_name:
            kwargs["model_name"] = model_name
        print(f"\n=== set {set_index}/{len(sets)} using {key_name} ===")
        llm = GeminiLLM(**kwargs)

        for question in subset:
            qid = question["id"]
            if qid in records and not overwrite:
                print(f"  {qid}: already answered, skipping")
                continue

            while True:
                try:
                    result = answer_question(question["question"], retriever, llm, top_k=top_k)
                    break
                except Exception as exc:
                    if is_quota_error(exc) and key_pos + 1 < len(rotation):
                        key_pos += 1
                        key_name, key_value = rotation[key_pos]
                        print(f"  {qid}: quota hit, rotating to {key_name}")
                        kwargs["api_key"] = key_value
                        llm = GeminiLLM(**kwargs)
                        continue
                    print(f"  {qid}: FAILED ({type(exc).__name__}: {exc})")
                    result = None
                    break

            if result is None:
                # Stop this set rather than burning the remaining keys on a
                # failure that is probably not transient.
                print(f"  stopping set {set_index}; {len(records)} answers saved so far")
                break

            records[qid] = {
                "id": qid,
                "set": set_index,
                "api_key_env": key_name,
                "question_type": question["question_type"],
                "question": question["question"],
                "expected": question.get("expected_answer_summary")
                            or "(out of corpus - the correct behaviour is to refuse)",
                "answerable": question.get("answerable", True),
                "generated": result["answer"],
                "sources": ", ".join(sorted({str(s["source_file"]) for s in result["sources"]})),
                "finish_reason": result.get("finish_reason", ""),
                "truncated": bool(result.get("truncated")),
                "score": "",  # filled in manually: correct / partial / wrong
            }
            save_answers(records)
            flag = "  *** TRUNCATED - re-run with a larger --max-tokens ***" if result.get(
                "truncated") else ""
            print(f"  {qid}: done ({len(result['sources'])} sources){flag}")

    return records


def write_answer_report(records: list[dict[str, Any]]) -> None:
    lines = [
        "# Baseline answers (for manual scoring)",
        "",
        "Score each row yourself: **correct / partial / wrong**. Deliberately not",
        "auto-graded - with 23 questions, a model grading a model puts a second",
        "unvalidated system between you and the truth.",
        "",
        "Record scores in `eval/baseline_answers.json` (the `score` field) so they",
        "survive regeneration of this file.",
        "",
    ]
    scored = [r for r in records if r.get("score")]
    if scored:
        from collections import Counter
        tally = Counter(r["score"] for r in scored)
        total = len(scored)
        lines += [
            f"## Score: {tally.get('correct', 0)}/{total} correct, "
            f"{tally.get('partial', 0)} partial, {tally.get('wrong', 0)} wrong",
            "",
            "| verdict | ids |",
            "|---|---|",
        ]
        for verdict in ("correct", "partial", "wrong"):
            ids = ", ".join(r["id"] for r in scored if r["score"] == verdict)
            lines.append(f"| {verdict} | {ids or '-'} |")
        lines.append("")

    by_set: dict[Any, list[dict[str, Any]]] = {}
    for rec in records:
        by_set.setdefault(rec.get("set", "-"), []).append(rec)

    for set_index in sorted(by_set, key=str):
        group = by_set[set_index]
        key_name = group[0].get("api_key_env", "?")
        lines += [f"## Set {set_index}  ({len(group)} questions, key `{key_name}`)", ""]
        for rec in group:
            expected_note = "" if rec.get("answerable", True) else "  _(should refuse)_"
            lines += [
                f"### {rec['id']} ({rec['question_type']}){expected_note}",
                "",
                f"**Q:** {rec['question']}",
                "",
                f"**Expected:** {rec['expected']}",
                "",
                f"**Generated:** {rec['generated']}",
                "",
                f"**Sources:** {rec['sources'] or '(none)'}",
                "",
                f"**Score:** `{rec.get('score') or '[ ] correct  [ ] partial  [ ] wrong'}`"
                + (f" — {rec['score_note']}" if rec.get("score_note") else ""),
                "",
                "---",
                "",
            ]
    (EVAL_DIR / "baseline_answers.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote eval/baseline_answers.md ({len(records)} questions) - score it manually")


# ----------------------------------------------------------------------- driver


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--answers", action="store_true",
                        help="also generate answers (makes one API call per question)")
    parser.add_argument("--sets", type=int, default=None,
                        help="how many question sets to split into (default: one per API key)")
    parser.add_argument("--set", type=int, default=None, dest="only_set",
                        help="run only this set number, so each key is spent separately")
    parser.add_argument("--model", default=None, help="override the Gemini model id")
    parser.add_argument("--overwrite", action="store_true",
                        help="re-answer questions already in eval/baseline_answers.json")
    parser.add_argument("--list-sets", action="store_true",
                        help="show the question/key split and exit without calling the API")
    args = parser.parse_args()

    if args.list_sets:
        questions = load_questions()
        keys = discover_api_keys()
        n_sets = args.sets or max(1, len(keys))
        print(f"{len(questions)} questions, {len(keys)} key(s) found: "
              f"{', '.join(name for name, _ in keys) or '(none)'}")
        for i, subset in enumerate(assign_sets(questions, n_sets), 1):
            key_name = keys[(i - 1) % len(keys)][0] if keys else "(no key)"
            ids = ", ".join(q["id"] for q in subset)
            print(f"  set {i}: key={key_name:18s} {len(subset):2d} questions: {ids}")
        return

    questions = load_questions()
    retriever = build_retriever(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)

    rows = evaluate_retrieval(retriever, questions, args.top_k)
    summary = summarise(rows, args.top_k)
    write_retrieval_report(rows, summary)

    print(f"\nRetrieval baseline (top-{args.top_k}) over {summary['answerable']} answerable questions")
    print(f"  correct document : {summary['doc_hits']}/{summary['answerable']} ({summary['doc_pct']}%)")
    print(f"  correct section  : {summary['section_hits']}/{summary['answerable']} ({summary['section_pct']}%)")
    print(f"  document at #1   : {summary['rank1']}/{summary['answerable']}")
    misses = [r["id"] for r in rows if r["answerable"] and not r["section_hit"]]
    if misses:
        print(f"  section misses   : {', '.join(misses)}")

    if args.answers:
        keys = discover_api_keys()
        if not keys:
            raise SystemExit(
                "No API keys found. Put GOOGLE_API_KEY_1, GOOGLE_API_KEY_2, ... in .env "
                "(or a single GOOGLE_API_KEY). See .env.example."
            )

        records = generate_answers(
            retriever=retriever,
            questions=questions,
            top_k=args.top_k,
            keys=keys,
            n_sets=args.sets or len(keys),
            only_set=args.only_set,
            model_name=args.model,
            overwrite=args.overwrite,
        )
        write_answer_report(sorted(records.values(), key=lambda r: r["id"]))

        truncated = [r["id"] for r in records.values() if r.get("truncated")]
        if truncated:
            print(f"\n*** {len(truncated)} answer(s) look truncated: {', '.join(sorted(truncated))}")
            print("    Re-run those with --overwrite and a larger budget; a truncated answer")
            print("    scores as 'wrong' and is indistinguishable from a real failure.")

        done, total = len(records), len(questions)
        print(f"\n{done}/{total} questions answered.")
        if done < total:
            missing = sorted(set(q["id"] for q in questions) - set(records))
            print(f"Remaining: {', '.join(missing)}")
            print("Re-run with --set N to continue; finished answers are kept.")


if __name__ == "__main__":
    main()
