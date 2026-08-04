"""Generation: turn retrieved chunks into a cited answer.

    python -m src.generate "Can I claim HRA exemption in the new tax regime?"

`answer_question()` returns a dict with the answer *and* its sources, not a bare
string. For a tax assistant that matters: the corpus is a point-in-time snapshot of
rules that change every Budget, so the source URL and the access date captured at
scrape time (storyline.md §7) belong in the answer, not just in the index.

The prompt tells the model to answer only from the supplied context and to say so
when the context is insufficient. Two of the eval questions are deliberately
out-of-corpus, and refusing them is the correct behaviour, not a failure.
"""

from __future__ import annotations

import argparse
import os
from typing import Any

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate

from src.retrieve import RAGRetriever, build_retriever

load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-3.6-flash"

ANSWER_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an assistant answering questions about Indian income tax
returns, using only the context below. The context comes from official Income Tax
Department pages.

Rules:
- Answer only from the context. Do not use outside knowledge.
- If the context does not contain enough information, say so plainly instead of guessing.
- Quote specific figures, section numbers and form names exactly as they appear.
- Be concise.

Context:
{context}

Question: {question}

Answer:""",
)


def extract_text(content: Any) -> str:
    """Pull the answer text out of a LangChain response.

    `response.content` is not always a string. Reasoning-capable Gemini models
    return a list of content blocks - `[{'type': 'text', 'text': ...,
    'extras': {'signature': '<4.8 KB of base64>'}}]`. Storing that raw put ~61 KB
    of signature blobs next to ~4.9 KB of actual answers in the eval output, and
    made it unreadable. Take the text blocks and drop the rest.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)


class GeminiLLM:
    def __init__(self, model_name: str = DEFAULT_GEMINI_MODEL, api_key: str | None = None,
                 temperature: float = 0.1, max_tokens: int = 4096):
        from langchain_google_genai import ChatGoogleGenerativeAI

        self.model_name = model_name
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Google API key must be provided as an argument or in GOOGLE_API_KEY."
            )

        # NOTE: constructing this does NOT validate the model name. A bad model id
        # only surfaces on the first real invoke.
        self.llm = ChatGoogleGenerativeAI(
            google_api_key=self.api_key,
            model=self.model_name,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        print(f"Initialized Gemini LLM with model: {self.model_name}")

    def generate_response(self, query: str, context: str) -> str:
        prompt = ANSWER_PROMPT.format(context=context, question=query)
        response = self.llm.invoke([HumanMessage(content=prompt)])

        meta = getattr(response, "response_metadata", None) or {}
        self.last_finish_reason = str(
            meta.get("finish_reason") or meta.get("stop_reason") or ""
        ).upper()
        self.last_usage = getattr(response, "usage_metadata", None) or {}

        # Always a plain string: see extract_text() for why this is not just
        # `response.content`. max_tokens also has to cover reasoning tokens, so
        # a tight budget truncates the visible answer mid-sentence.
        text = extract_text(response.content)

        # Fail loudly rather than silently storing something unusable. Both of
        # these went unnoticed through a full 23-question run.
        if not isinstance(text, str):
            raise TypeError(f"expected str answer, got {type(text).__name__}")
        if not text.strip():
            raise ValueError(
                "empty answer text - the response carried no text block "
                f"(finish_reason={self.last_finish_reason or 'unknown'})"
            )
        return text


def looks_truncated(text: str, finish_reason: str = "") -> bool:
    """Heuristic: did the answer stop mid-thought?

    `finish_reason` is authoritative when the provider sends one (MAX_TOKENS /
    LENGTH). The text check is the fallback, because a truncated answer reads as
    a complete one to any code that only checks the string is non-empty.
    """
    if finish_reason in {"MAX_TOKENS", "LENGTH"}:
        return True
    stripped = (text or "").rstrip()
    if not stripped:
        return True
    return not stripped.endswith((".", "!", "?", ":", '"', "'", ")", "*", "`", "”"))


# --------------------------------------------------------------------------- rag


def format_context(results: list[tuple[Document, float]]) -> str:
    """Number each passage so the model can attribute facts to a specific chunk."""
    blocks = []
    for i, (doc, score) in enumerate(results, 1):
        title = doc.metadata.get("title", doc.metadata.get("source_file", "unknown"))
        blocks.append(f"[{i}] {title} (similarity {score:.3f})\n{doc.page_content}")
    return "\n\n".join(blocks)


def collect_sources(results: list[tuple[Document, float]]) -> list[dict[str, Any]]:
    sources = []
    for doc, score in results:
        sources.append({
            "title": doc.metadata.get("title"),
            "source_url": doc.metadata.get("source_url"),
            "accessed_on": doc.metadata.get("accessed_on"),
            "source_file": doc.metadata.get("source_file"),
            "similarity": round(float(score), 3),
        })
    return sources


def answer_question(
    query: str,
    retriever: RAGRetriever,
    llm: GeminiLLM,
    top_k: int = 3,
    similarity_threshold: float = 0.0,
) -> dict[str, Any]:
    """Retrieve, answer, and return the answer with the sources it was based on."""
    results = retriever.retrieve(query, top_k=top_k, similarity_threshold=similarity_threshold)

    if not results:
        return {"answer": "No relevant context found to answer the question.",
                "sources": [], "retrieved": []}

    answer = llm.generate_response(query=query, context=format_context(results))
    finish_reason = getattr(llm, "last_finish_reason", "")
    return {
        "answer": answer,
        "sources": collect_sources(results),
        "retrieved": results,
        "finish_reason": finish_reason,
        "truncated": looks_truncated(answer, finish_reason),
    }


def print_answer(result: dict[str, Any], query: str) -> None:
    print("=" * 70)
    print("Q:", query)
    print("=" * 70)
    print(result["answer"])
    if result["sources"]:
        print("\nSources")
        seen = set()
        for s in result["sources"]:
            key = (s["source_url"], s["accessed_on"])
            if key in seen:
                continue
            seen.add(key)
            print(f"  - {s['title']}")
            print(f"    {s['source_url']}  (accessed {s['accessed_on']})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--model", default=DEFAULT_GEMINI_MODEL)
    args = parser.parse_args()

    retriever = build_retriever()
    llm = GeminiLLM(model_name=args.model)
    print_answer(answer_question(args.query, retriever, llm, top_k=args.top_k), args.query)


if __name__ == "__main__":
    main()
