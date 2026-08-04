"""Streamlit front end for the ITR RAG assistant.

    streamlit run app.py

Three things this UI insists on showing, because Phase 4 (storyline.md §11) showed
each one is where the system actually fails:

* **The access date.** Every document is a point-in-time snapshot of rules that
  change with each Budget. An answer without its capture date looks equally
  authoritative whether it is current or a year stale.
* **The retrieval scores.** The worst failure found was a confident "the context
  does not contain that" for a question the corpus *does* answer - the passage was
  simply ranked 9th. Showing what was retrieved, and how well it scored, turns a
  silent failure into a visible one.
* **Which regime a figure belongs to.** Two of the graded answers were incomplete
  in the same way: a deduction stated without saying it is old-regime only, while
  the new regime is the default.
"""

from __future__ import annotations

import streamlit as st

from src.evaluate import discover_api_keys
from src.generate import DEFAULT_GEMINI_MODEL
from src.ingest import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, DEFAULT_MODEL

st.set_page_config(page_title="ITR Assistant", page_icon="🧾", layout="wide")

# A top similarity below this means nothing in the corpus really matched, and the
# answer is likely to be a refusal (or, worse, a confident answer off weak context).
WEAK_MATCH = 0.45

EXAMPLES = [
    "Can I claim HRA exemption under the new tax regime?",
    "Which types of income disqualify me from using ITR-1?",
    "I filed Form 10-IEA by mistake. Can I withdraw it?",
    "What are the income tax slab rates for AY 2026-27 under the new regime?",
]


# --------------------------------------------------------------------- resources


@st.cache_resource(show_spinner="Loading embedding model and vector store…")
def get_retriever(chunk_size: int, chunk_overlap: int):
    from src.retrieve import build_retriever

    return build_retriever(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


@st.cache_resource(show_spinner="Connecting to Gemini…")
def get_llm(model_name: str, key_name: str):
    from src.generate import GeminiLLM

    keys = dict(discover_api_keys())
    return GeminiLLM(model_name=model_name, api_key=keys[key_name])


# ------------------------------------------------------------------------ sidebar

st.sidebar.title("🧾 ITR Assistant")
st.sidebar.caption("Retrieval-augmented answers from official Income Tax Department pages.")

keys = discover_api_keys()
key_names = [name for name, _ in keys]

if not key_names:
    st.sidebar.error("No API key found.")
    st.sidebar.markdown(
        "Add `GOOGLE_API_KEY_1` (or `GOOGLE_API_KEY`) to `.env` "
        "in the project root or in `src/`."
    )

model_name = st.sidebar.text_input("Gemini model", value=DEFAULT_GEMINI_MODEL)
key_name = st.sidebar.selectbox("API key", key_names) if key_names else None

st.sidebar.subheader("Retrieval")
top_k = st.sidebar.slider("Passages to retrieve (top-k)", 1, 10, 3)
threshold = st.sidebar.slider("Minimum similarity", 0.0, 1.0, 0.0, 0.05)

with st.sidebar.expander("Index settings"):
    chunk_size = st.number_input("Chunk size (characters)", 100, 4000, DEFAULT_CHUNK_SIZE, 50)
    chunk_overlap = st.number_input("Chunk overlap", 0, 1000, DEFAULT_CHUNK_OVERLAP, 10)
    st.caption(
        f"Embedding model: `{DEFAULT_MODEL}`. These must match an index built by "
        "`python -m src.ingest`; the collection name is derived from them."
    )

st.sidebar.divider()
st.sidebar.caption(
    "Not tax advice. Answers come only from the indexed pages and may be out of date — "
    "check the access date shown with each source."
)


# --------------------------------------------------------------------------- main

st.title("Income Tax Return Assistant")

try:
    retriever = get_retriever(int(chunk_size), int(chunk_overlap))
except Exception as exc:
    st.error(f"Could not open the vector store: {exc}")
    st.code("python -m src.ingest --reset", language="bash")
    st.stop()

count = retriever.vectorstore.collection.count()
st.caption(
    f"Collection `{retriever.vectorstore.collection_name}` — {count} chunks indexed."
)

if "question" not in st.session_state:
    st.session_state.question = ""

st.write("**Try one of these:**")
columns = st.columns(len(EXAMPLES))
for column, example in zip(columns, EXAMPLES):
    if column.button(example, use_container_width=True):
        st.session_state.question = example

question = st.text_input(
    "Your question",
    value=st.session_state.question,
    placeholder="e.g. Do I get the standard deduction in the new regime?",
)

ask = st.button("Ask", type="primary", disabled=not question or not key_names)

if ask and question:
    with st.spinner("Retrieving…"):
        results = retriever.retrieve(question, top_k=top_k, similarity_threshold=threshold)

    if not results:
        st.warning(
            "Nothing in the corpus passed the similarity threshold, so no answer was "
            "generated. Lower the threshold in the sidebar, or rephrase the question."
        )
        st.stop()

    top_score = results[0][1]
    if top_score < WEAK_MATCH:
        st.warning(
            f"Weak match (best similarity {top_score:.2f}). The corpus may not cover this "
            "question — treat the answer with suspicion and read the passages below."
        )

    try:
        llm = get_llm(model_name, key_name)
        with st.spinner("Generating…"):
            from src.generate import answer_question

            result = answer_question(question, retriever, llm, top_k=top_k,
                                     similarity_threshold=threshold)
    except Exception as exc:
        st.error(f"Generation failed: {exc}")
        st.info(
            "If this is a model-name or quota error, try another model or key in the "
            "sidebar. The retrieved passages below are unaffected."
        )
        result = None

    if result:
        st.subheader("Answer")
        st.markdown(result["answer"])

        if result.get("truncated"):
            st.warning(
                "This answer looks truncated — the token budget also has to cover the "
                "model's reasoning. Raise `max_tokens` in `src/generate.py`."
            )

        # Provenance: the point of carrying the header into metadata since ingest.
        st.subheader("Sources")
        seen = set()
        for source in result["sources"]:
            key = (source["source_url"], source["accessed_on"])
            if key in seen:
                continue
            seen.add(key)
            st.markdown(
                f"- **{source['title']}** — [{source['source_url']}]({source['source_url']})  \n"
                f"  captured **{source['accessed_on']}**"
            )
        st.caption(
            "Tax rules change with each Budget. If the capture date above is older than "
            "the latest Budget, re-run `python -m src.scrape` and re-ingest."
        )

    # Always shown, answer or not: this is what makes a bad retrieval visible.
    st.subheader("Retrieved passages")
    st.caption(
        "What the model was actually given. If the answer looks wrong, the cause is "
        "usually here — the right passage never made the top-k."
    )
    for rank, (doc, score) in enumerate(results, 1):
        title = doc.metadata.get("title", doc.metadata.get("source_file", "unknown"))
        with st.expander(f"[{rank}] {title} — similarity {score:.3f}"):
            st.text(doc.page_content)
            st.caption(
                f"{doc.metadata.get('source_file')} · captured "
                f"{doc.metadata.get('accessed_on')}"
            )
