"""Streamlit frontend for the MinerU paper RAG assistant."""

from __future__ import annotations

import streamlit as st

from src.compare import compare_papers, is_comparison_question
from src.index_builder import build_index
from src.qa import answer_question
from src.retriever import PaperRetriever
from src.utils import DATA_DIR, VECTORSTORE_DIR, truncate_text


st.set_page_config(page_title="Paper RAG Assistant", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner=False)
def get_retriever() -> PaperRetriever:
    return PaperRetriever(VECTORSTORE_DIR)


def display_evidence(evidence: list[dict]) -> None:
    st.subheader("Evidence Passages")
    for idx, item in enumerate(evidence, start=1):
        title = item.get("paper_title", "Unknown paper")
        section = item.get("section_title", "Unknown section")
        score = item.get("score", 0.0)
        with st.expander(f"E{idx} | {title} | {section} | score {score:.3f}"):
            st.caption(item.get("source_file", ""))
            st.write(truncate_text(item.get("text", ""), 1_800))


def display_sources(sources: list[dict]) -> None:
    st.subheader("Source Papers")
    for source in sources:
        st.markdown(f"- **{source['paper_title']}**  \n  `{source['source_file']}`")


def display_sufficiency(sufficiency: dict) -> None:
    if sufficiency.get("is_sufficient"):
        st.success(f"Evidence looks sufficient. Top retrieval score: {sufficiency.get('top_score', 0):.3f}")
    else:
        st.warning(sufficiency.get("warning", "Evidence may be insufficient."))


st.title("Paper RAG Assistant")
st.caption("Evidence-grounded QA and comparison over MinerU-extracted research papers.")

with st.sidebar:
    st.header("Index")
    st.write(f"MinerU input: `{DATA_DIR}`")
    st.write(f"Vectorstore: `{VECTORSTORE_DIR}`")
    if st.button("Rebuild FAISS index"):
        with st.spinner("Building index from MinerU files..."):
            try:
                index_path, metadata_path = build_index()
                get_retriever.clear()
                st.success(f"Saved index to {index_path.name} and metadata to {metadata_path.name}.")
            except Exception as exc:
                st.error(f"Index build failed: {exc}")

    st.header("Retrieval")
    top_k = st.slider("Top-k evidence passages", min_value=3, max_value=15, value=6)
    mode = st.radio("Mode", ["QA", "Compare", "Auto"], index=0)

question = st.text_area(
    "Question",
    placeholder="Example: How do the papers compare on retrieval quality and hallucination reduction?",
    height=110,
)

run = st.button("Run", type="primary", disabled=not question.strip())

if run:
    try:
        retriever = get_retriever()
        selected_mode = "Compare" if mode == "Auto" and is_comparison_question(question) else mode

        if selected_mode == "Compare":
            with st.spinner("Retrieving cross-paper evidence and comparing..."):
                result = compare_papers(question, retriever=retriever, top_k=max(top_k, 8))
            st.subheader("Comparison Summary")
            st.write(result["comparison_summary"])
            display_sufficiency(result["sufficiency"])

            st.subheader("Agreement / Conflict Analysis")
            analysis = result["agreement_conflict"]
            st.markdown("**Agreement signals**")
            for item in analysis["agreement_points"]:
                st.markdown(f"- {item}")
            st.markdown("**Conflict signals**")
            for item in analysis["conflict_points"]:
                st.markdown(f"- {item}")

            display_sources(result["involved_papers"])
            display_evidence(result["evidence"])
        else:
            with st.spinner("Retrieving evidence and answering..."):
                result = answer_question(question, retriever=retriever, top_k=top_k)
            st.subheader("Answer")
            st.write(result["answer"])
            display_sufficiency(result["sufficiency"])
            display_sources(result["source_papers"])
            display_evidence(result["evidence"])
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("Add MinerU .json/.md files to data/mineru, then click 'Rebuild FAISS index'.")
    except Exception as exc:
        st.error(f"Request failed: {exc}")
