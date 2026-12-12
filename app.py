"""Streamlit application for Intelligent AI Dataset Assistant – Advanced RAG Chatbot."""

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import (
    AVAILABLE_GROQ_MODELS,
    DATA_DIR,
    GROQ_API_KEY,
    MIN_SEMANTIC_SIMILARITY,
    REFUSAL_MESSAGE,
    TOP_K_INITIAL,
    TOP_K_RERANK,
)
from embeddings.embedder import EmbeddingEngine
from evaluation.ragas_eval import DEFAULT_BENCHMARK_CASES, RagasEvaluator
from generation.llm_client import GroundedRAGGenerator
from ingestion.chunker import DocumentChunker
from ingestion.loader import DatasetLoader, IngestionStats
from retrieval.retriever import HybridRerankRetriever
from utils.validators import sanitize_filename, validate_uploaded_file
from vectorstore.faiss_store import FAISSVectorStore

# ---------------------------------------------------------------------------
# Page Config & Custom Dark AI Dashboard Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Intelligent AI Dataset Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Global Dark Canvas */
    .stApp {
        background: radial-gradient(circle at top right, #161E35 0%, #0B0F19 55%);
        color: #F8FAFC;
    }
    section[data-testid="stSidebar"] {
        background-color: #0F1523;
        border-right: 1px solid #1E293B;
    }

    /* Hero Header Card */
    .hero-banner {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.16), rgba(56, 189, 248, 0.08));
        border: 1px solid rgba(99, 102, 241, 0.35);
        border-radius: 16px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0;
        background: linear-gradient(90deg, #F8FAFC, #93C5FD);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        color: #94A3B8;
        font-size: 0.92rem;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }

    /* Metric & Glass Cards */
    .metric-card {
        background: rgba(17, 24, 39, 0.85);
        border: 1px solid #1E293B;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        transition: border-color 0.2s ease;
    }
    .metric-card:hover {
        border-color: #4F46E5;
    }
    .metric-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.25rem;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .metric-sub {
        font-size: 0.78rem;
        color: #38BDF8;
        margin-top: 0.15rem;
    }

    /* Badges */
    .badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
    .badge-high { background: rgba(16, 185, 129, 0.16); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.35); }
    .badge-med  { background: rgba(245, 158, 11, 0.16); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.35); }
    .badge-low  { background: rgba(244, 63, 94, 0.16);  color: #FB7185; border: 1px solid rgba(244, 63, 94, 0.35); }
    .badge-info { background: rgba(56, 189, 248, 0.14); color: #38BDF8; border: 1px solid rgba(56, 189, 248, 0.3); }

    /* Source Chunk Box */
    .source-card {
        background: #111827;
        border: 1px solid #1E293B;
        border-left: 3px solid #6366F1;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
        font-size: 0.88rem;
    }
    .source-meta {
        color: #93C5FD;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.4rem;
    }

    /* Refusal Callout */
    .refusal-box {
        background: rgba(244, 63, 94, 0.08);
        border: 1px solid rgba(244, 63, 94, 0.35);
        border-radius: 12px;
        padding: 0.8rem 1rem;
        color: #FDA4AF;
        font-weight: 500;
    }

    /* Animated Loading Indicator */
    .thinking-indicator {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        padding: 0.65rem 1rem;
        background: rgba(99, 102, 241, 0.1);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 12px;
        color: #C7D2FE;
        font-size: 0.9rem;
    }
    .pulse-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: #38BDF8;
        animation: pulseGlow 1.1s infinite ease-in-out;
    }
    @keyframes pulseGlow {
        0%, 100% { transform: scale(0.85); opacity: 0.45; }
        50% { transform: scale(1.25); opacity: 1; }
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Heavy Models & State Initialization
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embedder() -> EmbeddingEngine:
    return EmbeddingEngine()


@st.cache_resource(show_spinner=False)
def get_retriever(_vector_store: FAISSVectorStore) -> HybridRerankRetriever:
    return HybridRerankRetriever(vector_store=_vector_store, use_reranker=True)


def init_session_state() -> None:
    if "vector_store" not in st.session_state:
        embedder = get_embedder()
        store = FAISSVectorStore(embedder=embedder)
        store.load()  # Restore persisted index if available
        st.session_state.vector_store = store

    if "ingestion_stats" not in st.session_state:
        st.session_state.ingestion_stats = []  # List[IngestionStats]
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "query_logs" not in st.session_state:
        st.session_state.query_logs = []
    if "eval_summary" not in st.session_state:
        st.session_state.eval_summary = None
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "custom_api_key" not in st.session_state:
        st.session_state.custom_api_key = ""


init_session_state()


def get_active_api_key() -> str:
    custom_key = (st.session_state.custom_api_key or "").strip()
    if custom_key and custom_key.lower() not in {
        "your_groq_api_key_here",
        "gsk_your_actual_key_here",
    }:
        return custom_key
    return GROQ_API_KEY


def ingest_paths(paths: List[Path]) -> List[IngestionStats]:
    loader = DatasetLoader()
    chunker = DocumentChunker()
    store: FAISSVectorStore = st.session_state.vector_store
    stats_list: List[IngestionStats] = []

    for path in paths:
        docs, stats = loader.load_file(path)
        chunks = chunker.chunk_documents(docs)
        # Replace existing dataset with same filename cleanly
        if stats.filename in store.datasets:
            store.remove_dataset(stats.filename)
        store.add_documents(chunks)
        stats_list.append(stats)

    store.save()
    st.session_state.ingestion_stats.extend(stats_list)
    return stats_list


def render_confidence_badge(score: float, refused: bool) -> str:
    if refused:
        return '<span class="badge badge-low">Grounded Refusal (No Match)</span>'
    if score >= 0.70:
        return f'<span class="badge badge-high">High Confidence ({score:.0%})</span>'
    if score >= 0.40:
        return f'<span class="badge badge-med">Medium Confidence ({score:.0%})</span>'
    return f'<span class="badge badge-low">Low Confidence ({score:.0%})</span>'


def render_metric_card(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar Navigation, Upload, Dataset Management & Settings
# ---------------------------------------------------------------------------
store: FAISSVectorStore = st.session_state.vector_store

with st.sidebar:
    st.markdown("### 🧠 AI Dataset Assistant")
    st.caption("Advanced RAG • FAISS + Cross-Encoder + Groq")

    page = st.radio(
        "Navigation",
        [
            "💬 AI Chat",
            "📊 Analytics Dashboard",
            "🧪 Ragas Evaluation",
            "📁 Dataset Explorer",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("#### 📤 Upload Datasets")
    uploaded_files = st.file_uploader(
        "CSV, JSON, PDF, or TXT (max 25 MB)",
        type=["csv", "json", "pdf", "txt"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("⚡ Process & Index Uploads", use_container_width=True, type="primary"):
        upload_dir = DATA_DIR / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        saved_paths: List[Path] = []
        errors: List[str] = []

        for uf in uploaded_files:
            raw_bytes = uf.getvalue()
            valid, msg = validate_uploaded_file(uf.name, len(raw_bytes))
            if not valid:
                errors.append(msg)
                continue
            safe_name = sanitize_filename(uf.name)
            dest = upload_dir / safe_name
            dest.write_bytes(raw_bytes)
            saved_paths.append(dest)

        if errors:
            for err in errors:
                st.error(err)

        if saved_paths:
            with st.spinner("Cleaning, chunking, and indexing embeddings..."):
                try:
                    stats_added = ingest_paths(saved_paths)
                    total_new = sum(s.cleaned_records for s in stats_added)
                    st.success(f"Indexed {len(stats_added)} file(s) ({total_new} cleaned records).")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Ingestion failed: {exc}")

    if st.button("🎓 Load Sample University Datasets", use_container_width=True):
        sample_files = [
            p
            for p in sorted(DATA_DIR.iterdir())
            if p.is_file() and p.suffix.lower() in {".csv", ".json", ".pdf", ".txt"}
        ]
        if not sample_files:
            st.warning("No sample files found in data/ directory.")
        else:
            with st.spinner("Indexing Horizon University sample datasets..."):
                stats_added = ingest_paths(sample_files)
                st.success(f"Loaded {len(stats_added)} sample datasets!")
                st.rerun()

    st.divider()
    st.markdown("#### 🗂️ Indexed Datasets")
    if store.datasets:
        selected_sources = st.multiselect(
            "Active datasets for search",
            options=list(store.datasets.keys()),
            default=list(store.datasets.keys()),
        )
        for ds_name, ds_meta in list(store.datasets.items()):
            col_a, col_b = st.columns([0.78, 0.22])
            col_a.caption(f"📄 **{ds_name}** ({ds_meta['chunk_count']} chunks)")
            if col_b.button("🗑️", key=f"del_{ds_name}", help=f"Remove {ds_name}"):
                store.remove_dataset(ds_name)
                store.save()
                st.rerun()
        if st.button("🧹 Clear All Datasets", use_container_width=True):
            store.clear()
            store.save()
            st.session_state.ingestion_stats = []
            st.rerun()
    else:
        selected_sources = []
        st.info("No datasets indexed yet. Upload files or load sample datasets above.")

    st.divider()
    st.markdown("#### ⚙️ Model & RAG Settings")
    env_key_present = bool(GROQ_API_KEY)
    if env_key_present:
        st.success("Groq API Key loaded from `.env`", icon="🔐")
    else:
        st.warning("No `GROQ_API_KEY` in `.env`", icon="🔑")
    st.session_state.custom_api_key = st.text_input(
        "Groq API Key (session override)",
        value=st.session_state.custom_api_key,
        type="password",
        placeholder="gsk_...",
        help="Enter a valid Groq key without saving it to GitHub.",
    )

    selected_model = st.selectbox("Open-Weight LLM (Groq)", AVAILABLE_GROQ_MODELS, index=0)
    use_reranker = st.toggle("Cross-Encoder Reranking", value=True)
    top_k_final = st.slider("Top-K Final Context Chunks", min_value=2, max_value=8, value=TOP_K_RERANK)
    min_sim = st.slider(
        "Anti-Hallucination Similarity Floor",
        min_value=0.10,
        max_value=0.55,
        value=float(MIN_SEMANTIC_SIMILARITY),
        step=0.02,
    )

    if st.button("🔄 Clear Conversation", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# ---------------------------------------------------------------------------
# Hero Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">Intelligent AI Dataset Assistant — Advanced RAG Chatbot</div>
        <p class="hero-subtitle">
            Strictly grounded Question Answering over CSV, JSON, PDF & TXT datasets using Sentence Transformers,
            FAISS Vector Search, Cross-Encoder Reranking, Groq Open-Weight LLMs, and Ragas Evaluation.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Page 1: AI Chat Interface
# ---------------------------------------------------------------------------
if page == "💬 AI Chat":
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Datasets Indexed", str(store.total_datasets), "CSV / JSON / PDF / TXT")
    with c2:
        render_metric_card("Vector Chunks", str(store.total_chunks), "384-dim MiniLM FAISS")
    with c3:
        render_metric_card("Questions Asked", str(len(st.session_state.query_logs)), "Session total")
    with c4:
        avg_lat = (
            f"{sum(q['total_ms'] for q in st.session_state.query_logs) / len(st.session_state.query_logs):.0f} ms"
            if st.session_state.query_logs
            else "—"
        )
        render_metric_card("Avg Response Time", avg_lat, selected_model)

    st.write("")

    if not st.session_state.chat_history:
        st.markdown("##### 💡 Try a Sample Question")
        suggestions = [
            "What is the minimum attendance required to sit for semester examinations?",
            "How much CGPA do I need for the Merit Scholarship?",
            "What are the library timings during final exams?",
            "Who won the 2022 FIFA World Cup?",  # Anti-hallucination test!
        ]
        cols = st.columns(2)
        for i, q_text in enumerate(suggestions):
            if cols[i % 2].button(f"✨ {q_text}", use_container_width=True, key=f"sugg_{i}"):
                st.session_state.pending_prompt = q_text
                st.rerun()

    # Render existing chat history
    for msg_idx, msg in enumerate(st.session_state.chat_history):
        with st.chat_message(msg["role"], avatar="🧑‍🎓" if msg["role"] == "user" else "🤖"):
            if msg["role"] == "assistant":
                if msg.get("refused"):
                    st.markdown(
                        f'<div class="refusal-box">🛡️ {msg["content"]}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(msg["content"])

                meta = msg.get("meta", {})
                if meta:
                    badge_html = render_confidence_badge(
                        meta.get("confidence", 0.0), msg.get("refused", False)
                    )
                    st.markdown(
                        f"""
                        {badge_html}
                        <span class="badge badge-info">⏱️ {meta.get('total_ms', 0):.0f} ms</span>
                        <span class="badge badge-info">🤖 {meta.get('model_name', '')}</span>
                        """,
                        unsafe_allow_html=True,
                    )
                    if (
                        meta.get("standalone_query")
                        and meta["standalone_query"] != meta.get("original_question")
                    ):
                        st.caption(f"🔎 Contextualized search query: *{meta['standalone_query']}*")

                sources = msg.get("sources", [])
                if sources:
                    with st.expander(f"📚 Source Document Viewer ({len(sources)} retrieved chunks)"):
                        for idx, src in enumerate(sources, start=1):
                            loc = (
                                f"Page {src['metadata']['page']}"
                                if "page" in src["metadata"]
                                else f"Record #{src['metadata'].get('record_id', '-')}"
                            )
                            st.markdown(
                                f"""
                                <div class="source-card">
                                    <div class="source-meta">
                                        [Source {idx}] {src['metadata'].get('source', 'unknown')} • {loc}
                                        • Semantic Similarity: {src['semantic_score']:.2%}
                                        • Rerank Confidence: {src['rerank_score']:.2%}
                                    </div>
                                    <div>{src['content']}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
            else:
                st.markdown(msg["content"])

    user_input = st.chat_input("Ask a question strictly from your uploaded datasets...")
    prompt = st.session_state.pending_prompt or user_input
    st.session_state.pending_prompt = None

    if prompt:
        if store.total_chunks == 0:
            st.warning("Please upload a dataset or click **Load Sample University Datasets** in the sidebar first.")
        elif not get_active_api_key():
            st.error("Groq API key is required. Add `GROQ_API_KEY` to `.env` or enter it in the sidebar.")
        else:
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user", avatar="🧑‍🎓"):
                st.markdown(prompt)

            with st.chat_message("assistant", avatar="🤖"):
                loader_slot = st.empty()
                loader_slot.markdown(
                    """
                    <div class="thinking-indicator">
                        <div class="pulse-dot"></div>
                        <span>Searching FAISS vectors, reranking with Cross-Encoder, and grounding response...</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                try:
                    retriever = get_retriever(store)
                    retriever.use_reranker = use_reranker
                    generator = GroundedRAGGenerator(
                        retriever=retriever,
                        api_key=get_active_api_key(),
                        model_name=selected_model,
                    )
                    result = generator.answer_question(
                        question=prompt,
                        chat_history=st.session_state.chat_history[:-1],
                        model_name=selected_model,
                        top_k_initial=TOP_K_INITIAL,
                        top_k_rerank=top_k_final,
                        source_filter=selected_sources or None,
                        min_similarity=min_sim,
                    )
                    loader_slot.empty()

                    serialized_sources = [
                        {
                            "content": ch.document.page_content,
                            "metadata": ch.document.metadata,
                            "semantic_score": ch.semantic_score,
                            "rerank_score": ch.rerank_score,
                            "combined_score": ch.combined_score,
                        }
                        for ch in result.retrieved_chunks
                    ]

                    assistant_record = {
                        "role": "assistant",
                        "content": result.answer,
                        "refused": result.refused,
                        "sources": serialized_sources,
                        "meta": {
                            "confidence": result.confidence_score,
                            "total_ms": result.total_ms,
                            "retrieval_ms": result.retrieval_ms,
                            "rerank_ms": result.rerank_ms,
                            "generation_ms": result.generation_ms,
                            "model_name": result.model_name,
                            "standalone_query": result.standalone_query,
                            "original_question": prompt,
                        },
                    }
                    st.session_state.chat_history.append(assistant_record)
                    st.session_state.query_logs.append(
                        {
                            "question": prompt,
                            "answer": result.answer,
                            "contexts": [s["content"] for s in serialized_sources],
                            "refused": result.refused,
                            "confidence": result.confidence_score,
                            "top_semantic": (
                                serialized_sources[0]["semantic_score"]
                                if serialized_sources
                                else 0.0
                            ),
                            "retrieval_ms": result.retrieval_ms,
                            "rerank_ms": result.rerank_ms,
                            "generation_ms": result.generation_ms,
                            "total_ms": result.total_ms,
                            "model": result.model_name,
                        }
                    )
                    st.rerun()
                except Exception as exc:
                    loader_slot.empty()
                    st.error(f"Error generating response: {exc}")


# ---------------------------------------------------------------------------
# Page 2: Analytics Dashboard
# ---------------------------------------------------------------------------
elif page == "📊 Analytics Dashboard":
    st.subheader("📊 RAG Performance & Telemetry Analytics")
    logs = st.session_state.query_logs

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("Uploaded Documents", str(store.total_datasets), "Active in vector store")
    with col2:
        render_metric_card("Indexed Chunks", str(store.total_chunks), "Searchable embeddings")
    with col3:
        render_metric_card("Total Questions", str(len(logs)), "Session queries")
    with col4:
        grounded_cnt = sum(1 for l in logs if not l["refused"])
        pct = f"{(grounded_cnt / len(logs) * 100):.0f}%" if logs else "—"
        render_metric_card("Grounded Answer Rate", pct, f"{len(logs) - grounded_cnt} refused")

    st.write("")

    if store.datasets:
        ds_df = pd.DataFrame(list(store.datasets.values()))
        fig_ds = px.bar(
            ds_df,
            x="filename",
            y="chunk_count",
            color="file_type",
            title="Indexed Chunks per Dataset",
            template="plotly_dark",
        )
        fig_ds.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,24,39,0.6)")
        st.plotly_chart(fig_ds, use_container_width=True)

    if logs:
        log_df = pd.DataFrame(logs)
        log_df["query_num"] = range(1, len(log_df) + 1)

        c_left, c_right = st.columns(2)
        with c_left:
            fig_lat = go.Figure()
            fig_lat.add_trace(go.Bar(name="Retrieval (ms)", x=log_df["query_num"], y=log_df["retrieval_ms"]))
            fig_lat.add_trace(go.Bar(name="Rerank (ms)", x=log_df["query_num"], y=log_df["rerank_ms"]))
            fig_lat.add_trace(go.Bar(name="LLM Generation (ms)", x=log_df["query_num"], y=log_df["generation_ms"]))
            fig_lat.update_layout(
                barmode="stack",
                title="End-to-End Pipeline Latency Breakdown (ms)",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,24,39,0.6)",
            )
            st.plotly_chart(fig_lat, use_container_width=True)

        with c_right:
            fig_conf = px.line(
                log_df,
                x="query_num",
                y=["confidence", "top_semantic"],
                markers=True,
                title="Retrieval Semantic Score vs. Rerank Confidence",
                template="plotly_dark",
            )
            fig_conf.update_layout(
                yaxis_range=[0, 1.05],
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,24,39,0.6)",
            )
            st.plotly_chart(fig_conf, use_container_width=True)

        st.markdown("##### Query Execution Log")
        st.dataframe(
            log_df[["query_num", "question", "refused", "confidence", "top_semantic", "total_ms", "model"]],
            use_container_width=True,
        )
    else:
        st.info("Ask a few questions in the **AI Chat** tab to populate live retrieval & latency charts.")


# ---------------------------------------------------------------------------
# Page 3: Ragas Evaluation
# ---------------------------------------------------------------------------
elif page == "🧪 Ragas Evaluation":
    st.subheader("🧪 Ragas RAG Quality Evaluation")
    st.markdown(
        "Evaluate **Faithfulness**, **Answer Relevance**, **Context Precision**, and **Context Recall** "
        "using the Ragas framework."
    )

    eval_mode = st.radio(
        "Evaluation Dataset Source",
        [
            "Built-in College FAQ Benchmark (5 Ground-Truth Questions — All 4 Metrics)",
            "Current Chat Session Queries (Faithfulness & Answer Relevance)",
        ],
    )

    if st.button("🚀 Run Ragas Evaluation", type="primary"):
        if store.total_chunks == 0:
            st.warning("Index datasets first (click 'Load Sample University Datasets' in the sidebar).")
        else:
            api_key = get_active_api_key()
            retriever = get_retriever(store)
            retriever.use_reranker = use_reranker
            evaluator = RagasEvaluator(api_key=api_key, model_name=selected_model)

            with st.spinner("Running RAG pipeline & Ragas LLM-as-a-Judge evaluation..."):
                samples: List[Dict[str, Any]] = []
                include_ref = eval_mode.startswith("Built-in")

                if include_ref:
                    if not api_key:
                        st.warning("No Groq API key found — running retrieval + offline heuristic evaluation.")
                    generator = (
                        GroundedRAGGenerator(retriever=retriever, api_key=api_key, model_name=selected_model)
                        if api_key
                        else None
                    )
                    for case in DEFAULT_BENCHMARK_CASES:
                        if generator:
                            res = generator.answer_question(case["question"], top_k_rerank=top_k_final)
                            ans = res.answer
                            ctxs = [c.document.page_content for c in res.retrieved_chunks]
                        else:
                            chunks, _ = retriever.retrieve(case["question"], top_k_final=top_k_final)
                            ctxs = [c.document.page_content for c in chunks]
                            ans = ctxs[0] if ctxs else REFUSAL_MESSAGE
                        samples.append(
                            {
                                "question": case["question"],
                                "answer": ans,
                                "contexts": ctxs,
                                "ground_truth": case["ground_truth"],
                            }
                        )
                else:
                    if not st.session_state.query_logs:
                        st.warning("No chat session queries yet. Ask questions in AI Chat first.")
                    else:
                        for q in st.session_state.query_logs:
                            samples.append(
                                {
                                    "question": q["question"],
                                    "answer": q["answer"],
                                    "contexts": q["contexts"] or [""],
                                }
                            )

                if samples:
                    st.session_state.eval_summary = evaluator.evaluate_samples(
                        samples, include_reference_metrics=include_ref
                    )

    summary = st.session_state.eval_summary
    if summary:
        st.caption(f"Evaluation Mode: `{summary.mode}`")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_metric_card("Faithfulness", f"{summary.faithfulness:.2%}", "No hallucination")
        with m2:
            render_metric_card("Answer Relevance", f"{summary.answer_relevancy:.2%}", "Addresses prompt")
        with m3:
            cp = f"{summary.context_precision:.2%}" if summary.context_precision is not None else "N/A"
            render_metric_card("Context Precision", cp, "Relevant chunks ranked high")
        with m4:
            cr = f"{summary.context_recall:.2%}" if summary.context_recall is not None else "N/A"
            render_metric_card("Context Recall", cr, "Ground-truth coverage")

        st.write("")
        st.markdown("##### Per-Question Ragas Scores")
        st.dataframe(summary.per_sample_df, use_container_width=True)


# ---------------------------------------------------------------------------
# Page 4: Dataset Explorer & Cleaning Stats
# ---------------------------------------------------------------------------
elif page == "📁 Dataset Explorer":
    st.subheader("📁 Indexed Datasets & Cleaning Summary")

    if st.session_state.ingestion_stats:
        stats_df = pd.DataFrame([s.__dict__ for s in st.session_state.ingestion_stats])
        st.markdown("##### Automated Data Cleaning Report")
        st.dataframe(stats_df, use_container_width=True)

    if store.documents:
        st.markdown("##### Sample Indexed Chunks")
        filter_src = st.selectbox("Filter by dataset", ["All"] + list(store.datasets.keys()))
        preview_docs = [
            d
            for d in store.documents
            if filter_src == "All" or d.metadata.get("source") == filter_src
        ][:25]
        for idx, doc in enumerate(preview_docs, start=1):
            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-meta">Chunk #{idx} • {doc.metadata}</div>
                    <div>{doc.page_content}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("No indexed chunks available yet.")
