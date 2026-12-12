# Intelligent AI Dataset Assistant – Advanced RAG Chatbot

A production-quality, strictly grounded **Retrieval-Augmented Generation (RAG)** chatbot built with **Python, Pandas, LangChain, Sentence Transformers, FAISS, Cross-Encoder Reranking, Groq Open-Weight LLMs, PyMuPDF, Ragas, and Streamlit**.

Designed as a complete, modular final-year BCA Artificial Intelligence project that answers user questions **strictly from uploaded datasets** (CSV, JSON, PDF, TXT) and refuses out-of-dataset questions without hallucination.

---

## Key Features

- **Multi-Format Dataset Ingestion & Cleaning (`ingestion/`)**
  - Supports **CSV**, **JSON**, **PDF** (via PyMuPDF), and **TXT** files, including multi-file uploads.
  - Automatically cleans missing/blank rows, strips whitespace, and removes duplicate records using Pandas.
  - Row-aware intelligent chunking via LangChain's `RecursiveCharacterTextSplitter`.
- **Two-Stage Hybrid Retrieval (`embeddings/`, `vectorstore/`, `retrieval/`)**
  - Dense 384-dimensional L2-normalized embeddings with `all-MiniLM-L6-v2` (Sentence Transformers).
  - Exact cosine similarity search with **FAISS (`IndexFlatIP`)** and JSON metadata persistence.
  - **Cross-Encoder Reranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to boost precision and compute retrieval confidence scores.
- **Anti-Hallucination & Grounded Generation (`generation/`)**
  - Conversation-aware query contextualization for follow-up questions.
  - Dual anti-hallucination protection: semantic similarity floor + strict LLM system prompt.
  - If information is not present in the dataset, responds with the exact required phrase:
    > `"I could not find this information in the provided dataset."`
  - Includes inline `[Source N]` citations.
- **Premium Dark-Theme UI & Analytics (`app.py`)**
  - Modern dark dashboard with animated loading indicator, source document viewer, confidence badges, dataset management, and conversation controls.
  - **Analytics Dashboard**: tracks uploaded documents, indexed chunks, total queries, latency breakdown, and confidence trends via Plotly.
  - **Ragas Evaluation Tab**: evaluates **Faithfulness**, **Answer Relevance**, **Context Precision**, and **Context Recall**.
- **Security (`utils/validators.py`, `.env`)**
  - API keys stored exclusively in `.env` / environment variables (never hardcoded).
  - Strict file extension, empty-file, filename sanitization, and 25 MB upload size validation.

---

## System Architecture

```text
User Question (+ Chat History)
        │
        ▼
[Query Contextualizer (Groq LLM)] ──► Standalone Search Query
        │
        ▼
[Sentence Transformer (all-MiniLM-L6-v2)] ──► 384-d L2 Vector
        │
        ▼
[FAISS Vector Store (Top-12)] ──► Candidate Chunks
        │
        ▼
[Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)] ──► Top-4 Reranked Chunks
        │
        ├──(Low Similarity / Empty)──► "I could not find this information in the provided dataset."
        │
        ▼ (Passed Grounding Gate)
[Groq Open-Weight LLM (Strict Grounding Prompt)] ──► Cited Answer + Source Viewer (Streamlit)
```

---

## Project Structure

```text
intelligent-ai-dataset-assistant/
├── app.py                          # Streamlit dark-theme UI, Chat, Analytics & Ragas tabs
├── config.py                       # Central configuration & .env loading
├── requirements.txt                # Pinned/compatible Python dependencies
├── .env.example                    # Environment variable template
├── .gitignore                      # Excludes .env, .venv, vectorstore_index, logs
├── README.md                       # Setup, screenshots & GitHub deployment guide
├── TEST_REPORT.md                  # 12-question RAG verification & grounding report
├── .streamlit/
│   └── config.toml                 # Streamlit dark theme & upload config
├── data/
│   ├── university_faq.csv          # Sample College/University FAQ CSV (30 records)
│   ├── university_profile.csv     # Consolidated sample profile with fictional faculty placeholders
│   ├── campus_policies.json       # Sample Academic & Campus Policies JSON
│   ├── student_handbook_excerpt.txt# Sample Student Handbook TXT
│   └── university_brochure.pdf     # Sample 2-page PDF brochure (PyMuPDF)
├── ingestion/
│   ├── loader.py                   # CSV, JSON, PDF (PyMuPDF), TXT loader & cleaner
│   └── chunker.py                  # Row-aware RecursiveCharacterTextSplitter
├── embeddings/
│   └── embedder.py                 # SentenceTransformer embedding engine
├── vectorstore/
│   └── faiss_store.py              # FAISS IndexFlatIP build, search, delete, save/load
├── retrieval/
│   └── retriever.py                # Top-K retrieval + Cross-Encoder reranking
├── generation/
│   └── llm_client.py               # Groq LLM client, follow-up rewrite & anti-hallucination
├── evaluation/
│   └── ragas_eval.py               # Ragas evaluation (Faithfulness, Relevance, Precision, Recall)
├── utils/
│   ├── validators.py               # File extension, size, and path traversal checks
│   ├── logger.py                   # Structured file + console logger
│   └── create_sample_pdf.py        # Generates data/university_brochure.pdf
└── tests/
    ├── test_ingestion.py           # Ingestion, cleaning & validator unit tests
    ├── test_retrieval.py           # FAISS & Cross-Encoder retrieval tests
    ├── test_generation.py          # Mocked LLM grounding & refusal tests
    └── test_rag_12_questions.py    # 12-question factual/paraphrased/out-of-dataset suite
```

---

## Setup & Installation Instructions

### 1. Clone or Open the Project
```bash
git clone https://github.com/<your-username>/intelligent-ai-dataset-assistant.git
cd intelligent-ai-dataset-assistant
```

### 2. Create a Virtual Environment & Install Dependencies
Using `uv` (recommended) or `pip`:

```bash
# Option A: Using uv (Python 3.11)
uv venv --python 3.11
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS/Linux
uv pip install -r requirements.txt

# Option B: Standard Python venv + pip
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure Environment Variables (`.env`)
1. Copy `.env.example` to `.env`:
   ```bash
   copy .env.example .env      # Windows
   # cp .env.example .env    # macOS/Linux
   ```
2. Get a free API key from [Groq Console](https://console.groq.com/keys).
3. Add your key to `.env`:
   ```env
   GROQ_API_KEY=gsk_your_actual_key_here
   GROQ_MODEL=llama-3.3-70b-versatile
   ```

### 4. Generate Sample PDF (Optional — included in setup)
```bash
python -m utils.create_sample_pdf
```

### 5. Run the Streamlit Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

1. Click **"🎓 Load Sample University Datasets"** in the sidebar (or upload your own CSV/JSON/PDF/TXT files).
2. Ask questions in the **AI Chat** tab!
3. Inspect retrieved chunks & confidence scores under **Source Document Viewer**.
4. View live metrics in **Analytics Dashboard** and run **Ragas Evaluation**.

---

## Running Automated Tests

```bash
pytest -v
```

To run the full 12-question test suite *including live Groq LLM answers*, ensure `GROQ_API_KEY` is set in `.env` and run:
```bash
pytest tests/test_rag_12_questions.py -v
```

---

## Screenshots Instructions (For College Assignment Submission)

Capture the following 5 screenshots while running `streamlit run app.py` and save them in a `screenshots/` folder:

1. **`01_dataset_upload_and_index.png`**: Sidebar after clicking *Load Sample University Datasets* (or uploading custom CSV/PDF/JSON/TXT files), showing indexed dataset counts and chunk counts.
2. **`02_grounded_chat_with_sources.png`**: Ask *"What is the minimum attendance required to sit for semester examinations?"* — capture the answer, `[Source 1]` citation, confidence badge, and expanded **Source Document Viewer** showing similarity & rerank scores.
3. **`03_followup_question.png`**: Ask a follow-up question like *"What about medical condonation for it?"* — capture the *Contextualized search query* caption and grounded answer.
4. **`04_anti_hallucination_refusal.png`**: Ask an out-of-dataset question like *"Who won the 2022 FIFA World Cup?"* — capture the exact refusal message: `"I could not find this information in the provided dataset."`.
5. **`05_analytics_and_ragas_eval.png`**: Switch to **Analytics Dashboard** and **Ragas Evaluation** tabs and capture the Plotly latency/confidence charts and the 4 Ragas scores (Faithfulness, Answer Relevance, Context Precision, Context Recall).

---

## GitHub Deployment Instructions

1. Create a new repository on GitHub named `intelligent-ai-dataset-assistant` (do **not** initialize with README if pushing existing code).
2. Verify `.env` is **not** tracked (it is ignored by `.gitignore`):
   ```bash
   git status
   ```
3. Initialize Git, commit, and push:
   ```bash
   git init
   git add .
   git commit -m "feat: Intelligent AI Dataset Assistant - Advanced RAG Chatbot"
   git branch -M main
   git remote add origin https://github.com/<your-username>/intelligent-ai-dataset-assistant.git
   git push -u origin main
   ```
4. *(Optional)* Deploy for free on **Streamlit Community Cloud**:
   - Connect your GitHub repo at `share.streamlit.io`.
   - Set **Main file path** to `app.py`.
   - Add `GROQ_API_KEY` under **App Settings → Secrets** (`GROQ_API_KEY = "gsk_..."`).
#   i n t e l l i g e n t - a i - d a t a s e t - a s s i s t a n t  
 