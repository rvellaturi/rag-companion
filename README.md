# RAG Companion Repo
### Companion code for: *RAG — A Practical Guide for Data Engineers*

This repo gives you a **fully working RAG application** to follow along with the guide.  
Clone it, run it, break it, learn from it.

---

## What You'll Build

An **AI Customer Insights Assistant** that lets you ask natural language questions over customer support tickets:

```
"What are the most common customer complaints?"
"Why did enterprise customers give low satisfaction scores?"
"What are customers saying about support response times?"
```

The system retrieves relevant tickets by meaning — not keywords — and synthesizes a grounded answer with source citations.

---

## Repo Structure

```
rag-companion/
│
├── data/
│   └── sample_data.csv       ← 30 customer support tickets (ready to use)
│
├── ingest.py                 ← Step 1+2: chunk → embed → store
├── app.py                    ← Step 3+4+5: retrieve → generate → UI
│
├── requirements.txt          ← all dependencies pinned
├── .env.example              ← copy this to .env and add your API key
└── README.md                 ← you are here
```

---

## Quickstart (5 steps)

### 1. Clone the repo
```bash
git clone https://github.com/rvellaturi/rag-companion.git
cd rag-companion
```

### 2. Create a virtual environment
```bash
python -m venv venv

# Mac/Linux:
source venv/bin/activate

# Windows:
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up your API key
```bash
cp .env.example .env
```
Open `.env` and add your OpenAI API key:
```
OPENAI_API_KEY=sk-...
```
Get a key at: https://platform.openai.com/api-keys

### 5. Run the ingest pipeline
```bash
python ingest.py
```
This loads the CSV, chunks the data, generates embeddings, and saves a local FAISS vector store.  
You should see:
```
📂 Loading data from data/sample_data.csv...
   Found 30 records
✂️  Chunking 30 documents...
   Produced 31 chunks
⚡ Generating embeddings for 31 chunks...
✅ Vector store saved to: vector_store/
🚀 Ingest complete! Now run: streamlit run app.py
```

### 6. Launch the app
```bash
streamlit run app.py
```
Your browser will open automatically at `http://localhost:8501`.

---

## How It Maps to the Guide

| Guide Step | File | What Happens |
|---|---|---|
| Step 1: Embeddings | `ingest.py` | Text → vectors via `text-embedding-3-small` |
| Step 2: Vector DB | `ingest.py` | Vectors stored in local FAISS index |
| Step 3: RAG | `app.py` | Question embedded → similarity search → LLM |
| Step 4: LangChain | `app.py` | `RetrievalQA` chain orchestrates everything |
| Step 5: UI | `app.py` | Streamlit interface with citations |

---

## The RAG Pipeline in Code

### Ingest (run once)
```
CSV data
   ↓  load_data()          — convert rows to LangChain Documents
   ↓  chunk_documents()    — split into 500-char chunks with 50-char overlap
   ↓  embed_and_store()    — embed via OpenAI, index with FAISS, save to disk
vector_store/              — saved locally, ready for queries
```

### Query (every question)
```
User question
   ↓  OpenAIEmbeddings     — convert question to vector
   ↓  FAISS similarity     — find top-3 most similar chunks
   ↓  PromptTemplate       — system prompt + chunks + question
   ↓  ChatOpenAI           — gpt-4o-mini generates grounded answer
   ↓  Streamlit            — display answer + source citations
```

---

## Bring Your Own Data

Replace `data/sample_data.csv` with your own CSV. Your file needs at minimum a column with text content. Update the `load_data()` function in `ingest.py` to match your column names, then re-run:

```bash
python ingest.py   # re-indexes your new data
streamlit run app.py
```

That's it. The rest of the pipeline is data-agnostic.

---

## Common Errors & Fixes

| Error | Cause | Fix |
|---|---|---|
| `OPENAI_API_KEY not found` | Missing .env file | `cp .env.example .env` then add key |
| `Vector store not found` | Haven't run ingest | `python ingest.py` |
| `ModuleNotFoundError` | Dependencies missing | `pip install -r requirements.txt` |
| `AuthenticationError` | Invalid API key | Check key at platform.openai.com |
| `RateLimitError` | API quota exceeded | Wait a moment, or check billing |
| Empty/wrong answers | Poor retrieval | Try rephrasing your question |

---

## Experiment & Learn

Once you have it running, try these experiments to deepen your understanding:

**Change chunk size** — in `ingest.py`, try `CHUNK_SIZE = 200` vs `CHUNK_SIZE = 1000`. Re-run ingest and notice how answer quality changes.

**Change TOP_K** — in `.env`, set `TOP_K_RESULTS=1` vs `TOP_K_RESULTS=5`. Watch how more/fewer sources affect the answer.

**Change the prompt** — in `app.py`, edit the `prompt_template`. Remove the instruction to say "I don't know" and watch the LLM start hallucinating.

**Change the model** — swap `gpt-4o-mini` for `gpt-4o` in `app.py`. Compare answer quality vs. cost.

**Add your own data** — replace `sample_data.csv` with real tickets, feedback, or documents from your own work.

---

## Requirements

- Python 3.10+
- OpenAI API key (paid account, ~$0.01 for ingest + typical queries)
- ~200MB disk space for dependencies

---

## Companion Article

This repo accompanies the guide:  
**RAG — Retrieval-Augmented Generation: A Practical Guide for Data Engineers**

Read it first, then come here to build.

---

## License

MIT — use freely, modify, learn from it.
