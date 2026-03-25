# RAG Companion Repo
### Companion code for: *RAG Is a Data Engineering Problem*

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

## Before You Start — OpenAI API Key & Billing

This app uses OpenAI's embedding and chat models. You'll need an API key with active billing credits.

**Step 1 — Get an API key:**
1. Go to [platform.openai.com](https://platform.openai.com)
2. Create an account and organization if prompted
3. Navigate to **API Keys** → **Create new secret key**
4. Name it `rag-companion`, click **Generate**
5. **Copy it immediately** — OpenAI only shows it once

**Step 2 — Add billing credits:**
1. Go to [platform.openai.com/settings/billing](https://platform.openai.com/settings/organization/billing/overview)
2. Add a payment method
3. Add a minimum of **$5 in credits** (required to activate API access)
4. Optionally set a monthly spending limit of $5 to avoid surprises

> ⚠️ **Important:** You must add billing credits BEFORE running `ingest.py`. Without credits you'll get a `429 insufficient_quota` error even with a valid API key.

**Cost estimate:** The entire ingest + 100 questions costs less than **$0.10** at current rates.

---

## Quickstart

### 1. Clone the repo

Works the same on all platforms:

```bash
git clone https://github.com/rvellaturi/rag-companion.git
cd rag-companion
```

---

### 2. Create a virtual environment

**Mac/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows (Command Prompt):**
```cmd
python -m venv venv
venv\Scripts\activate
```

**Windows (PowerShell):**
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

> ⚠️ **Windows tip:** If you see `The system cannot find the path specified` when activating, make sure you ran `python -m venv venv` first in the same directory.

> ⚠️ **Mac tip:** If `python` isn't found, try `python3` instead. They refer to the same thing on most Mac setups.

---

### 3. Fix package compatibility (required on all platforms)

Run this before installing requirements to avoid a known `proxies` conflict:

**Mac/Linux & Windows:**
```bash
pip install httpx==0.27.2
```

---

### 4. Install dependencies

**Mac/Linux & Windows:**
```bash
pip install -r requirements.txt
```

> ⚠️ If `pip` isn't found, try `pip3` on Mac/Linux or `python -m pip` on Windows.

---

### 5. Set up your API key

**Mac/Linux:**
```bash
cp .env.example .env
```

**Windows (Command Prompt):**
```cmd
copy .env.example .env
```

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

Then open `.env` in any text editor and add your OpenAI API key:
```
OPENAI_API_KEY=sk-your-key-here
```

**Open .env in VS Code (all platforms):**
```bash
code .env
```

Get a key at: [platform.openai.com/api-keys](https://platform.openai.com/api-keys)

---

### 6. Run the ingest pipeline

**Mac/Linux & Windows:**
```bash
python ingest.py
```

> ⚠️ **Mac tip:** If `python` isn't found, use `python3 ingest.py`

You should see:
```
=======================================================
  RAG Ingest Pipeline
  Steps: Load → Chunk → Embed → Store
=======================================================
📂 Loading data from data/sample_data.csv...
   Found 30 records
✂️  Chunking 30 documents...
   Chunk size: 500 chars | Overlap: 50 chars
   Produced 30 chunks
⚡ Generating embeddings for 30 chunks...
   Model: text-embedding-3-small (1,536 dimensions)
✅ Vector store saved to: vector_store/
🚀 Ingest complete! Now run: streamlit run app.py
```

---

### 7. Launch the app

**Mac/Linux & Windows:**
```bash
streamlit run app.py
```

Your browser will open automatically at `http://localhost:8501`.

> ⚠️ If the browser doesn't open automatically, copy `http://localhost:8501` and paste it into your browser manually.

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
python ingest.py
streamlit run app.py
```

> ⚠️ **Mac:** Use `python3` if `python` isn't recognized.

That's it. The rest of the pipeline is data-agnostic.

---

## Experiment & Learn

Once you have it running, try these experiments to deepen your understanding:

**Change chunk size** — in `ingest.py`, try `CHUNK_SIZE = 200` vs `CHUNK_SIZE = 1000`. Re-run ingest and notice how answer quality changes.

**Change TOP_K** — in `.env`, set `TOP_K_RESULTS=1` vs `TOP_K_RESULTS=5`. Watch how more/fewer sources affect the answer.

**Change the prompt** — in `app.py`, edit the `prompt_template`. Remove the instruction to say "I don't know" and watch the LLM start hallucinating.

**Change the model** — swap `gpt-4o-mini` for `gpt-4o` in `app.py`. Compare answer quality vs. cost.

**Add your own data** — replace `sample_data.csv` with real tickets, feedback, or documents from your own work.

---

## Common Errors & Fixes

| Error | Platform | Cause | Fix |
|---|---|---|---|
| `OPENAI_API_KEY not found` | All | Missing .env file | Mac: `cp .env.example .env` · Windows: `copy .env.example .env` |
| `Vector store not found` | All | Haven't run ingest | `python ingest.py` (or `python3`) |
| `ModuleNotFoundError` | All | Dependencies missing | `pip install -r requirements.txt` |
| `AuthenticationError` | All | Invalid API key | Check key at platform.openai.com |
| `429 insufficient_quota` | All | No billing credits | Add $5 credits at platform.openai.com/settings/billing |
| `proxies` TypeError | All | httpx version conflict | `pip install httpx==0.27.2` then re-run |
| `python not found` | Mac | Python not in PATH | Use `python3` instead of `python` |
| `pip not found` | Mac | pip not in PATH | Use `pip3` or `python3 -m pip` |
| `The system cannot find the path` | Windows | venv not created | Run `python -m venv venv` first |
| `'cp' is not recognized` | Windows | Linux command on Windows | Use `copy` instead of `cp` |
| `cannot be loaded, running scripts is disabled` | Windows PowerShell | Execution policy | Run `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser` |
| Browser doesn't open | All | Streamlit can't launch browser | Manually open `http://localhost:8501` |
| Empty/wrong answers | All | Poor retrieval | Try rephrasing your question |

---

## Requirements

- Python 3.10+
- OpenAI API key with active billing credits (~$5 minimum top-up)
- ~200MB disk space for dependencies
- Git installed ([git-scm.com](https://git-scm.com) if not already)

---

## Companion Article

This repo accompanies the guide published in **Data Engineer Things**:  
**[RAG Is a Data Engineering Problem](https://medium.com/data-engineer-things/rag-is-a-data-engineering-problem-heres-how-to-build-on-5013fa2931d1)**

Read it first, then come here to build.

---

## License

MIT — use freely, modify, learn from it.
