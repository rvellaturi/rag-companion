# RAG Is a Data Engineering Problem

## Why the engineers closest to the data are best positioned to build AI systems that actually work in production

---

I spent twenty years building data systems before I ever touched a language model.

Enterprise pipelines at Apple. Healthcare data architecture at Kaiser Permanente. Cloud infrastructure at Cloudera. Production systems at Snowflake. The kind of work where bad data design doesn't just fail a unit test — it fails a patient discharge, a financial close, a SLA that someone's job depends on.

So when the AI wave arrived and everyone started talking about RAG, I noticed something that most of the tutorials missed.

They were treating it as an AI problem.

It isn't. It's a data engineering problem wearing an AI hat. And the engineers who understand that distinction are the ones building systems that actually work beyond the demo.

This is what I wish someone had told me when I started.

---

## What RAG Actually Is

RAG stands for Retrieval-Augmented Generation. Strip away the jargon and it's this:

**LLM + Smart Search over your own data.**

That's it. A language model is powerful but blind — it only knows what it learned during training. It has no access to your documents, your tickets, your internal knowledge base, your Q4 results. RAG fixes that by searching your data at query time and handing the relevant pieces to the LLM before it answers.

Think of it like an open-book exam. The LLM is the student. Your documents are the books. RAG is the process of finding the right page before answering the question.

Without RAG, a language model answers from memory — and memory has three problems: it has a cutoff date, it can hallucinate confidently, and it has never seen your private data. RAG solves all three.

---

## Why This Is a Data Engineering Problem

Here's the thing most AI tutorials get backwards.

They spend the first 80% explaining which LLM to use, how to write prompts, which model has the best benchmark scores. Then they tack on retrieval as an afterthought.

But in practice, the quality of a RAG system is determined almost entirely by what happens *before* the LLM ever sees a single word. The pipeline that ingests your documents, chunks them intelligently, generates high-quality embeddings, stores them with the right metadata, and retrieves the most relevant context — that's the work. That's where it succeeds or fails.

The LLM is the easy part. Swap GPT-4 for Mistral and you'll barely notice the difference if your retrieval is solid. But perfect retrieval with a mediocre LLM beats a brilliant LLM retrieving the wrong context every single time.

**Retrieval quality > Prompt quality > Model quality.**

Every time, without exception.

And retrieval quality is a data engineering problem.

---

## The Five Steps — What's Actually Happening

Let me walk through the pipeline the way I'd explain it to a senior data engineer, not a machine learning researcher.

### Step 1: Convert Text to Embeddings

Computers don't understand language. They understand numbers. So the first challenge is: how do you convert words into numbers in a way that *preserves meaning*?

That's what embeddings do. An embedding is a list of numbers — typically 768 to 3,072 of them — that represents what a piece of text *means*, not just what words it contains.

The key insight, and the one that makes the whole pipeline work, is this:

**Similar meaning = similar numbers.**

```
"The support response was slow"    → [0.21, -0.78, 0.55, ...]
"Customer service replied late"    → [0.22, -0.76, 0.53, ...]  ← close
"The cat sat on the mat"           → [0.91, 0.34, -0.12, ...]  ← far away
```

When a user asks a question, we convert it to an embedding too — and find the document chunks whose numbers are closest to it. That's semantic search. It works on meaning, not keywords.

One rule you cannot break: whatever model you use to embed your documents, you must use the same model to embed the user's query at search time. Mixing models is like searching a Spanish dictionary with an English query. The numbers live in completely different spaces.

For most projects I'd start with `text-embedding-3-small` from OpenAI — cheap, reliable, easy. If you need to keep data on-premise or want zero embedding costs, BGE-large from Hugging Face is competitive and runs locally.

### Step 2: Store Embeddings in a Vector Database

Once you have embeddings, you need somewhere to store them that can answer a specific question very fast: *"Given this vector, what other vectors are most similar to it?"*

That's what a vector database does. It stores your embeddings in a structure optimized for nearest-neighbor search — finding the closest matches by meaning rather than by keyword.

Every record in your vector database stores three things:

- The vector itself
- The original text chunk (this is what gets sent to the LLM)
- Metadata: source file, page number, date, category — anything you might want to filter on

That metadata matters more than most tutorials acknowledge. Being able to say "only search documents from the last 90 days" or "only search the enterprise customer tickets" before running vector search is often the difference between a useful answer and a noisy one.

For learning and local development, FAISS or Chroma will get you started with zero setup. For production, Pinecone, Qdrant, or pgvector (if you're already running Postgres) are all solid choices. Don't over-engineer this decision early — start local, move to managed when you have real traffic.

### Step 3: The RAG Loop

Steps 1 and 2 are preparation. This is where retrieval and generation actually combine.

When a user asks a question, the pipeline runs in sequence:

1. Convert the question to an embedding (same model as step 1)
2. Search the vector database for the top 3–5 most similar chunks
3. Optionally re-rank those chunks by true relevance
4. Build a prompt: system instructions + retrieved chunks + user question
5. Send to the LLM
6. Return the grounded answer with source citations

What the prompt actually looks like matters enormously, and most explanations skip this. Here's a real example:

```
SYSTEM:
You are a helpful assistant. Answer the user's question using
ONLY the context provided below. If the answer is not in the
context, say "I don't know." Do not make up information.

CONTEXT (retrieved from vector database):
[Chunk 1]: "Support engineers took too long to respond to tickets 
during Q3, average response time 4.2 days against an SLA of 1 day."

[Chunk 2]: "Customer satisfaction scores dropped 18% in Q3, with 
'slow support' cited as the top complaint."

[Chunk 3]: "Ticket volume increased 40% in Q3 but headcount 
remained flat, creating a backlog of 300+ tickets."

USER QUESTION:
Why are customers unhappy with support?
```

Notice what's happening: the LLM isn't searching its training data to answer this. It's reading three specific chunks from *your* data and reasoning from them. The answer it gives is grounded in real documents, citable, and verifiable.

When retrieval goes wrong — when the wrong chunks come back — the LLM still sounds confident. That's the failure mode you need to watch for: **bad retrieval produces authoritative-sounding wrong answers.** This is why retrieval quality is the first thing to fix, not the last.

### Step 4: Orchestrate with LangChain

At this point you have four moving parts: an embedding model, a vector database, a prompt template, and an LLM call. Wiring them manually isn't hard, but it produces a lot of fragile glue code. LangChain removes that burden.

The same pipeline that takes about 40 lines to write manually:

```python
# LangChain version
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI

chain = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(),
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3})
)

answer = chain.invoke("Why are customers unhappy with support?")
```

The real benefit isn't the line count. It's that you can swap any component — change the LLM from GPT-4 to Claude, switch the vector database from FAISS to Pinecone — without rewriting your pipeline logic. LangChain is an abstraction layer, not a shortcut.

One honest note from experience: for a simple single-source RAG system, consider writing it manually first. You'll understand the abstractions better when you've built what they're abstracting. LangChain earns its complexity when you have multiple data sources, agents, memory, or tool use. For a straightforward pipeline, it can be more framework than you need.

### Step 5: Ship a UI with Streamlit

A RAG pipeline that only runs in a terminal isn't a product. Streamlit converts your Python pipeline into a working web application with no frontend experience required.

```python
import streamlit as st
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI

st.title("Ask Your Documents")

question = st.text_input("Ask a question about your data:")

if question:
    with st.spinner("Searching and generating answer..."):
        chain = RetrievalQA.from_chain_type(
            llm=ChatOpenAI(),
            retriever=vectorstore.as_retriever(k=3),
            return_source_documents=True
        )
        result = chain.invoke(question)

    st.write("**Answer:**", result["result"])

    with st.expander("Sources"):
        for doc in result["source_documents"]:
            st.write(f"- {doc.metadata['source']}, page {doc.metadata['page']}")
```

That last part — the source citations — is what separates a trustworthy RAG system from a black box. When a user can see *which documents* the answer came from, they can verify it. That matters enormously in enterprise settings where people won't trust a system they can't audit.

---

## Step 6: Evaluate What You've Built

Here's where most RAG tutorials end. Here's where production reality begins.

A RAG system that worked in your demo will not necessarily work on real user queries. The failure modes are subtle: it retrieves slightly wrong chunks, the LLM extrapolates beyond them, users get confident-sounding wrong answers. Without evaluation, you won't know this is happening.

The standard tool is **RAGAS**, and it measures four things:

- **Context Precision** — of the chunks retrieved, how many were actually relevant? Low score means your retrieval is returning noise.
- **Context Recall** — of all the relevant chunks that exist, how many did you retrieve? Low score means you're missing important context.
- **Faithfulness** — is the answer grounded in the retrieved context? Low score means the LLM is hallucinating beyond what it was given.
- **Answer Relevancy** — does the answer actually address the question asked? Low score means the LLM went off-topic.

```python
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall

results = evaluate(
    dataset,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall]
)

# {'faithfulness': 0.91, 'answer_relevancy': 0.87,
#  'context_precision': 0.76, 'context_recall': 0.83}
```

Each score runs from 0 to 1. Anything below 0.7 on a given metric tells you which layer is broken and where to focus your effort.

The diagnostic loop is simple: low context precision means fix your chunking. Low context recall means add hybrid search or raise your top-k. Low faithfulness means tighten your system prompt. Low answer relevancy means improve query rewriting.

You only need 50–100 test questions to get meaningful signal. Start with the questions your real users are most likely to ask, write the correct answers based on your source documents, and run RAGAS on that set before you consider any pipeline "production-ready."

A RAG system without evals is one where you *feel* like it's working. A RAG system with evals is one where you *know* — and more importantly, know exactly what to fix when it isn't.

---

## Foundation Models: Build On Top, Not From Scratch

One thing I see constantly in teams getting started with AI: the impulse to go deep, to understand every layer, to build from the ground up.

Resist it.

Foundation models are infrastructure. You don't build a database engine to store data. You don't stand up a cloud provider to run compute. In the same way, you don't train a language model to add AI to your systems. You build *on top* of one.

The bottom two layers of the AI stack — training infrastructure and foundation models — represent hundreds of billions of dollars in investment from Anthropic, OpenAI, Google, and Meta. They are available to you via an API call. Your job is to build the application layer.

What that looks like in practice:

- **Prompt engineering** — shaping how the model reasons about your specific domain
- **RAG** — grounding the model in your private data without retraining it
- **Fine-tuning** — adjusting model behavior for your use case when prompting isn't enough
- **Agents** — giving the model tools, memory, and the ability to take actions
- **Evaluation** — measuring whether the model is actually doing what you need it to do

None of these require touching model weights. All of them compound into real business value.

On cost: treat foundation models like cloud services. Pick the right tier for the job.

| Model | Input cost / 1M tokens | Best for |
|---|---|---|
| GPT-4o | ~$5.00 | Complex reasoning |
| GPT-4o mini | ~$0.15 | High-volume tasks |
| Claude Sonnet | ~$3.00 | Balanced quality |
| Gemini 1.5 Flash | ~$0.075 | Cheapest at scale |

The maximum value comes from using the most capable model only where capability is genuinely needed — and the cheapest model everywhere else. For RAG over support tickets, `gpt-4o-mini` will give you 95% of the quality at 3% of the cost. Save the expensive model for the edge cases that need genuine reasoning.

---

## What to Build First

Reading about RAG is one thing. Building something with it is another.

If you work with customer data, support tickets, or feedback datasets — which most data engineers do — you already have the perfect starting point.

Build an **AI Customer Insights Assistant**. Take your existing support tickets or CSAT feedback. Run them through the pipeline above. Then ask questions you could never answer with SQL:

- "Why are customers frustrated with onboarding?"
- "What issues keep appearing in billing tickets?"
- "Which features cause the most confusion?"
- "Summarize the top complaints from enterprise customers this quarter."

These questions aren't answerable with keyword search or aggregation. RAG answers them in seconds, grounded in your actual data.

This project works especially well for data engineers because the skills translate directly:

| What you already know | What RAG adds |
|---|---|
| ETL pipelines | Embedding generation as a transform step |
| Databases & indexing | Vector databases as a new storage layer |
| Query optimization | Retrieval quality tuning |
| Data quality | Chunk quality and metadata design |
| Orchestration (Airflow, dbt) | LangChain as AI orchestration |

You're not starting from zero. You're extending skills you've already spent years developing into a layer that most organizations are just beginning to build.

---

## The Honest Truth

The AI space moves fast. New models, new frameworks, new benchmarks — every week. But underneath the noise, the fundamentals stay the same.

The most valuable skill isn't knowing which LLM is currently top of the leaderboard. It's understanding how data pipelines, retrieval systems, and AI models work together — and being able to build that stack from first principles.

Five steps. That's all of it:

1. Ingest your data
2. Generate embeddings
3. Store vectors
4. Retrieve relevant context
5. Generate answers with an LLM

That's the foundation of every enterprise AI assistant, internal knowledge base, and support automation tool being built today. All of them are variations of this same pipeline.

Data engineers are uniquely positioned for this moment. We understand data quality, pipeline reliability, and what it takes to make systems work under real production conditions — not just in a demo. Those are exactly the skills that separate RAG systems that work from RAG systems that sound like they work.

Start simple. Build something real. The understanding compounds fast.

---

*A fully working companion repo accompanies this guide — sample data, ingest pipeline, and Streamlit app ready to run in under 10 minutes. Link in the comments.*

---

**Rajanikant Vellaturi** is an Enterprise Data & AI Systems Architect with 20 years of experience building mission-critical data and AI systems. Former Snowflake, Cloudera. Data Engineer at Apple Inc. Lead Data Architect at Kaiser Permanente.

[Connect on LinkedIn](https://www.linkedin.com/in/rajanikant-vellaturi/)
