"""
app.py
──────
Step 3 + 4 + 5 of the RAG pipeline:
  - Accept a user question (Streamlit UI)
  - Search the vector store (retrieval)
  - Send context + question to LLM (generation)
  - Display the answer with source citations

Run with:
    streamlit run app.py

Prerequisites:
    1. python ingest.py   (build the vector store first)
    2. .env file with OPENAI_API_KEY set
"""

import os
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# ── Config ────────────────────────────────────────────────────────────────────
load_dotenv()

OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY")
VECTOR_STORE_PATH = "vector_store"
TOP_K             = int(os.getenv("TOP_K_RESULTS", 3))

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Customer Insights Assistant",
    page_icon="🔍",
    layout="centered"
)

# ── Custom styles ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { max-width: 800px; }
    .stTextInput > div > div > input { font-size: 16px; }
    .source-card {
        background: #f8f9fa;
        border-left: 3px solid #1A73E8;
        padding: 10px 14px;
        margin: 6px 0;
        border-radius: 0 6px 6px 0;
        font-size: 13px;
    }
    .score-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 10px;
        font-size: 12px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


# ── Load vector store (cached so it only loads once) ──────────────────────────
@st.cache_resource
def load_vector_store():
    """
    Load the FAISS vector store from disk.
    @st.cache_resource means this only runs once per session.
    """
    if not os.path.exists(VECTOR_STORE_PATH):
        return None

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY
    )
    return FAISS.load_local(
        VECTOR_STORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )


# ── Build the RAG chain (cached) ──────────────────────────────────────────────
@st.cache_resource
def build_rag_chain(_vector_store):
    """
    Build the LangChain RetrievalQA chain.

    The prompt template is critical:
      - It tells the LLM to ONLY use the provided context
      - This is what prevents hallucination
      - It instructs the LLM to say "I don't know" if the answer isn't there
    """
    prompt_template = """You are an AI assistant helping analyze customer support data.
Use ONLY the context below to answer the question.
If the answer is not in the context, say "I don't have enough data to answer that."
Do not make up information or use knowledge outside the provided context.

Context:
{context}

Question: {question}

Answer:"""

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    llm = ChatOpenAI(
        model="gpt-4o-mini",       # Fast and cost-effective for demos
        temperature=0,              # 0 = deterministic, less hallucination
        openai_api_key=OPENAI_API_KEY
    )

    retriever = _vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K}  # Retrieve top-K most similar chunks
    )

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",         # "stuff" = concatenate all chunks into prompt
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )

    return chain


# ── Helper: color-coded satisfaction score ────────────────────────────────────
def score_color(score: int) -> str:
    if score >= 4: return "#1B5E20"   # green
    if score == 3: return "#E65100"   # orange
    return "#B71C1C"                  # red


def score_bg(score: int) -> str:
    if score >= 4: return "#E8F5E9"
    if score == 3: return "#FFF3E0"
    return "#FFEBEE"


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🔍 AI Customer Insights Assistant")
st.caption("Ask questions about customer feedback, support tickets, and satisfaction data.")

# Check for API key
if not OPENAI_API_KEY:
    st.error("⚠️ OPENAI_API_KEY not found. Copy .env.example to .env and add your key.")
    st.stop()

# Check for vector store
vector_store = load_vector_store()
if vector_store is None:
    st.error("⚠️ Vector store not found. Run `python ingest.py` first.")
    st.code("python ingest.py", language="bash")
    st.stop()

# Build chain
chain = build_rag_chain(vector_store)

# ── Suggested questions ───────────────────────────────────────────────────────
st.markdown("**Try asking:**")
example_questions = [
    "What are the most common customer complaints?",
    "Why did enterprise customers give low satisfaction scores?",
    "What are customers saying about support response times?",
    "Which tickets show signs of churn risk?",
    "What are customers praising about our service?",
]

cols = st.columns(2)
for i, q in enumerate(example_questions):
    if cols[i % 2].button(q, use_container_width=True, key=f"ex_{i}"):
        st.session_state["question_input"] = q

st.divider()

# ── Question input ────────────────────────────────────────────────────────────
question = st.text_input(
    "Ask a question:",
    placeholder="e.g. What are the most common complaints?",
    key="question_input",
    label_visibility="collapsed"
)

# ── Run RAG pipeline ──────────────────────────────────────────────────────────
if question:
    with st.spinner("Searching knowledge base and generating answer..."):
        result = chain.invoke({"query": question})

    answer   = result["result"]
    sources  = result["source_documents"]

    # ── Answer ────────────────────────────────────────────────────────────────
    st.markdown("### Answer")
    st.markdown(answer)

    # ── Sources ───────────────────────────────────────────────────────────────
    st.markdown("### Sources Used")
    st.caption(f"Retrieved {len(sources)} relevant chunks from the knowledge base")

    for i, doc in enumerate(sources, 1):
        m = doc.metadata
        score = m.get("satisfaction_score", "?")
        color = score_color(score) if isinstance(score, int) else "#666"
        bg    = score_bg(score)    if isinstance(score, int) else "#f5f5f5"

        with st.expander(
            f"📄 Source {i} — {m.get('ticket_id', 'Unknown')} "
            f"| {m.get('category', '')} "
            f"| {m.get('customer_type', '')} customer"
        ):
            col1, col2, col3 = st.columns(3)
            col1.metric("Ticket", m.get("ticket_id", "—"))
            col2.metric("Date", m.get("date", "—"))
            col3.metric("CSAT Score", f"{score}/5")

            st.markdown("**Relevant excerpt:**")
            # Show just the feedback portion of the chunk
            content = doc.page_content
            feedback_start = content.find("Feedback:")
            if feedback_start != -1:
                st.markdown(f"*{content[feedback_start + 9:].strip()}*")
            else:
                st.markdown(f"*{content.strip()}*")

    # ── Debug: show what was retrieved (expandable) ───────────────────────────
    with st.expander("🔬 See raw retrieved chunks (for learning)"):
        st.markdown(
            "This shows exactly what was sent to the LLM as context. "
            "The LLM's answer is based solely on this text."
        )
        for i, doc in enumerate(sources, 1):
            st.markdown(f"**Chunk {i}:**")
            st.code(doc.page_content, language=None)

# ── Sidebar: how it works ─────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## How This Works")
    st.markdown("""
**Step 1 — Embeddings**
Your question is converted to a vector using `text-embedding-3-small`.

**Step 2 — Vector Search**
FAISS finds the most similar chunks in the knowledge base using cosine similarity.

**Step 3 — Generation**
The top chunks + your question are sent to GPT-4o-mini, which generates a grounded answer.

**Step 4 — Citations**
Source tickets are displayed so you can verify every answer.
    """)

    st.divider()
    st.markdown("## Settings")
    st.caption(f"Retrieving top **{TOP_K}** chunks per query")
    st.caption("Model: `gpt-4o-mini`")
    st.caption("Vector store: FAISS (local)")

    st.divider()
    st.markdown("## Data")
    st.caption("30 customer support tickets across categories: Response Time, Billing, Product Bugs, Onboarding, Feature Requests, Performance.")
