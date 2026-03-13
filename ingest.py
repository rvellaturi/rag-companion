"""
ingest.py
─────────
Step 1 + 2 of the RAG pipeline:
  - Load data from CSV
  - Chunk into documents
  - Generate embeddings
  - Store in a local FAISS vector database

Run this once before starting the app:
    python ingest.py

What it produces:
    vector_store/   ← local FAISS index saved to disk
"""

import os
import pandas as pd
from dotenv import load_dotenv
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# ── Load environment variables from .env ──────────────────────────────────────
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError(
        "OPENAI_API_KEY not found.\n"
        "1. Copy .env.example to .env\n"
        "2. Add your OpenAI API key\n"
        "Get one at: https://platform.openai.com/api-keys"
    )

DATA_PATH       = "data/sample_data.csv"
VECTOR_STORE_PATH = "vector_store"
CHUNK_SIZE      = 500   # characters per chunk
CHUNK_OVERLAP   = 50    # overlap between chunks to preserve context


# ── Step 1: Load data ─────────────────────────────────────────────────────────
def load_data(path: str) -> list[Document]:
    """
    Load CSV data and convert each row into a LangChain Document.

    Each Document contains:
      - page_content: the text the LLM will read
      - metadata: structured fields for filtering and citations
    """
    print(f"📂 Loading data from {path}...")
    df = pd.read_csv(path)
    print(f"   Found {len(df)} records")

    documents = []
    for _, row in df.iterrows():
        # Combine relevant fields into a single text block
        content = (
            f"Ticket ID: {row['ticket_id']}\n"
            f"Date: {row['date']}\n"
            f"Category: {row['category']}\n"
            f"Customer Type: {row['customer_type']}\n"
            f"Satisfaction Score: {row['satisfaction_score']}/5\n"
            f"Feedback: {row['feedback']}"
        )

        # Store structured fields as metadata for filtering and citations
        metadata = {
            "ticket_id":        row["ticket_id"],
            "date":             row["date"],
            "category":         row["category"],
            "customer_type":    row["customer_type"],
            "satisfaction_score": int(row["satisfaction_score"]),
            "source":           path,
        }

        documents.append(Document(page_content=content, metadata=metadata))

    return documents


# ── Step 2: Chunk documents ───────────────────────────────────────────────────
def chunk_documents(documents: list[Document]) -> list[Document]:
    """
    Split documents into smaller chunks.

    Why chunk?
      - LLMs have context window limits
      - Smaller chunks = more precise retrieval
      - Overlap prevents losing context at chunk boundaries

    RecursiveCharacterTextSplitter tries to split on:
      paragraphs → sentences → words → characters
    (in that order, to keep semantic units together)
    """
    print(f"\n✂️  Chunking {len(documents)} documents...")
    print(f"   Chunk size: {CHUNK_SIZE} chars | Overlap: {CHUNK_OVERLAP} chars")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )

    chunks = splitter.split_documents(documents)
    print(f"   Produced {len(chunks)} chunks")
    return chunks


# ── Step 3: Generate embeddings + store vectors ───────────────────────────────
def embed_and_store(chunks: list[Document]) -> None:
    """
    Convert chunks to embeddings and save to a local FAISS index.

    What happens here:
      1. Each chunk's text is sent to OpenAI's embedding model
      2. The model returns a vector of 1,536 numbers
      3. FAISS indexes those vectors for fast similarity search
      4. The index is saved to disk so we don't re-embed every time
    """
    print(f"\n⚡ Generating embeddings for {len(chunks)} chunks...")
    print(f"   Model: text-embedding-3-small (1,536 dimensions)")
    print(f"   This may take a moment...")

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY
    )

    # Create FAISS vector store from chunks + embeddings in one call
    vector_store = FAISS.from_documents(chunks, embeddings)

    # Save to disk so app.py can load it without re-embedding
    vector_store.save_local(VECTOR_STORE_PATH)
    print(f"\n✅ Vector store saved to: {VECTOR_STORE_PATH}/")
    print(f"   {len(chunks)} chunks indexed and ready for search")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  RAG Ingest Pipeline")
    print("  Steps: Load → Chunk → Embed → Store")
    print("=" * 55)

    docs   = load_data(DATA_PATH)
    chunks = chunk_documents(docs)
    embed_and_store(chunks)

    print("\n🚀 Ingest complete! Now run:")
    print("   streamlit run app.py")
