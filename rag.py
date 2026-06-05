"""
RAG (Retrieval-Augmented Generation) model for PDF Q&A using LangChain.

Requirements:
    pip install langchain langchain-community langchain-openai faiss-cpu pypdf python-dotenv

Usage:
    python rag.py --pdf path/to/doc.pdf --query "Your question here"
    python rag.py --pdf path/to/doc.pdf  # launches interactive mode
"""

import os
import argparse
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()


# ─── 1. Load & Split PDF ────────────────────────────────────────────────────

def load_pdf(pdf_path: str):
    """Load a PDF file and return raw LangChain documents."""
    print(f"📄 Loading PDF: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    print(f"   Loaded {len(documents)} page(s).")
    return documents


def split_documents(documents, chunk_size: int = 1000, chunk_overlap: int = 200):
    """Split documents into overlapping chunks for better retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"   Split into {len(chunks)} chunk(s) (size={chunk_size}, overlap={chunk_overlap}).")
    return chunks


# ─── 2. Build Vector Store ──────────────────────────────────────────────────

def build_vector_store(chunks, persist_path: str = None):
    """Embed chunks and store in a FAISS index (optionally persisted to disk)."""
    print("🔢 Building vector store with OpenAI embeddings...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    if persist_path:
        vectorstore.save_local(persist_path)
        print(f"   Vector store saved to: {persist_path}")

    return vectorstore


def load_vector_store(persist_path: str):
    """Load a previously saved FAISS vector store from disk."""
    print(f"📂 Loading vector store from: {persist_path}")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return FAISS.load_local(persist_path, embeddings, allow_dangerous_deserialization=True)


# ─── 3. Build RAG Chain ─────────────────────────────────────────────────────

PROMPT_TEMPLATE = """You are an expert assistant. Use ONLY the context below to answer the question.
If the answer is not in the context, say "I couldn't find that in the document."

Context:
{context}

Question: {question}

Answer (be concise and cite the relevant section when possible):"""


def build_rag_chain(vectorstore, k: int = 4, model: str = "gpt-4o-mini"):
    """Create a RetrievalQA chain backed by the given vector store."""
    retriever = vectorstore.as_retriever(
        search_type="mmr",          # Maximal Marginal Relevance — reduces redundancy
        search_kwargs={"k": k, "fetch_k": k * 3},
    )

    llm = ChatOpenAI(model=model, temperature=0)

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=PROMPT_TEMPLATE,
    )

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )

    print(f"🤖 RAG chain ready (model={model}, top-k={k}).\n")
    return chain


# ─── 4. Query ───────────────────────────────────────────────────────────────

def query_rag(chain, question: str) -> dict:
    """Run a question through the RAG chain and return the answer + sources."""
    result = chain.invoke({"query": question})
    answer = result["result"]
    sources = result.get("source_documents", [])

    print(f"\n💬 Q: {question}")
    print(f"\n✅ A: {answer}")

    if sources:
        print("\n📚 Sources:")
        seen = set()
        for doc in sources:
            page = doc.metadata.get("page", "?")
            source = doc.metadata.get("source", "")
            key = (source, page)
            if key not in seen:
                seen.add(key)
                snippet = doc.page_content[:120].replace("\n", " ")
                print(f"   • Page {page + 1}: \"{snippet}…\"")

    return {"answer": answer, "sources": sources}


# ─── 5. Full Pipeline ───────────────────────────────────────────────────────

def build_pipeline(
    pdf_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    top_k: int = 4,
    model: str = "gpt-4o-mini",
    persist_path: str = None,
):
    """End-to-end: load PDF → chunk → embed → build chain."""
    documents = load_pdf(pdf_path)
    chunks = split_documents(documents, chunk_size, chunk_overlap)
    vectorstore = build_vector_store(chunks, persist_path)
    chain = build_rag_chain(vectorstore, k=top_k, model=model)
    return chain


# ─── 6. CLI Entry Point ─────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="RAG PDF Q&A with LangChain")
    parser.add_argument("--pdf", required=True, help="Path to the PDF file")
    parser.add_argument("--query", default=None, help="Single question (omit for interactive mode)")
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--chunk-overlap", type=int, default=200)
    parser.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve")
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI chat model to use")
    parser.add_argument("--persist", default=None, help="Directory to save/load vector store")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY not set. Add it to a .env file or export it.")

    # Use existing vector store if persist path exists
    if args.persist and os.path.exists(args.persist):
        vectorstore = load_vector_store(args.persist)
        chain = build_rag_chain(vectorstore, k=args.top_k, model=args.model)
    else:
        chain = build_pipeline(
            args.pdf,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            top_k=args.top_k,
            model=args.model,
            persist_path=args.persist,
        )

    if args.query:
        query_rag(chain, args.query)
    else:
        print("🔍 Interactive mode. Type 'exit' to quit.\n")
        while True:
            question = input("Ask a question: ").strip()
            if question.lower() in ("exit", "quit", "q"):
                break
            if question:
                query_rag(chain, question)


if __name__ == "__main__":
    main()
