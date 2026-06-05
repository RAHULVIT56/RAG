"""
Optional Gradio web UI for the RAG pipeline.

Install:  pip install gradio
Run:      python app.py
"""

import os
import tempfile
import gradio as gr
from dotenv import load_dotenv
from rag import load_pdf, split_documents, build_vector_store, build_rag_chain, query_rag

load_dotenv()

_chain = None   # global, rebuilt when a new PDF is uploaded


def process_pdf(pdf_file, chunk_size, chunk_overlap, top_k, model):
    global _chain
    if pdf_file is None:
        return "⚠️ Please upload a PDF first."
    try:
        docs = load_pdf(pdf_file.name)
        chunks = split_documents(docs, int(chunk_size), int(chunk_overlap))
        vs = build_vector_store(chunks)
        _chain = build_rag_chain(vs, k=int(top_k), model=model)
        return f"✅ Ready! Indexed {len(chunks)} chunks from {len(docs)} page(s)."
    except Exception as e:
        return f"❌ Error: {e}"


def ask_question(question):
    global _chain
    if _chain is None:
        return "⚠️ Upload and process a PDF first.", ""
    if not question.strip():
        return "⚠️ Please enter a question.", ""
    result = query_rag(_chain, question)
    sources_text = "\n".join(
        f"• Page {d.metadata.get('page', '?') + 1}: {d.page_content[:150]}…"
        for d in result["sources"]
    )
    return result["answer"], sources_text


with gr.Blocks(title="PDF RAG", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 📄 PDF RAG — Ask Anything About Your Document")

    with gr.Row():
        with gr.Column(scale=1):
            pdf_input = gr.File(label="Upload PDF", file_types=[".pdf"])
            chunk_size = gr.Slider(200, 2000, value=1000, step=100, label="Chunk size")
            chunk_overlap = gr.Slider(0, 500, value=200, step=50, label="Chunk overlap")
            top_k = gr.Slider(1, 10, value=4, step=1, label="Top-K chunks")
            model = gr.Dropdown(
                ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
                value="gpt-4o-mini",
                label="Model",
            )
            process_btn = gr.Button("Index PDF", variant="primary")
            status = gr.Textbox(label="Status", interactive=False)

        with gr.Column(scale=2):
            question = gr.Textbox(label="Your question", placeholder="Ask anything about the PDF…")
            ask_btn = gr.Button("Ask", variant="primary")
            answer = gr.Textbox(label="Answer", lines=6, interactive=False)
            sources = gr.Textbox(label="Source chunks", lines=5, interactive=False)

    process_btn.click(process_pdf, [pdf_input, chunk_size, chunk_overlap, top_k, model], status)
    ask_btn.click(ask_question, question, [answer, sources])
    question.submit(ask_question, question, [answer, sources])

if __name__ == "__main__":
    demo.launch()
