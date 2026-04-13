import os
import streamlit as st
from dotenv import load_dotenv

from utils.pdf_loader import load_and_split_pdf
from utils.retriever import build_vectorstore, load_vectorstore, retrieve_chunks
from utils.llm import get_answer
from utils.agent import run_agent

# Load environment variables from .env
load_dotenv()

# =========================
# ⚙️ Page Config
# =========================
st.set_page_config(
    page_title="Agentic RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Agentic PDF Chatbot")
st.caption("Upload a PDF and ask anything from it.")

# =========================
# 📂 Sidebar — PDF Upload
# =========================
with st.sidebar:
    st.header("📄 Upload PDF")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type="pdf"
    )

    if uploaded_file is not None:

        # Save uploaded PDF to data/ folder
        os.makedirs("data", exist_ok=True)
        pdf_path = os.path.join("data", uploaded_file.name)

        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.read())

        st.success(f"✅ Uploaded: {uploaded_file.name}")

        # Build vector store only if not already built for this file
        if st.session_state.get("current_pdf") != uploaded_file.name:

            with st.spinner("Processing PDF... please wait"):
                # Step 1: Load and chunk PDF
                chunks = load_and_split_pdf(pdf_path)

                # Step 2: Build and save FAISS vector store
                db = build_vectorstore(chunks)

                # Step 3: Store in session
                st.session_state.db = db
                st.session_state.current_pdf = uploaded_file.name
                st.session_state.messages = []  # reset chat on new PDF

            st.success("✅ PDF indexed! Ask your questions.")

        st.divider()
        st.markdown(f"**Active PDF:** `{st.session_state.get('current_pdf', 'None')}`")
        st.markdown(f"**Model:** `llama-3.3-70b-versatile`")

        # Button to clear chat history
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()

# =========================
# 💬 Chat Interface
# =========================

if "db" not in st.session_state:
    st.info("👈 Upload a PDF from the sidebar to get started.")

else:
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display all previous messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input box at bottom
    query = st.chat_input("Ask something from the PDF...")

    if query:
        # 1. Show user message immediately
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        # 2. & 3. Run LangGraph Agent (retrieval + answer inside agent)
        with st.chat_message("assistant"):
            with st.spinner("Agent thinking..."):
                result = run_agent(
                    question=query,
                    db=st.session_state.db,
                    chat_history=st.session_state.messages[:-1]
                )

            answer = result["answer"]
            source = result["source"]

            # Show source badge
            if source == "pdf":
                st.caption("📄 Source: PDF Document")
            else:
                st.caption("🌐 Source: Web Search (not found in PDF)")

            st.markdown(answer)

        # 4. Save assistant message to history
        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )