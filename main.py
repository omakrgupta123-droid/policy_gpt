# filename: pdf_embedding_chat_app.py
import os
import json
import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from google import genai
from google.genai.types import EmbedContentConfig
import faiss
import numpy as np
from datetime import datetime

# -------------------------------------------------------------
# 1️⃣ Load Environment Variables
# -------------------------------------------------------------
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    st.error("❌ Please set GEMINI_API_KEY in your .env file.")
    st.stop()

# -------------------------------------------------------------
# 2️⃣ Configure Gemini Client
# -------------------------------------------------------------
client = genai.Client(api_key=API_KEY)
embedding_model = "gemini-embedding-001"
generation_model = "gemini-2.5-flash"

# -------------------------------------------------------------
# 3️⃣ Extract Text from PDF
# -------------------------------------------------------------
def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text() + "\n"
    return text.strip()

# -------------------------------------------------------------
# 4️⃣ Chunking the Text
# -------------------------------------------------------------
def chunk_text(text, chunk_size=3000, chunk_overlap=300):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " "]
    )
    return splitter.split_text(text)

# -------------------------------------------------------------
# 5️⃣ Embedding Generator
# -------------------------------------------------------------
def embed_texts(texts):
    response = client.models.embed_content(
        model=embedding_model,
        contents=texts
    )
    vectors = [np.array(e.values, dtype="float32") for e in response.embeddings]
    return np.vstack(vectors)

# -------------------------------------------------------------
# 6️⃣ FAISS Vector Store
# -------------------------------------------------------------
def store_in_faiss(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index

# -------------------------------------------------------------
# 7️⃣ Retrieve & Generate
# -------------------------------------------------------------
def retrieve_relevant_chunks(query, faiss_index, chunks, top_k=3):
    query_vec = embed_texts([query])
    distances, indices = faiss_index.search(query_vec, top_k)
    return [chunks[i] for i in indices[0] if i < len(chunks)]

def generate_answer(query, retrieved_data):
    """retrieved_data is a dict: {pdf_name: [chunks]}"""
    all_contexts = []
    for pdf_name, chunks in retrieved_data.items():
        joined_chunks = "\n".join(chunks)
        all_contexts.append(f"📘 {pdf_name}:\n{joined_chunks}")

    combined_context = "\n\n".join(all_contexts)

    # 🧠 Smart prompt for single vs multi-PDF
    if len(retrieved_data) > 1:
        prompt = f"""
You are a professional document analysis assistant.
The user has uploaded multiple insurance or policy-related PDFs.

Your task:
- Read and analyze the provided context carefully.
- Identify the relevant policyholder, policy number, and key information.
- Present the output in a **clear, human-readable, domain-appropriate format**.
- When multiple PDFs are involved, present them in **structured, comparative form**.

-------
**Question:** {query}
-------
**Context Extracted from PDFs:**
{combined_context}
-------
**Expected Response Format:**

Provide a professional summary report like this example:
1. Start with a one-line description (e.g., “The risk locations covered under the policy for [Company Name] (Policy No. …) are detailed below.”)
2. Present organized content grouped by state or region using icons:
   - 🏭 for industrial zones  
   - ⚓ for ports  
   - ⚙️ for manufacturing / production  
   - 🛢️ for tank / chemical terminals  
3. Use clean Markdown bullet formatting with each location on its own line.
4. Include a short “💡 Summary” section that dynamically states:
   - Total number of risk sites  
   - States covered  
   - Nature of risk (if available)  
   - Sum insured (if available)
5. End with a 1–2 line **Conclusion** summarizing the document(s).

Be concise but accurate. Keep formatting neat and professional.
"""
    else:
        prompt = f"""
You are a professional insurance and document summarization assistant.
Analyze the given PDF context and answer the question below clearly and in a structured format.

-------
**Question:** {query}
-------
**Context Extracted from PDF:**
{combined_context}
-------
**Expected Response Format:**

1. Begin with a one-line introductory statement summarizing what the document covers.
2. Present details or addresses in grouped, readable Markdown format using relevant icons:
   - 🏭 for industrial areas  
   - ⚓ for ports  
   - ⚙️ for manufacturing / production  
   - 🛢️ for tank / chemical terminals  
3. Include bullet lists with addresses and entities as shown in the sample below:
   Example:
   🏭 **Kandla (Gujarat)**  
   - M/s CRL Terminals Pvt. Ltd., Old Kandla – 370210  
   - M/s Kesar Terminals and Infrastructure Ltd., Terminal 2, Old Kandla – 370210
4. End with a “💡 Summary” and **Conclusion**, e.g.:
   - 💡 Summary: Total 26 risk sites across Gujarat, Maharashtra, and Karnataka  
   - **Conclusion:** The policy covers multiple industrial and port terminals used for chemical storage across India.

Be precise, professional, and use Markdown formatting for readability.
"""

    response = client.models.generate_content(
        model=generation_model,
        contents=prompt
    )
    return response.candidates[0].content.parts[0].text.strip()


# -------------------------------------------------------------
# 8️⃣ Streamlit Layout
# -------------------------------------------------------------
st.set_page_config(page_title="📚 PDF Chat Assistant", layout="wide")

# --- Session Initialization ---
if "saved_chats" not in st.session_state:
    st.session_state.saved_chats = {}
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "current_chat" not in st.session_state:
    st.session_state.current_chat = "New Chat"
if "pdf_data" not in st.session_state:
    st.session_state.pdf_data = {}  # {pdf_name: {"chunks": [...], "faiss_index": index}}

# -------------------------------------------------------------
# 🧭 Sidebar — Chat History
# -------------------------------------------------------------
with st.sidebar:
    st.title("💬 Chat History")

    def save_current_chat():
        if not st.session_state.chat_history:
            return
        if st.session_state.current_chat != "New Chat":
            return

        chat_name = f"Chat {len(st.session_state.saved_chats) + 1} - {datetime.now().strftime('%H:%M:%S')}"
        existing_chats = list(st.session_state.saved_chats.values())
        if any(chat == st.session_state.chat_history for chat in existing_chats):
            return

        st.session_state.saved_chats[chat_name] = st.session_state.chat_history.copy()

    if st.button("🆕 New Chat", use_container_width=True):
        save_current_chat()
        st.session_state.chat_history = []
        st.session_state.current_chat = "New Chat"
        st.rerun()

    st.markdown("---")

    for name in list(st.session_state.saved_chats.keys())[::-1]:
        if st.button(name, use_container_width=True):
            save_current_chat()
            st.session_state.chat_history = st.session_state.saved_chats[name]
            st.session_state.current_chat = name
            st.rerun()

# -------------------------------------------------------------
# 🏠 Right Panel — Chat UI
# -------------------------------------------------------------
st.title("📄 Multi-PDF Embedding Chat Assistant")
st.caption("Upload multiple PDFs, embed them, and ask questions or compare their contents.")

# --- Multi-PDF Upload ---
uploaded_files = st.file_uploader("📎 Upload one or more PDF files", type=["pdf"], accept_multiple_files=True)

if uploaded_files:
    for uploaded_file in uploaded_files:
        pdf_name = uploaded_file.name

        if pdf_name not in st.session_state.pdf_data:
            temp_path = f"temp_{pdf_name}"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.read())

            if st.button(f"🚀 Process {pdf_name}", key=pdf_name):
                with st.spinner(f"Processing {pdf_name} and generating embeddings..."):
                    text = extract_text_from_pdf(temp_path)
                    chunks = chunk_text(text)
                    embeddings = embed_texts(chunks)
                    index = store_in_faiss(embeddings)

                    st.session_state.pdf_data[pdf_name] = {
                        "chunks": chunks,
                        "faiss_index": index
                    }
                    st.success(f"✅ {pdf_name} processed successfully!")
                os.remove(temp_path)

# --- Show processed PDFs ---
if st.session_state.pdf_data:
    st.markdown("### ✅ Processed PDFs:")
    for pdf_name in st.session_state.pdf_data.keys():
        st.markdown(f"- {pdf_name}")

# --- PDF Selection for Chat ---
if st.session_state.pdf_data:
    selected_pdfs = st.multiselect(
        "Select PDF(s) to query or compare:",
        options=list(st.session_state.pdf_data.keys()),
        default=list(st.session_state.pdf_data.keys())[:1]
    )

    # --- Chat Interface ---
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask a question or comparison about the selected PDFs...")

    if user_input:
        with st.chat_message("user"):
            st.markdown(user_input)

        retrieved_data = {}
        for pdf_name in selected_pdfs:
            pdf_info = st.session_state.pdf_data[pdf_name]
            retrieved_chunks = retrieve_relevant_chunks(
                user_input, pdf_info["faiss_index"], pdf_info["chunks"]
            )
            retrieved_data[pdf_name] = retrieved_chunks

        answer = generate_answer(user_input, retrieved_data)

        with st.chat_message("assistant"):
            st.markdown(f"**Used PDFs:** {', '.join(selected_pdfs)}")
            st.markdown(answer)

        st.session_state.chat_history.append({"role": "user", "content": user_input})
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
else:
    st.info("👆 Please upload and process at least one PDF before chatting.")
