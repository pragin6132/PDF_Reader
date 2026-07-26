import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain

load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

# -------- PAGE CONFIG --------
st.set_page_config(page_title="AI PDF Chatbot", page_icon="🤖", layout="wide")

# -------- CUSTOM CSS (Modern UI) --------
st.markdown("""
<style>

.main {
background: linear-gradient(135deg,#0f2027,#203a43,#2c5364);
}

h1 {
text-align:center;
color:white;
}

.chat-user {
background:#1f77b4;
padding:12px;
border-radius:10px;
margin:5px;
color:white;
}

.chat-ai {
background:#2ecc71;
padding:12px;
border-radius:10px;
margin:5px;
color:white;
}

.sidebar .sidebar-content {
background:#111;
}

</style>
""", unsafe_allow_html=True)

st.title("🤖 Multi-PDF AI Chatbot")

# -------- SESSION STATE --------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# -------- SIDEBAR --------
with st.sidebar:

    st.header("📂 Document Control")

    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type="pdf",
        accept_multiple_files=True
    )

    if uploaded_files:
        st.success(f"{len(uploaded_files)} file(s) uploaded")

        for file in uploaded_files:
            st.write("📄", file.name)

    if st.button("⚡ Process Documents"):

        if uploaded_files:

            with st.spinner("Processing PDFs..."):

                all_docs = []

                for file in uploaded_files:

                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                        temp_file.write(file.getvalue())
                        temp_path = temp_file.name

                    loader = PyPDFLoader(temp_path)
                    documents = loader.load()

                    all_docs.extend(documents)

                    os.remove(temp_path)

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=500,
                    chunk_overlap=50
                )

                texts = splitter.split_documents(all_docs)

                embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )

                db = FAISS.from_documents(texts, embeddings)

                st.session_state.vector_store = db

                st.success("Documents processed successfully!")

        else:
            st.error("Upload at least one PDF")

    st.divider()

    if st.button("🧹 Clear Chat"):
        st.session_state.messages = []
        st.experimental_rerun()

# -------- CHAT DISPLAY --------
for msg in st.session_state.messages:

    if msg["role"] == "user":
        st.markdown(
            f'<div class="chat-user">👤 {msg["content"]}</div>',
            unsafe_allow_html=True
        )

    else:
        st.markdown(
            f'<div class="chat-ai">🤖 {msg["content"]}</div>',
            unsafe_allow_html=True
        )

# -------- CHAT INPUT --------
if question := st.chat_input("Ask something about your documents..."):

    st.session_state.messages.append({"role": "user", "content": question})

    st.markdown(
        f'<div class="chat-user">👤 {question}</div>',
        unsafe_allow_html=True
    )

    if st.session_state.vector_store is None:

        st.warning("Upload and process PDFs first")

    else:

        with st.spinner("AI is thinking..."):

            retriever = st.session_state.vector_store.as_retriever(
                search_kwargs={"k": 3}
            )

            llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash"
            )

            system_prompt = """
You are an AI assistant.

Answer ONLY using the uploaded PDF documents.

If the answer is not available in the documents, reply exactly:

"I couldn't find this information in the uploaded PDF."

Do not guess.
Do not make up information.

Context:
{context}
"""

            prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", system_prompt),
                    ("human", "{input}")
                ]
            )

            qa_chain = create_stuff_documents_chain(llm, prompt)
            rag_chain = create_retrieval_chain(retriever, qa_chain)

            try:
                response = rag_chain.invoke({"input": question})
                answer = response.get("answer", "").strip()

                if not answer:
                    answer = "❌ I couldn't find this information in the uploaded PDF."

            except Exception as e:
                print(e)
                answer = "❌ I couldn't find this information in the uploaded PDF."

            st.markdown(
                f'<div class="chat-ai">🤖 {answer}</div>',
                unsafe_allow_html=True
            )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer
                }
            )