# Multi-PDF AI Chatbot

A Streamlit-based Retrieval-Augmented Generation (RAG) application for asking questions across multiple uploaded PDF documents.

## Live Demo

[Try the Multi-PDF AI Chatbot](https://pdf-reader-pragin.streamlit.app)

## Overview

Users can upload multiple PDFs, process their contents, and ask questions through a chat interface. The app extracts text, splits it into chunks, creates embeddings, stores them in FAISS, retrieves the three most relevant chunks, and uses Gemini 2.5 Flash to generate an answer grounded in the retrieved context.

## Features

- Upload and process multiple PDF files
- Extract document text with PyPDFLoader
- Split text using RecursiveCharacterTextSplitter (500-character chunks, 50-character overlap)
- Create embeddings with Sentence Transformers (`all-MiniLM-L6-v2`)
- Store and retrieve vectors using FAISS
- Retrieve the top three relevant chunks for each question
- Generate answers with Google Gemini 2.5 Flash
- Streamlit chat interface with chat history and clear-chat control

## Tech Stack

- Python, Streamlit
- LangChain
- Google Gemini 2.5 Flash
- Hugging Face Sentence Transformers
- FAISS
- PyPDFLoader

## Workflow

```text
Upload PDFs -> Extract text -> Split into chunks -> Create embeddings
     -> Store in FAISS -> Ask a question -> Retrieve top 3 chunks
     -> Gemini 2.5 Flash -> Answer based on retrieved context
```

## Run Locally

1. Clone the repository:

```bash
git clone https://github.com/pragin6132/PDF_Reader.git
cd PDF_Reader
```

2. Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Add your Google API key to a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
```

5. Start the app:

```bash
streamlit run app.py
```

## Notes

- Upload and process PDFs before asking questions.
- The application prompt instructs Gemini to answer only from the uploaded document context and not to guess when information is unavailable.
- Keep your API key private; do not commit `.env` to GitHub.

## Author

**Pragin Barath** · [GitHub](https://github.com/pragin6132)
