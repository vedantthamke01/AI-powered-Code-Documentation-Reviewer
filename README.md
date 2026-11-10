# AI-Powered Code & Documentation Reviewer

A Streamlit application that lets you upload technical documents or source code, then ask grounded questions or request a code review. It uses a retrieval-augmented generation (RAG) pipeline: ModernBERT creates embeddings, ChromaDB retrieves relevant chunks, NVIDIA Nemotron reranks them, and an NVIDIA NIM chat model produces the final response.

## Features

- Upload PDF, text, Markdown, and common source-code files.
- Extract text, split it into overlapping chunks, and persist embeddings in ChromaDB.
- Ask questions using retrieved document context.
- Request a code review focused on bugs, security, performance, and code quality.
- Inspect extracted content, chunks, relevance scores, and source metadata in the UI.

## Tech stack

- [Streamlit](https://streamlit.io/) for the web interface
- [ModernBERT Embed](https://huggingface.co/nomic-ai/modernbert-embed-base) via Transformers and PyTorch
- [ChromaDB](https://www.trychroma.com/) for persistent vector search
- NVIDIA NIM APIs for Nemotron reranking and answer generation

## Prerequisites

- Python 3.10 or later
- An NVIDIA API key with access to the configured NIM models

## Setup

1. Clone the repository and enter it.

   ```bash
   git clone https://github.com/vedantthamke01/AI-powered-Code-Documentation-Reviewer.git
   cd AI-powered-Code-Documentation-Reviewer
   ```

2. Create and activate a virtual environment.

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install the dependencies.

   ```powershell
   pip install streamlit pypdf chromadb torch transformers requests python-dotenv numpy
   ```

4. Create your local configuration file from the safe template.

   ```powershell
   Copy-Item .env.example .env
   ```

5. Set `NVIDIA_API_KEY` in `.env`. The file is ignored by Git and must never be committed.

## Run the app

```powershell
streamlit run app.py
```

Upload one or more supported files, select **Process Documents**, then choose either **Ask a Question** or **Code Review** and submit a prompt.

## Supported uploads

`pdf`, `txt`, `md`, `py`, `js`, `ts`, `java`, `cpp`, `c`, `html`, `css`, and `sql`.

## Project layout

```text
app.py                         Streamlit user interface and RAG orchestration
document_processing/           File loading and chunking
embeddings/                    ModernBERT embedding model
Vector_database/               ChromaDB persistence and similarity search
reranker/                      NVIDIA Nemotron reranking client
llm/                           NVIDIA NIM answer-generation client
.env.example                   Safe environment-variable template
```

## Notes on data and secrets

- ChromaDB writes its persistent local index to `chroma_db/`; delete that directory locally if you want to reset the indexed documents.
- The application sends the question and retrieved chunks to the configured NVIDIA NIM endpoints.
- Never add `.env` to source control. If an API key is committed or pushed, revoke or rotate it immediately, then remove it from repository history.

## Manual checks

The repository includes small scripts for exercising the main integrations:

```powershell
python embeddings/test_embedding.py
python Vector_database/test_vector_store.py
python reranker/test_reranker.py
python llm/test_nvidia.py
```

The reranker and LLM checks need a valid `NVIDIA_API_KEY`; the embedding and vector-store checks may download the embedding model on first use.
