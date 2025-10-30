## Vectorstore In-Memory (FAISS + LangChain)

Small example that loads a local PDF, splits it, embeds chunks with OpenAI embeddings, stores them in a local FAISS index, reloads the index, and runs a retrieval QA chain over it.

### Requirements
- Python 3.12+
- An OpenAI API key

Dependencies are declared in `pyproject.toml`:
- `langchain`, `langchain-community`, `langchain-openai`, `langchainhub`
- `faiss-cpu`, `pypdf`

### Setup
1. Install dependencies (any package manager is fine):
   - pip:
     ```bash
     pip install -e .
     ```
   - or with uv:
     ```bash
     uv sync
     ```

2. Set the OpenAI API key. You can export it before running, or keep the inline assignment in `main.py` (recommended: env var):
   ```bash
   export OPENAI_API_KEY="sk-..."
   ```

3. Place your input PDF at `vectorstore-in-memory/react.pdf` (or update `pdf_path` in `main.py`).

### Run
```bash
python main.py
```

What it does:
- Loads `react.pdf` via `PyPDFLoader`
- Splits text with `CharacterTextSplitter`
- Computes embeddings with `OpenAIEmbeddings`
- Creates and saves a FAISS index locally (`faiss_index_react`)
- Reloads the index
- Builds a retrieval chain and queries: "What is the main topic of the document?"
- Prints the result

### File overview
- `main.py`: End‑to‑end example (load → split → embed → FAISS → retrieve → answer)
- `pyproject.toml`: Dependencies and project metadata

### Notes on LangChain imports
- Retrieval chain: `from langchain.chains import create_retrieval_chain`
- Combine docs: `from langchain.chains.combine_documents import create_stuff_documents_chain`

If your editor shows "could not be resolved" warnings for these, ensure your interpreter uses the environment where `langchain`, `langchain-community`, and `langchain-openai` are installed.

### Troubleshooting
- Import warnings/errors for LangChain modules:
  - Verify install: `python -c "import langchain, langchain_community, langchain_openai; print('ok')"`
  - Ensure your IDE uses the same interpreter/venv you installed into.
- FAISS install issues on Apple Silicon:
  - Use `faiss-cpu` (already declared). If build errors persist, upgrade pip/setuptools and try again.
- OpenAI auth errors:
  - Confirm `OPENAI_API_KEY` is set in the same shell/session running `python main.py`.

### License
MIT


