## Utility Agent System

quick system i threw together using gpt 5.1 (main.py, :261) because openwebui web search sucks and im too lazy to change it <br>
run with `uv run main.py`

Lightweight FastAPI + LangChain app that turns your local `OPENAI_API_KEY` into a polished Utility Agent System chat experience.

### Requirements
- Python 3.12+
- OpenAI API key available in the environment as `OPENAI_API_KEY`

### Setup
```bash
uv venv                 # optional but recommended
source .venv/bin/activate
pip install -e .
```

### Run the app
```bash
export OPENAI_API_KEY=sk-...
uvicorn main:app --reload
# visit http://localhost:8000
```

The frontend lives in `frontend/index.html`; the backend proxy is in `main.py` and exposes `/api/chat` for LangChain-powered conversations with Utility Agent System.

### DDGS Tooling
- Utility Agent System automatically calls a DuckDuckGo Search tool (powered by `ddgs`) whenever it needs live information.
- The frontend mimics ChatGPT: a collapsible sidebar keeps past chats, while the main column hosts the conversation composer.

### User Context Uploads
- Use the new **Context** button in the sidebar to upload UTF-8 text/markdown/code files (including `.docx`).
- Files are chunked into a FAISS vector store with OpenAI embeddings; on every prompt Utility Agent System retrieves the most relevant chunks and incorporates them into its answer.
- You can also hit the `/api/context` endpoint directly (GET for status, POST with `multipart/form-data` under the `files` field) to automate uploads.
