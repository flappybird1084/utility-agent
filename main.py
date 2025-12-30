from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Literal

from io import BytesIO

import markdown
from ddgs import DDGS
from docx import Document
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field, model_validator

app = FastAPI(title="GPT-5.1 Chat Playground")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_TEMPERATURE = 0.2
MAX_TOOL_CALLS = 2
TEXT_SPLITTER = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)
VECTOR_STORE: FAISS | None = None
CONTEXT_FILES: set[str] = set()


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str

    @model_validator(mode="after")
    def ensure_content(self) -> "ChatMessage":
        if not self.content.strip():
            raise ValueError("Message content cannot be empty.")
        return self


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    temperature: float | None = Field(
        default=None, ge=0.0, le=2.0, description="Optional override per request"
    )
    rag_top_k: int = Field(
        default=3, ge=1, le=10, description="Number of RAG context results to retrieve"
    )
    web_search_results: int = Field(
        default=4, ge=1, le=10, description="Number of web search results to retrieve"
    )


class SourceInfo(BaseModel):
    title: str
    url: str
    snippet: str


class ContextInfo(BaseModel):
    filename: str
    content: str


class ChatResponse(BaseModel):
    reply: str
    sources: list[SourceInfo] = Field(default_factory=list)
    context: list[ContextInfo] = Field(default_factory=list)


class ContextResponse(BaseModel):
    files: list[str]


def _to_langchain_messages(messages: list[ChatMessage]):
    """Convert API-friendly payload into LangChain messages."""
    role_map = {
        "system": SystemMessage,
        "user": HumanMessage,
        "assistant": AIMessage,
    }
    return [role_map[msg.role](content=msg.content) for msg in messages]


def _get_index_file() -> Path:
    return Path(__file__).parent / "frontend" / "index.html"


def _run_ddgs_search(query: str, max_results: int, region: str = "wt-wt") -> list[dict]:
    with DDGS() as ddgs:
        return list(
            ddgs.text(
                query=query,
                region=region,
                safesearch="moderate",
                max_results=max_results,
            )
        )


@tool("ddgs_web_search")
def ddgs_search_tool(query: str, max_results: int = 4) -> str:
    """Use DuckDuckGo to fetch up-to-date web results. Provide a detailed query."""
    max_results = max(
        1, min(int(max_results), 10)
    )  # Updated max to 10 based on new field constraint
    rows = _run_ddgs_search(query=query, max_results=max_results, region="wt-wt")
    if not rows:
        return "No DuckDuckGo results found."

    chunks = []
    for idx, item in enumerate(rows[:max_results], start=1):
        title = item.get("title") or "Untitled result"
        url = item.get("href") or item.get("url") or "Unknown URL"
        snippet = item.get("body") or item.get("snippet") or "No summary provided."
        chunks.append(f"{idx}. {title}\nURL: {url}\nSummary: {snippet}")
    return "\n\n".join(chunks)


DDGS_SEARCH_TOOL = ddgs_search_tool


def _read_uploaded_text(uploaded: UploadFile, raw_bytes: bytes) -> str:
    filename = (uploaded.filename or "").lower()
    is_docx = filename.endswith(".docx") or uploaded.content_type in {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/msword",
    }

    if is_docx:
        try:
            document = Document(BytesIO(raw_bytes))
            text = "\n".join(paragraph.text for paragraph in document.paragraphs)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"{uploaded.filename} could not be parsed as DOCX.",
            ) from exc
    else:
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"{
                    uploaded.filename
                } is not UTF-8 text. Convert it before uploading.",
            ) from exc

    return text


def _ingest_documents(docs):
    """Add documents to the global FAISS store."""
    global VECTOR_STORE
    if not docs:
        return

    if VECTOR_STORE is None:
        embeddings = OpenAIEmbeddings()
        VECTOR_STORE = FAISS.from_documents(docs, embeddings)
    else:
        VECTOR_STORE.add_documents(docs)


def _build_context_snippet(query: str, top_k: int = 3) -> str | None:
    """Retrieve relevant uploaded context for the latest user query."""
    if VECTOR_STORE is None or not query.strip():
        return None

    retriever = VECTOR_STORE.as_retriever(search_kwargs={"k": top_k})
    docs = retriever.invoke(query)
    if not docs:
        return None

    segments = []
    for idx, doc in enumerate(docs, start=1):
        source = doc.metadata.get("filename", "upload")
        cleaned = doc.page_content.strip().replace("\n", " ")
        segments.append(f"{idx}. ({source}) {cleaned}")

    return (
        "Relevant user-provided context:\n"
        + "\n".join(segments)
        + "\nAlways cite this when referencing the uploaded files."
    )


@app.get("/", response_class=FileResponse)
async def read_index():
    index_file = _get_index_file()
    if not index_file.exists():
        raise HTTPException(status_code=500, detail="Frontend not found.")
    return FileResponse(index_file)


@app.get("/api/context", response_model=ContextResponse)
async def list_context():
    return ContextResponse(files=sorted(CONTEXT_FILES))


@app.post("/api/context", response_model=ContextResponse)
async def upload_context(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    docs_to_add = []
    recorded_files: list[str] = []

    for uploaded in files:
        raw_bytes = await uploaded.read()
        if not raw_bytes:
            continue
        text = _read_uploaded_text(uploaded, raw_bytes)

        if not text.strip():
            continue

        split_docs = TEXT_SPLITTER.create_documents(
            [text],
            metadatas=[{"filename": uploaded.filename}],
        )
        docs_to_add.extend(split_docs)
        recorded_files.append(uploaded.filename)

    if not docs_to_add:
        raise HTTPException(status_code=400, detail="No usable text found in uploads.")

    try:
        await asyncio.to_thread(_ingest_documents, docs_to_add)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    CONTEXT_FILES.update(recorded_files)
    return ContextResponse(files=sorted(CONTEXT_FILES))


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    api_key = os.getenv(API_KEY_ENV)
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail=f"Missing {API_KEY_ENV}. Set it before starting the server.",
        )

    if not request.messages:
        raise HTTPException(status_code=400, detail="No messages provided.")

    temperature = request.temperature or DEFAULT_TEMPERATURE
    chat_model = ChatOpenAI(model="gpt-5.1", temperature=temperature)

    # Create a custom search tool that uses the request parameters
    def create_search_tool_with_params(web_search_results):
        @tool("ddgs_web_search_with_params")
        def search_tool(query: str, max_results: int = 4) -> str:
            """Use DuckDuckGo to fetch up-to-date web results. Provide a detailed query."""
            # Use the request's web_search_results value
            actual_max_results = max(1, min(int(web_search_results), 10))
            rows = _run_ddgs_search(
                query=query, max_results=actual_max_results, region="wt-wt"
            )
            if not rows:
                return "No DuckDuckGo results found."

            chunks = []
            for idx, item in enumerate(rows[:actual_max_results], start=1):
                title = item.get("title") or "Untitled result"
                url = item.get("href") or item.get("url") or "Unknown URL"
                snippet = (
                    item.get("body") or item.get("snippet") or "No summary provided."
                )
                chunks.append(f"{idx}. {title}\nURL: {url}\nSummary: {snippet}")
            return "\n\n".join(chunks)

        return search_tool

    # Create the tool with the current request's parameters
    search_tool_with_params = create_search_tool_with_params(request.web_search_results)
    llm_with_tools = chat_model.bind_tools([search_tool_with_params])
    messages = _to_langchain_messages(request.messages)

    # Capture RAG context before adding it to messages
    rag_context = []
    last_user = next(
        (msg for msg in reversed(messages) if isinstance(msg, HumanMessage)), None
    )
    if last_user:
        context_snippet = await asyncio.to_thread(
            _build_context_snippet, last_user.content, request.rag_top_k
        )
        if context_snippet:
            # Extract context information for the response
            # Parse the context snippet to extract filename and content
            if "Relevant user-provided context:" in context_snippet:
                context_parts = context_snippet.split("\n")
                for part in context_parts:
                    if part.strip().startswith(tuple(f"{i}." for i in range(1, 10))):
                        # Format: "1. (filename.txt) content here"
                        if "(" in part and ")" in part:
                            filename_start = part.find("(") + 1
                            filename_end = part.find(")")
                            filename = part[filename_start:filename_end]

                            content_start = filename_end + 2  # Skip ") "
                            content = part[content_start:].strip()

                            rag_context.append(
                                ContextInfo(filename=filename, content=content)
                            )

            messages.append(SystemMessage(content=context_snippet))

    # Track sources from tool calls
    all_tool_results = []

    try:
        ai_message = await llm_with_tools.ainvoke(messages)
        tool_runs = 0

        while ai_message.tool_calls and tool_runs < MAX_TOOL_CALLS:
            tool_runs += 1
            messages.append(ai_message)
            tool_messages: list[ToolMessage] = []

            for call in ai_message.tool_calls:
                # Use the tool with the request parameters
                tool_result = await asyncio.to_thread(
                    search_tool_with_params.invoke, call.get("args", {})
                )
                all_tool_results.append(tool_result)

                tool_messages.append(
                    ToolMessage(content=str(tool_result), tool_call_id=call["id"])
                )

            if tool_messages:
                messages.extend(tool_messages)
            ai_message = await llm_with_tools.ainvoke(messages)

    except Exception as exc:  # pragma: no cover - surfaces upstream errors
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    # Extract sources from tool results
    sources = []
    for result in all_tool_results:
        # Parse the result to extract source information
        lines = result.split("\n\n")
        for line in lines:
            if line.strip().startswith(
                ("1.", "2.", "3.", "4.", "5.", "6.", "7.", "8.", "9.", "10.")
            ):
                # Extract title, URL, and snippet from the result format
                parts = line.split("\n")
                if len(parts) >= 3:
                    # Format: "1. Title\nURL: http://example.com\nSummary: Some text"
                    title_part = parts[0]
                    url_part = parts[1] if parts[1].startswith("URL:") else None
                    snippet_part = (
                        parts[2]
                        if len(parts) > 2 and parts[2].startswith("Summary:")
                        else None
                    )

                    # Extract just the title without the number
                    title = (
                        title_part.split(". ", 1)[1]
                        if ". " in title_part
                        else title_part
                    )
                    # Extract URL without "URL: " prefix
                    url = (
                        url_part.split("URL: ", 1)[1]
                        if url_part and "URL: " in url_part
                        else ""
                    )
                    # Extract snippet without "Summary: " prefix
                    snippet = (
                        snippet_part.split("Summary: ", 1)[1]
                        if snippet_part and "Summary: " in snippet_part
                        else ""
                    )

                    if url:  # Only add if we have a URL
                        sources.append(
                            SourceInfo(
                                title=title.strip(),
                                url=url.strip(),
                                snippet=snippet.strip(),
                            )
                        )

    # Convert the AI response to HTML using markdown
    html_reply = markdown.markdown(
        ai_message.content, extensions=["extra", "codehilite"]
    )

    return ChatResponse(reply=html_reply, sources=sources, context=rag_context)


def main():
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    main()
