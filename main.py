from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uuid
import os
import tempfile
from rag_pipeline import RAGPipeline
from vector_store import VectorStoreManager

app = FastAPI(title="RAG Document Chatbot", version="1.0.0")

vector_manager = VectorStoreManager()
sessions: dict[str, RAGPipeline] = {}


class ChatRequest(BaseModel):
    session_id: str
    question: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    session_id: str


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open("frontend/index.html") as f:
        return f.read()


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload and index a document into ChromaDB."""
    allowed = ["application/pdf", "text/plain"]
    if file.content_type not in allowed:
        raise HTTPException(status_code=400, detail="Only PDF and TXT files supported.")

    contents = await file.read()
    suffix = ".pdf" if file.content_type == "application/pdf" else ".txt"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        doc_id = vector_manager.add_document(tmp_path, filename=file.filename)
        return {"message": "Document indexed successfully", "doc_id": doc_id, "filename": file.filename}
    finally:
        os.unlink(tmp_path)


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat with uploaded documents using RAG."""
    session_id = request.session_id

    if session_id not in sessions:
        sessions[session_id] = RAGPipeline(vector_manager)

    pipeline = sessions[session_id]
    result = pipeline.query(request.question)

    return ChatResponse(
        answer=result["answer"],
        sources=result["sources"],
        session_id=session_id
    )


@app.post("/new-session")
async def new_session():
    """Create a new chat session."""
    session_id = str(uuid.uuid4())[:8]
    sessions[session_id] = RAGPipeline(vector_manager)
    return {"session_id": session_id}


@app.get("/sessions")
async def list_sessions():
    return {"active_sessions": list(sessions.keys()), "count": len(sessions)}


@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    if session_id in sessions:
        del sessions[session_id]
        return {"message": f"Session {session_id} cleared"}
    raise HTTPException(status_code=404, detail="Session not found")
