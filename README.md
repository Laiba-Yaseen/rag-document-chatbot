# RAG Document Chatbot

Upload any PDF or text document and chat with it in natural language. Built with LangChain, ChromaDB, and Gemini — deployed as a FastAPI backend with a clean HTML/JS frontend.

## Features

- Upload PDF or TXT documents via API or web UI
- Automatic chunking, embedding, and storage in ChromaDB
- Multi-turn conversation with memory (remembers previous questions)
- Source attribution — shows which document section answered the query
- Supports multiple documents simultaneously
- Session-based chat isolation

## Tech Stack

- Python, FastAPI
- LangChain (RAG pipeline, conversation memory)
- Google Gemini API (embeddings + generation)
- ChromaDB (local vector store)
- HTML/CSS/JS (frontend)

## Project Structure

```
rag-document-chatbot/
├── main.py               # FastAPI app
├── rag_pipeline.py       # LangChain RAG logic
├── vector_store.py       # ChromaDB management
├── frontend/
│   └── index.html        # Chat UI
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

Create `.env`:
```
GEMINI_API_KEY=your_gemini_api_key
```

## Run

```bash
uvicorn main:app --reload
```

Open `http://localhost:8000` in your browser.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/upload` | Upload a document |
| POST | `/chat` | Send a message |
| GET | `/sessions` | List active sessions |
| DELETE | `/session/{id}` | Clear a session |

## Example

```bash
# Upload a document
curl -X POST http://localhost:8000/upload -F "file=@contract.pdf"

# Chat with it
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "abc123", "question": "What are the payment terms?"}'
```

**Response:**
```json
{
  "answer": "The payment terms specify net-30 days from invoice date...",
  "sources": ["contract.pdf — Page 4, Section 3.2"]
}
```

## License

MIT
