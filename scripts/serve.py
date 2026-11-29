"""Web API server for the College Agent (FastAPI). Run: python scripts/serve.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from rag.vector_db import ChromaStore
from rag.retrieval import search
from rag.generation import generate

app = FastAPI(title="College Agent API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

store = ChromaStore()

class AskRequest(BaseModel):
    question: str
    role: str = "student"
    user_id: str = ""

@app.get("/", response_class=HTMLResponse)
def home():
    html_path = os.path.join(ROOT, "web", "index.html")
    if os.path.exists(html_path):
        return open(html_path, encoding="utf-8").read()
    return "<h1>College Agent API</h1><p>POST /ask with {question, role, user_id}</p>"

@app.post("/ask")
def ask(req: AskRequest):
    # Input validation
    if not req.question or not req.question.strip():
        return {"answer": "Please provide a question.", "sources": []}
    if len(req.question) > 1000:
        return {"answer": "Question too long (max 1000 characters).", "sources": []}
    if req.role not in ("student", "faculty", "admin", "public"):
        req.role = "student"
    hits = search(store, req.question, user_role=req.role, user_id=req.user_id)
    result = generate(req.question, hits, role=req.role)
    return {"answer": result["answer"], "sources": result["sources"]}

@app.get("/health")
def health():
    return {"status": "ok", "collections": ["academics", "notices", "exams", "student_records", "admin", "external_wikipedia"]}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)