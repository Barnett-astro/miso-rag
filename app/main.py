from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
from app.rag import add_interview, search_interviews, ask_with_rag, get_stats
import uuid

app = FastAPI(title="MISO RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class InterviewIn(BaseModel):
    content: str
    merchant_id: str = ""
    industry: str = ""
    stage: str = ""
    emotion_score: int = 0
    tags: List[str] = []

class QuestionIn(BaseModel):
    question: str
    filter_tags: List[str] = []

class SearchIn(BaseModel):
    query: str
    n_results: int = 3

@app.get("/")
def root():
    return {"status": "ok", "message": "MISO RAG API 运行中"}

@app.get("/stats")
def stats():
    return get_stats()

@app.post("/upload")
def upload(data: InterviewIn):
    if not data.content.strip():
        raise HTTPException(status_code=400, detail="访谈内容不能为空")
    interview_id = str(uuid.uuid4())
    metadata = {
        "merchant_id":   data.merchant_id,
        "industry":      data.industry,
        "stage":         data.stage,
        "emotion_score": data.emotion_score,
        "tags":          ",".join(data.tags),
    }
    result = add_interview(interview_id, data.content, metadata)
    return result

@app.post("/search")
def search(data: SearchIn):
    if not data.query.strip():
        raise HTTPException(status_code=400, detail="搜索内容不能为空")
    results = search_interviews(data.query, data.n_results)
    return {"results": results}

@app.post("/ask")
def ask(data: QuestionIn):
    if not data.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")
    answer = ask_with_rag(data.question, data.filter_tags)
    return {"answer": answer}
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

app.mount("/static", StaticFiles(directory="."), name="static")

@app.get("/app")
def serve_frontend():
    return FileResponse("index.html")