from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.agent import answer_question
from app.pipeline import build_and_push

app = FastAPI(title="code-to-graph")


class BuildRequest(BaseModel):
    repo_path: str


class AskRequest(BaseModel):
    question: str
    repo_path: str | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/build")
def build(req: BuildRequest):
    try:
        return build_and_push(req.repo_path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/ask")
def ask(req: AskRequest):
    try:
        answer = answer_question(req.question, repo_root=req.repo_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"question": req.question, "answer": answer}
