import json
import shutil
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from qdrant_client import models as qm

from .config import settings
from .schemas import FinRAGResponse, QueryRequest
from .services.generator import answer_question
from .services.ingest import ingest_pdf
from .services.retriever import retrieve
from .state import load_all, scroll_payloads, state

JOBS: dict[str, dict] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    (settings.data_dir / "uploads").mkdir(parents=True, exist_ok=True)
    await run_in_threadpool(load_all)  # models load once, stay cached in RAM
    yield


app = FastAPI(title="FinRAG", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                   allow_methods=["*"], allow_headers=["*"])


def _run_ingest(job_id: str, path, company: str, fy: int, name: str):
    try:
        JOBS[job_id].update(status="running")
        JOBS[job_id].update(status="done", **ingest_pdf(path, company, fy, name, job_id))
    except Exception as e:  # surfaced to the UI via /api/ingest/{job_id}
        JOBS[job_id].update(status="failed", error=str(e))


@app.get("/api/health")
async def health():
    return {"status": "ok", "llm_provider": settings.llm_provider}


@app.post("/api/ingest", status_code=202)
async def ingest(background: BackgroundTasks, file: UploadFile = File(...),
                 company: str = Form(...), fiscal_year: int = Form(...)):
    filename = Path(file.filename or "").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    job_id = uuid4().hex
    dest = settings.data_dir / "uploads" / f"{job_id}_{filename}"
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    JOBS[job_id] = {"status": "queued", "company": company, "fiscal_year": fiscal_year}
    background.add_task(_run_ingest, job_id, dest, company.strip(), fiscal_year, filename)
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/ingest/{job_id}")
async def ingest_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "Unknown job")
    return JOBS[job_id]


@app.get("/api/documents")
async def documents():
    rows = await run_in_threadpool(
        scroll_payloads, ["company", "fiscal_year", "chunk_type", "source_file"])
    agg: dict = defaultdict(lambda: {"table_chunks": 0, "text_chunks": 0})
    for p in rows:
        a = agg[(p["company"], p["fiscal_year"], p["source_file"])]
        a[f"{p['chunk_type']}_chunks"] += 1
    docs = [{"company": c, "fiscal_year": y, "source_file": s,
             "chunks": v["table_chunks"] + v["text_chunks"], **v}
            for (c, y, s), v in sorted(agg.items())]
    return {"documents": docs, "total_chunks": len(rows)}


@app.delete("/api/documents")
async def delete_document(company: str, fiscal_year: int, source_file: str):
    if not company.strip() or not source_file or Path(source_file).name != source_file:
        raise HTTPException(400, "A company and a file name are required")
    document_filter = qm.Filter(must=[
        qm.FieldCondition(key="company_key", match=qm.MatchValue(value=company.strip().lower())),
        qm.FieldCondition(key="fiscal_year", match=qm.MatchValue(value=fiscal_year)),
        qm.FieldCondition(key="source_file", match=qm.MatchValue(value=source_file)),
    ])
    with state.lock:
        rows = scroll_payloads(["upload_id"], document_filter)
        if not rows:
            raise HTTPException(404, "Report not found")
        state.qdrant.delete(
            settings.collection, points_selector=qm.FilterSelector(filter=document_filter), wait=True)
        state.registry = None

    upload_ids = {row["upload_id"] for row in rows if row.get("upload_id")}
    uploads = settings.data_dir / "uploads"
    deleted_files = 0
    for upload_id in upload_ids:
        path = uploads / f"{upload_id}_{source_file}"
        if path.is_file():
            path.unlink()
            deleted_files += 1

    warning = None
    if not upload_ids and uploads.exists():
        legacy_files = [p for p in uploads.iterdir()
                        if p.is_file() and p.name.endswith(f"_{source_file}")]
        if len(legacy_files) == 1:
            legacy_files[0].unlink()
            deleted_files = 1
        elif len(legacy_files) > 1:
            warning = "Report was removed from search, but its original file could not be identified unambiguously."
    return {"deleted": True, "files_deleted": deleted_files, "warning": warning}


@app.post("/api/query", response_model=FinRAGResponse)
async def query(req: QueryRequest):
    try:
        r = await run_in_threadpool(retrieve, req.query, req.companies, req.fiscal_years)
        return await run_in_threadpool(answer_question, req.query, r)
    except Exception as e:
        raise HTTPException(502, f"Query failed: {e}")


@app.get("/api/metrics")
async def metrics():
    p = settings.data_dir / "eval_results.json"
    if not p.exists():
        return {"available": False, "detail": "Run `python -m scripts.evaluate` first."}
    return {"available": True, **json.loads(p.read_text())}
