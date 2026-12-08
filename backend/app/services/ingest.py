"""Table-aware PDF ingestion: narrative via PyMuPDF, tables via pdfplumber (never split)."""
import re
from pathlib import Path
from uuid import uuid4

import fitz  # pymupdf
import pdfplumber
from qdrant_client import models as qm

from ..config import settings
from ..state import state


def table_to_markdown(rows: list[list]) -> str | None:
    rows = [[(c or "").replace("\n", " ").replace("|", "/").strip() for c in r] for r in rows or []]
    rows = [r for r in rows if any(r)]
    if len(rows) < 2 or max(len(r) for r in rows) < 2:
        return None
    w = max(len(r) for r in rows)
    rows = [r + [""] * (w - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * w]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _inside(block: tuple, bbox: tuple) -> bool:
    cx, cy = (block[0] + block[2]) / 2, (block[1] + block[3]) / 2
    return bbox[0] - 2 <= cx <= bbox[2] + 2 and bbox[1] - 2 <= cy <= bbox[3] + 2


def _pack(paras: list[str], limit: int) -> list[str]:
    """Greedy paragraph packing with one-paragraph overlap."""
    out, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) + 2 > limit:
            out.append(cur)
            cur = cur.split("\n\n")[-1][:300] + "\n\n" + p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        out.append(cur)
    return out


def parse_pdf(path: Path, company: str, fiscal_year: int, source_file: str,
              upload_id: str | None = None) -> list[dict]:
    chunks: list[dict] = []

    def add(page: int, kind: str, body: str):
        header = f"[{company} | FY{fiscal_year} | Page {page} | {kind}]"
        chunk = {
            "company": company, "company_key": company.strip().lower(),
            "fiscal_year": fiscal_year, "page_number": page, "chunk_type": kind,
            "source_file": source_file, "text": f"{header}\n{body}",
        }
        if upload_id:
            chunk["upload_id"] = upload_id
        chunks.append(chunk)

    with fitz.open(path) as doc, pdfplumber.open(path) as plumb:
        for pno, (fpage, ppage) in enumerate(zip(doc, plumb.pages), start=1):
            tables = []
            for t in ppage.find_tables():
                md = table_to_markdown(t.extract())
                if md:
                    tables.append((t.bbox, md))
            blocks = sorted((b for b in fpage.get_text("blocks") if b[6] == 0),
                            key=lambda b: (round(b[1]), b[0]))
            narrative = []  # (y_top, text) excluding text that lives inside tables
            for b in blocks:
                if any(_inside(b, bb) for bb, _ in tables):
                    continue
                txt = re.sub(r"[ \t]+", " ", b[4]).strip()
                if len(txt) > 2:
                    narrative.append((b[1], txt))
            for bbox, md in tables:  # whole table = one chunk, prefixed by nearest heading above
                above = [t for y, t in narrative if y < bbox[1]]
                ctx = above[-1].replace("\n", " ")[:200] if above else ""
                add(pno, "table", (f"Context: {ctx}\n\n" if ctx else "") + md)
            for body in _pack([t for _, t in narrative], settings.chunk_chars):
                add(pno, "text", body)
    return chunks


def index_chunks(chunks: list[dict], batch: int = 32) -> int:
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        texts = [c["text"] for c in part]
        dense = list(state.dense.embed(texts, batch_size=batch))
        sparse = list(state.sparse.embed(texts, batch_size=batch))
        points = [
            qm.PointStruct(
                id=str(uuid4()),
                vector={"dense": d.tolist(),
                        "sparse": qm.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())},
                payload=c)
            for c, d, s in zip(part, dense, sparse)
        ]
        with state.lock:
            state.qdrant.upsert(settings.collection, points)
    return len(chunks)


def ingest_pdf(path: Path, company: str, fiscal_year: int, source_file: str,
               upload_id: str | None = None) -> dict:
    chunks = parse_pdf(path, company, fiscal_year, source_file, upload_id)
    if not chunks:
        raise ValueError("No extractable text found (scanned PDF? OCR is out of scope on CPU).")
    old = qm.Filter(must=[
        qm.FieldCondition(key="company_key", match=qm.MatchValue(value=company.strip().lower())),
        qm.FieldCondition(key="fiscal_year", match=qm.MatchValue(value=fiscal_year)),
        qm.FieldCondition(key="source_file", match=qm.MatchValue(value=source_file)),
    ])
    with state.lock:  # idempotent re-ingest
        state.qdrant.delete(settings.collection, points_selector=qm.FilterSelector(filter=old))
    n = index_chunks(chunks)
    state.registry = None  # invalidate query-router cache
    return {"chunks": n, "tables": sum(c["chunk_type"] == "table" for c in chunks)}
