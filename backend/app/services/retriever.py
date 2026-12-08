"""Metadata query router + two-stage retrieval (hybrid RRF -> cross-encoder rerank)."""
import math
import re
from dataclasses import dataclass, field
from time import perf_counter

from qdrant_client import models as qm

from ..config import settings
from ..state import scroll_payloads, state

STOP = {"inc", "ltd", "limited", "corp", "corporation", "co", "company", "the", "and", "plc", "of"}


@dataclass
class Chunk:
    id: str
    text: str
    payload: dict
    rerank_score: float = 0.0


@dataclass
class Retrieval:
    chunks: list[Chunk]
    filters: dict
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0


def get_registry() -> dict[str, dict]:
    """{company_key: {"name": str, "years": set[int]}} (cached until next ingest)."""
    if state.registry is None:
        reg: dict = {}
        for p in scroll_payloads(["company", "company_key", "fiscal_year"]):
            e = reg.setdefault(p["company_key"], {"name": p["company"], "years": set()})
            e["years"].add(p["fiscal_year"])
        state.registry = reg
    return state.registry


def _aliases(key: str) -> set[str]:
    toks = [t for t in re.findall(r"[a-z0-9]+", key) if t not in STOP]
    al = {key}
    if key == "nvidia":
        al.add("nvdia")
    if toks and len(toks[0]) >= 3:
        al.add(toks[0])
    if len(toks) >= 3:
        al.add("".join(t[0] for t in toks))  # e.g. "tata consultancy services" -> "tcs"
    return al


def route_query(query: str) -> dict:
    """Extract company/fiscal_year filters from natural language, validated against the index."""
    q = query.lower()
    reg = get_registry()
    companies = [k for k, _ in reg.items()
                 if any(re.search(rf"\b{re.escape(a)}\b", q) for a in _aliases(k))]
    cand = set()
    for m in re.finditer(r"\b(?:fy|fiscal(?: year)?)\s*['-]?\s*(20\d{2}|\d{2})\b|\b(20\d{2})\b", q):
        y = int(m.group(1) or m.group(2))
        cand.add(2000 + y if y < 100 else y)
    pool = set().union(*(reg[c]["years"] for c in (companies or reg))) if reg else set()
    years = sorted(cand & pool)  # ignore years we don't hold -> avoid empty results
    return {"companies": companies, "fiscal_years": years}


def _filter(company_key: str | None, years: list[int]) -> qm.Filter | None:
    must = []
    if company_key:
        must.append(qm.FieldCondition(key="company_key", match=qm.MatchValue(value=company_key)))
    if years:
        must.append(qm.FieldCondition(key="fiscal_year", match=qm.MatchAny(any=years)))
    return qm.Filter(must=must) if must else None


def _hybrid(query: str, flt, limit: int) -> list:
    d = next(iter(state.dense.query_embed(query))).tolist()
    s = next(iter(state.sparse.query_embed(query)))
    sv = qm.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())
    with state.lock:
        res = state.qdrant.query_points(
            settings.collection,
            prefetch=[qm.Prefetch(query=d, using="dense", limit=limit * 2, filter=flt),
                      qm.Prefetch(query=sv, using="sparse", limit=limit * 2, filter=flt)],
            query=qm.FusionQuery(fusion=qm.Fusion.RRF),
            limit=limit, with_payload=True)
    return res.points


def retrieve(query: str, companies: list[str] | None = None,
             years: list[int] | None = None) -> Retrieval:
    routed = route_query(query)
    keys = [c.strip().lower() for c in companies] if companies else routed["companies"]
    yrs = years or routed["fiscal_years"]
    k, final_k = settings.candidates_k, settings.final_k

    t0 = perf_counter()  # Stage 1: hybrid search (per-company when comparing, for balanced coverage)
    if len(keys) > 1:
        per = math.ceil(k / len(keys))
        pts = [p for key in keys for p in _hybrid(query, _filter(key, yrs), per)]
    else:
        pts = _hybrid(query, _filter(keys[0] if keys else None, yrs), k)
    retrieval_ms = (perf_counter() - t0) * 1000
    if not pts:
        return Retrieval([], {"companies": keys, "fiscal_years": yrs}, retrieval_ms)

    t1 = perf_counter()  # Stage 2: ONNX cross-encoder rerank
    scores = list(state.reranker.rerank(query, [p.payload["text"] for p in pts]))
    rerank_ms = (perf_counter() - t1) * 1000
    ranked = sorted((Chunk(str(p.id), p.payload["text"], p.payload, float(s))
                     for p, s in zip(pts, scores)), key=lambda c: -c.rerank_score)

    top = ranked[:final_k]
    if len(keys) > 1:  # guarantee every compared company appears in the final context
        best, seen = [], set()
        for c in ranked:
            if c.payload["company_key"] not in seen and len(best) < final_k:
                best.append(c); seen.add(c.payload["company_key"])
        top = sorted(best + [c for c in ranked if c not in best][:final_k - len(best)],
                     key=lambda c: -c.rerank_score)
    return Retrieval(top, {"companies": keys, "fiscal_years": yrs}, retrieval_ms, rerank_ms)
