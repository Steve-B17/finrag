"""Baseline vs FinRAG benchmark. Stop uvicorn first.
Usage: python -m scripts.evaluate [--limit N] [--skip-ragas] [--rebuild-baseline] [--sleep S]"""
import argparse
import json
import math
import statistics as stats
import time
from datetime import datetime, timezone

import fitz
import mlflow
from qdrant_client import QdrantClient, models as qm

from app.config import BASE, settings
from app.services.generator import answer_question
from app.services.retriever import Chunk, Retrieval, retrieve
from app.state import scroll_payloads, state
from .common import boot, judge_llm, with_retry

PARAMS = {
    "baseline": {"label": "Baseline RAG", "chunking": "fixed 1000 chars/100 overlap, tables not preserved",
                 "search": "dense only (bge-small)", "rerank": "none", "metadata_router": "off"},
    "finrag": {"label": "FinRAG (Hybrid + Reranker)", "chunking": "table-aware markdown + paragraph packing",
               "search": "hybrid dense+BM25 RRF top-15", "rerank": "cross-encoder -> top-5",
               "metadata_router": "on"},
}


def build_baseline(rebuild: bool) -> QdrantClient:
    """Naive index from the same PDFs: fixed-size text chunks, dense vectors only."""
    client = QdrantClient(path=str(settings.data_dir / "qdrant_baseline"))
    if client.collection_exists("baseline"):
        if not rebuild and client.count("baseline").count > 0:
            return client
        client.delete_collection("baseline")
    client.create_collection("baseline", vectors_config=qm.VectorParams(size=384, distance=qm.Distance.COSINE))
    uploads = settings.data_dir / "uploads"
    docs = {(p["company"], p["fiscal_year"], p["source_file"])
            for p in scroll_payloads(["company", "fiscal_year", "source_file"])}
    n = 0
    for company, fy, src in sorted(docs):
        f = next((f for f in uploads.iterdir() if f.name.endswith("_" + src)), None)
        if f is None:
            print(f"[warn] {src} not found in uploads; skipped in baseline")
            continue
        payloads = []
        with fitz.open(f) as doc:
            for pno, page in enumerate(doc, 1):
                t = page.get_text()
                for i in range(0, len(t), 900):
                    if len(t[i:i + 1000].strip()) >= 50:
                        payloads.append({"company": company, "company_key": company.strip().lower(),
                                         "fiscal_year": fy, "page_number": pno, "chunk_type": "text",
                                         "source_file": src, "text": t[i:i + 1000]})
        for i in range(0, len(payloads), 64):
            part = payloads[i:i + 64]
            vecs = list(state.dense.embed([p["text"] for p in part], batch_size=64))
            client.upsert("baseline", [qm.PointStruct(id=n + j, vector=v.tolist(), payload=p)
                                       for j, (v, p) in enumerate(zip(vecs, part))])
            n += len(part)
        print(f"baseline indexed {src}: {len(payloads)} chunks")
    return client


def baseline_search(client: QdrantClient, query: str) -> Retrieval:
    t = time.perf_counter()
    v = next(iter(state.dense.query_embed(query))).tolist()
    pts = client.query_points("baseline", query=v, limit=settings.final_k, with_payload=True).points
    return Retrieval([Chunk(str(p.id), p.payload["text"], p.payload) for p in pts], {},
                     (time.perf_counter() - t) * 1000, 0.0)


def rank_of(chunks: list[Chunk], item: dict) -> int | None:
    gold = item["gold_page"] if isinstance(item["gold_page"], list) else [item["gold_page"]]
    for i, c in enumerate(chunks, 1):
        p = c.payload
        if (p["company_key"], p["fiscal_year"]) == (item["company"].strip().lower(), item["fiscal_year"]) \
                and p["page_number"] in gold:
            return i
    return None


def run_pipeline(items, fetch, sleep):
    rows = []
    for i, it in enumerate(items, 1):
        r = fetch(it["question"])
        try:
            resp = with_retry(lambda: answer_question(it["question"], r))
            ans, llm_ms = resp.answer, resp.latency_ms.llm
        except Exception as e:
            print(f"[warn] generation failed: {e}")
            ans, llm_ms = "", 0.0
        rows.append({"question": it["question"], "reference": it["ground_truth"], "rank": rank_of(r.chunks, it),
                     "contexts": [c.text for c in r.chunks], "answer": ans,
                     "retrieval_ms": r.retrieval_ms, "rerank_ms": r.rerank_ms, "llm_ms": llm_ms})
        print(f"  [{i}/{len(items)}] rank={rows[-1]['rank']}")
        time.sleep(sleep)
    return rows


def summarize(rows) -> dict:
    n, m = len(rows), stats.mean
    return {"hit_rate_at_5": sum(r["rank"] is not None for r in rows) / n,
            "mrr_at_5": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
            "latency_ms": {"retrieval": m(r["retrieval_ms"] for r in rows),
                           "rerank": m(r["rerank_ms"] for r in rows), "llm": m(r["llm_ms"] for r in rows),
                           "total": m(r["retrieval_ms"] + r["rerank_ms"] + r["llm_ms"] for r in rows)}}


def ragas_scores(rows) -> dict:
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextRecall
    from ragas.run_config import RunConfig
    ok = [r for r in rows if r["answer"]]
    ds = EvaluationDataset(samples=[SingleTurnSample(
        user_input=r["question"], retrieved_contexts=r["contexts"], response=r["answer"],
        reference=r["reference"]) for r in ok])
    df = evaluate(ds, metrics=[LLMContextRecall(), Faithfulness()], llm=LangchainLLMWrapper(judge_llm()),
                  run_config=RunConfig(max_workers=2, timeout=240, max_retries=6)).to_pandas()
    out = {}
    for key, col in (("context_recall", "context_recall"), ("faithfulness", "faithfulness")):
        v = float(df[col].mean(skipna=True))
        out[key] = None if math.isnan(v) else v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--skip-ragas", action="store_true")
    ap.add_argument("--rebuild-baseline", action="store_true")
    ap.add_argument("--sleep", type=float, default=2.0)
    a = ap.parse_args()
    dataset_path = settings.data_dir / "eval_dataset.json"
    try:
        dataset_text = dataset_path.read_text(encoding="utf-8")
    except OSError as e:
        ap.error(f"cannot read {dataset_path}: {e}")
    if not dataset_text.strip():
        ap.error(f"{dataset_path} is empty; generate it with `python -m scripts.make_dataset --n 20`.")
    try:
        raw = json.loads(dataset_text)
    except json.JSONDecodeError as e:
        ap.error(f"{dataset_path} is not valid JSON (line {e.lineno}, column {e.colno}): {e.msg}")
    items = raw.get("questions") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        ap.error(f"{dataset_path} must contain a JSON list or an object with a 'questions' list.")
    if not items:
        ap.error(f"{dataset_path} contains no questions; generate them with `python -m scripts.make_dataset --n 20`.")
    items = items[:a.limit] if a.limit else items
    boot()
    bclient = build_baseline(a.rebuild_baseline)
    fetchers = {"baseline": lambda q: baseline_search(bclient, q), "finrag": lambda q: retrieve(q)}
    pipelines, per_q = {}, {}
    for key, fetch in fetchers.items():
        print(f"== {PARAMS[key]['label']} ==")
        rows = run_pipeline(items, fetch, a.sleep)
        s = {"label": PARAMS[key]["label"], **summarize(rows), "context_recall": None, "faithfulness": None}
        if not a.skip_ragas:
            try:
                s.update(ragas_scores(rows))
            except Exception as e:
                print(f"[warn] Ragas failed for {key}: {e}")
        pipelines[key], per_q[key] = s, rows
    result = {"generated_at": datetime.now(timezone.utc).isoformat(), "n_questions": len(items),
              "judge": f"{settings.llm_provider}:{settings.groq_model if settings.llm_provider == 'groq' else settings.gemini_model}",
              "pipelines": pipelines,
              "per_question": [{"question": it["question"], "expected_answer": it["ground_truth"],
                                "company": it.get("company"), "fiscal_year": it.get("fiscal_year"),
                                "source_file": it.get("source_file"), "gold_page": it["gold_page"],
                                "baseline_rank": per_q["baseline"][i]["rank"],
                                "finrag_rank": per_q["finrag"][i]["rank"],
                                "baseline_answer": per_q["baseline"][i]["answer"],
                                "finrag_answer": per_q["finrag"][i]["answer"]}
                               for i, it in enumerate(items)]}
    out = settings.data_dir / "eval_results.json"
    out.write_text(json.dumps(result, indent=2))

    mlflow.set_tracking_uri((BASE / "mlruns").as_uri())
    mlflow.set_experiment("FinRAG")
    for key, s in pipelines.items():
        with mlflow.start_run(run_name=key):
            mlflow.log_params({k: v for k, v in PARAMS[key].items()} | {"n_questions": len(items)})
            flat = {k: s[k] for k in ("hit_rate_at_5", "mrr_at_5", "context_recall", "faithfulness")}
            flat |= {f"latency_{k}_ms": v for k, v in s["latency_ms"].items()}
            mlflow.log_metrics({k: v for k, v in flat.items() if v is not None})
            mlflow.log_artifact(str(out))
    print(f"\nSaved {out}")
    for k in ("hit_rate_at_5", "mrr_at_5", "context_recall", "faithfulness"):
        print(f"{k:15} baseline={pipelines['baseline'][k]}  finrag={pipelines['finrag'][k]}")


if __name__ == "__main__":
    main()
