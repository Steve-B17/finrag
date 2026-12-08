"""Synthesize an eval set from your indexed reports. Stop uvicorn first.
Usage: python -m scripts.make_dataset --n 20"""
import argparse
import json
import random
import re
import time

from app.config import settings
from app.state import scroll_payloads
from .common import boot, chat_json, with_retry

SYS = ("You write evaluation questions for a financial-report QA system. Given a passage from an "
       "annual report, write ONE specific, self-contained question that the passage answers (name "
       "the company and fiscal year in the question; never say 'the passage'), plus the short "
       'factual answer. Prefer concrete figures. JSON only: {"question": str, "answer": str}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sleep", type=float, default=2.0)
    a = ap.parse_args()
    boot()
    rows = scroll_payloads(["company", "company_key", "fiscal_year", "page_number",
                            "chunk_type", "source_file", "text"])
    rows = [r for r in rows if len(r["text"]) > 400 and re.search(r"\d{3}", r["text"])]
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    quota = {"table": a.n // 2, "text": a.n - a.n // 2}
    seen, items = set(), []
    for r in rows:
        k = (r["company_key"], r["fiscal_year"], r["page_number"])
        if quota[r["chunk_type"]] <= 0 or k in seen:
            continue
        try:
            out = json.loads(with_retry(lambda: chat_json(
                SYS, f"Company: {r['company']}\nFiscal year: {r['fiscal_year']}\n\nPassage:\n{r['text'][:3500]}")))
            items.append({"question": out["question"], "ground_truth": out["answer"],
                          "company": r["company"], "fiscal_year": r["fiscal_year"],
                          "source_file": r["source_file"], "gold_page": r["page_number"],
                          "gold_chunk_type": r["chunk_type"]})
        except Exception as e:
            print("skip:", e)
            continue
        seen.add(k)
        quota[r["chunk_type"]] -= 1
        print(f"[{len(items)}/{a.n}] {items[-1]['question']}")
        time.sleep(a.sleep)
        if not any(quota.values()):
            break
    p = settings.data_dir / "eval_dataset.json"
    p.write_text(json.dumps({"questions": items}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(items)} questions to {p}. Skim it and delete or fix any bad ones.")


if __name__ == "__main__":
    main()
