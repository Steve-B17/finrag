"""Grounded generation (Groq/Gemini, schema-constrained) + deterministic numeric verifier."""
import re
from decimal import Decimal
from time import perf_counter

from ..config import settings
from ..schemas import Citation, FinRAGResponse, Latency, LLMOutput
from .retriever import Retrieval

REFUSAL = "Insufficient data in the provided financial reports"

SYSTEM = f"""You are a meticulous financial analyst operating in a retrieval-augmented generation (RAG) system.

Your task is to answer questions using ONLY the numbered financial report context chunks provided.

STRICT GROUNDING RULES:

1. Use only information explicitly available in the provided context chunks.
2. Never use external knowledge, assumptions, or invented facts.
3. If the context does not contain sufficient information to answer, return exactly:
   "Insufficient data in the provided financial reports"
4. When refusing due to insufficient data:
   - citations must be an empty array []
   - confidence must be "low"
5. Copy financial figures exactly as written in the source, preserving currency, units, and relevant periods.
6. Do not estimate, extrapolate, or calculate new financial figures unless explicitly requested.
7. When comparing companies, report each company's figures separately and cite each figure independently.

CITATION RULES:

1. Every factual claim must have an appropriate citation.
2. Use ONLY square-bracket citation markers in the answer, such as [1], [2], or [3].
3. NEVER use alternative citation formats such as 【1】, (1), or superscript references.
4. Citation numbers must correspond to the actual numbered context chunks.
5. Every citation marker in the answer must have a corresponding entry in the citations array.
6. Each citation must contain:
   - chunk: the integer identifier of the source chunk.
   - quote: an exact verbatim excerpt from that chunk.
7. Each quote must be copied exactly from its source and must not exceed 200 characters.
8. Never invent, modify, or paraphrase quoted source text.
9. Do not include citations for sources that were not provided.

CONFIDENCE RULES:

- high: The answer is directly and explicitly supported by the context.
- medium: The answer requires limited interpretation or combines multiple supported facts.
- low: The evidence is insufficient, ambiguous, or incomplete.

STRICT JSON OUTPUT RULES:

1. Return exactly one JSON object.
2. Do not include Markdown code fences.
3. Do not include explanations before or after the JSON.
4. Use exactly these three top-level keys:
   - answer
   - citations
   - confidence
5. answer must be a string.
6. citations must be an array of objects containing exactly:
   - chunk (integer)
   - quote (string)
7. confidence must be one of: "high", "medium", "low".
8. Do not add extra fields.
9. Ensure all quotation marks, braces, and brackets are correctly formatted.
10. Escape special characters and control characters inside JSON strings.
11. Do not insert raw line breaks inside JSON strings.
12. Do not output incomplete JSON or truncated citation markers.

REQUIRED OUTPUT STRUCTURE:

{{
  "answer": "Your evidence-based answer with citations [1].",
  "citations": [
    {{
      "chunk": 1,
      "quote": "Exact verbatim excerpt from source chunk."
    }}
  ],
  "confidence": "high"
}}

Return only valid JSON conforming to the required structure."""


def _context(r: Retrieval) -> str:
    return "\n\n".join(f"[{i}] {c.text}" for i, c in enumerate(r.chunks, 1))


def _call_llm(question: str, ctx: str) -> LLMOutput:
    user = f"Context:\n{ctx}\n\nQuestion: {question}"
    if settings.llm_provider == "gemini":
        from google import genai
        from google.genai import types
        resp = genai.Client(api_key=settings.gemini_api_key).models.generate_content(
            model=settings.gemini_model, contents=user,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM, temperature=0,
                response_mime_type="application/json", response_schema=LLMOutput))
        return LLMOutput.model_validate_json(resp.text)
    from groq import BadRequestError, Groq

    groq_schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "financial_answer",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string"},
                    "citations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "chunk": {"type": "integer"},
                                "quote": {"type": "string"},
                            },
                            "required": ["chunk", "quote"],
                            "additionalProperties": False,
                        },
                    },
                    "confidence": {
                        "type": "string",
                        "enum": ["high", "medium", "low"],
                    },
                },
                "required": ["answer", "citations", "confidence"],
                "additionalProperties": False,
            },
        },
    }
    client = Groq(api_key=settings.groq_api_key)
    try:
        resp = client.chat.completions.create(
            model=settings.groq_model, temperature=0,
            response_format=groq_schema,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": user}])
    except BadRequestError as exc:
        message = str(exc).lower()
        if "json_schema" not in message and "response_format" not in message:
            raise
        resp = client.chat.completions.create(
            model=settings.groq_model, temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": user}])
    return LLMOutput.model_validate_json(resp.choices[0].message.content)


# ---------- deterministic numeric verifier ----------
NUM_RE = re.compile(
    r"(?:[$₹€£]|Rs\.?\s?|INR\s?|USD\s?)?\d[\d,]*(?:\.\d+)?\s?"
    r"(?:%|percent\b|trillion\b|billion\b|million\b|crore\b|lakh\b|bn\b|mn\b)?", re.I)
_NOISE = re.compile(r"\[\d+(?:,\s*\d+)*\]|\b(?:FY|Q)\s?\d{1,4}\b", re.I)


def _core(tok: str) -> str:
    x = re.search(r"\d[\d,]*(?:\.\d+)?", tok).group().replace(",", "").rstrip(".")
    return format(Decimal(x).normalize(), "f")


def find_unverified_numbers(answer: str, context: str) -> list[str]:
    known = {_core(m.group()) for m in NUM_RE.finditer(_NOISE.sub(" ", context))}
    known |= {_core(m.group()) for m in NUM_RE.finditer(context)}
    bad: list[str] = []
    for m in NUM_RE.finditer(_NOISE.sub(" ", answer)):
        tok = m.group().strip()
        core = _core(tok)
        bare = tok.replace(",", "").isdigit()
        if bare and 1900 <= int(core) <= 2100 and "," not in tok:
            continue  # calendar year
        if bare and int(core) < 10:
            continue  # "3 segments", "top 5"
        if core not in known and tok not in bad:
            bad.append(tok)
    return bad


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def answer_question(question: str, r: Retrieval) -> FinRAGResponse:
    lat = Latency(retrieval=round(r.retrieval_ms, 1), rerank=round(r.rerank_ms, 1))
    if not r.chunks:
        return FinRAGResponse(answer=REFUSAL, citations=[], confidence="low",
                              unverified_numbers=[], latency_ms=lat, filters_applied=r.filters)
    ctx = _context(r)
    t = perf_counter()
    out = _call_llm(question, ctx)
    lat.llm = round((perf_counter() - t) * 1000, 1)

    if out.answer.strip().startswith(REFUSAL):
        return FinRAGResponse(answer=REFUSAL, citations=[], confidence="low",
                              unverified_numbers=[], latency_ms=lat, filters_applied=r.filters)

    confidence, cites = out.confidence, []
    for c in out.citations:
        if not 1 <= c.chunk <= len(r.chunks):
            continue
        ch = r.chunks[c.chunk - 1]
        quote = c.quote.strip()
        if _norm(quote) not in _norm(ch.text):  # model paraphrased -> show real passage, lower trust
            quote = re.sub(r"\s+", " ", ch.text.split("\n", 1)[-1])[:240]
            confidence = "medium" if confidence == "high" else confidence
        cites.append(Citation(company=ch.payload["company"], page=ch.payload["page_number"],
                              quote=quote, chunk_type=ch.payload["chunk_type"]))

    unverified = find_unverified_numbers(out.answer, "\n".join(c.text for c in r.chunks))
    if unverified and confidence == "high":
        confidence = "medium"
    return FinRAGResponse(answer=out.answer, citations=cites, confidence=confidence,
                          unverified_numbers=unverified, latency_ms=lat, filters_applied=r.filters)
