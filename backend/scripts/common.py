import sys
import time
from app.config import settings
from app.state import load_all


def boot() -> None:
    try:
        load_all()
    except RuntimeError as e:
        sys.exit(f"Cannot open the vector DB ({e}).\n"
                 "Stop the uvicorn server first (local Qdrant allows one process), then re-run.")


def with_retry(fn, tries: int = 4):
    for i in range(tries):
        try:
            return fn()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(5 * 2 ** i)  # back off on free-tier rate limits


def chat_json(system: str, user: str) -> str:
    if settings.llm_provider == "gemini":
        from google import genai
        from google.genai import types
        r = genai.Client(api_key=settings.gemini_api_key).models.generate_content(
            model=settings.gemini_model, contents=user,
            config=types.GenerateContentConfig(system_instruction=system, temperature=0,
                                               response_mime_type="application/json"))
        return r.text
    from groq import Groq
    r = Groq(api_key=settings.groq_api_key).chat.completions.create(
        model=settings.groq_model, temperature=0, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return r.choices[0].message.content


def judge_llm():
    """LangChain chat model used by Ragas as the judge."""
    if settings.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=settings.gemini_model,
                                      google_api_key=settings.gemini_api_key, temperature=0)
    from langchain_groq import ChatGroq
    return ChatGroq(model=settings.groq_model, api_key=settings.groq_api_key, temperature=0)
