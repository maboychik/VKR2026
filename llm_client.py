import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise EnvironmentError(
        "Переменная окружения GEMINI_API_KEY не установлена."
    )

# OpenAI-совместимый endpoint Google
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

# Актуальная модель (2.0-flash быстрая и бесплатная)
GEMINI_MODEL = "gemini-2.0-flash"

def _make_llm(temperature: float) -> ChatOpenAI:
    return ChatOpenAI(
        model=GEMINI_MODEL,
        api_key=GEMINI_API_KEY,
        base_url=GEMINI_BASE_URL,
        temperature=temperature,
        timeout=120,
        max_retries=2,
    )

interviewer_llm = _make_llm(temperature=0.7)
generator_llm   = _make_llm(temperature=0.2)