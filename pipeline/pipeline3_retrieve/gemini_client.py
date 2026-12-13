"""
Клиент Google Gemini через OpenAI-совместимый эндпоинт Gemini API.

Настройки (в стенде задаются в интерфейсе, иначе — из .env):
    GEMINI_API_KEY   — ключ из Google AI Studio
    GEMINI_MODEL     — имя модели, например gemini-2.5-flash
    GEMINI_BASE_URL  — по умолчанию https://generativelanguage.googleapis.com/v1beta/openai/
"""
import os

from openai import OpenAI

try:
    from . import openai_compat as oc
except ImportError:
    import openai_compat as oc

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

_client = None


def model_name() -> str:
    m = (os.getenv("GEMINI_MODEL") or "").strip()
    if not m:
        raise ValueError("Не задана модель Gemini")
    return m


def get_gemini_client() -> OpenAI:
    global _client
    if _client is None:
        key = (os.getenv("GEMINI_API_KEY") or "").strip()
        if not key:
            raise ValueError("Не задан ключ Gemini (GEMINI_API_KEY)")
        _client = OpenAI(api_key=key, base_url=(os.getenv("GEMINI_BASE_URL") or DEFAULT_BASE_URL).strip(),
                         timeout=120, max_retries=2)
    return _client


def gemini_generate(prompt: str, system: str | None = None, temperature: float | None = None,
                    model: str | None = None, **_ignored):
    return oc.generate(get_gemini_client(), model or model_name(), prompt, system, temperature)


def gemini_stream(prompt: str, system: str | None = None, temperature: float | None = None,
                  model: str | None = None, **_ignored):
    return oc.stream(get_gemini_client(), model or model_name(), prompt, system, temperature)
