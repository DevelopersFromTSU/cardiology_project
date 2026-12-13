"""
Клиент YandexGPT (Yandex AI Studio, OpenAI-совместимый Chat Completions API).

Настройки из .env в корне проекта:
    YANDEX_API_KEY     — API-ключ сервисного аккаунта (роль ai.languageModels.user)
    YANDEX_FOLDER_ID   — ID каталога в Yandex Cloud
    YANDEX_MODEL_URI   — полный URI модели; по умолчанию gpt://<YANDEX_FOLDER_ID>/yandexgpt-lite/latest
    YANDEX_BASE_URL    — по умолчанию https://ai.api.cloud.yandex.net/v1
"""
import os
import time

from openai import OpenAI

try:
    from .qwen_client import QwenResult as LLMResult
except ImportError:
    from qwen_client import QwenResult as LLMResult

DEFAULT_BASE_URL = "https://ai.api.cloud.yandex.net/v1"
DEFAULT_MODEL = "yandexgpt-lite/latest"  # YandexGPT Lite 5 — последняя лёгкая модель

_client = None


def _folder() -> str:
    folder = (os.getenv("YANDEX_FOLDER_ID") or "").strip()
    if not folder:
        raise ValueError("Не задан YANDEX_FOLDER_ID в .env")
    return folder


def model_uri() -> str:
    uri = (os.getenv("YANDEX_MODEL_URI") or "").strip()
    return uri or f"gpt://{_folder()}/{DEFAULT_MODEL}"


def get_yandex_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = (os.getenv("YANDEX_API_KEY") or "").strip()
        if not api_key:
            raise ValueError("Не задан YANDEX_API_KEY в .env")
        _client = OpenAI(
            api_key=api_key,
            base_url=os.getenv("YANDEX_BASE_URL") or DEFAULT_BASE_URL,
            project=_folder(),
            timeout=120,
            max_retries=2,
        )
    return _client


def _messages(prompt: str, system: str | None) -> list[dict]:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    return msgs


def yandex_generate(prompt: str, system: str | None = None, temperature: float | None = None,
                    model: str | None = None, **_ignored) -> LLMResult:
    client = get_yandex_client()
    uri = model or model_uri()
    kwargs = {"model": uri, "messages": _messages(prompt, system)}
    if temperature is not None:
        kwargs["temperature"] = temperature
    started = time.perf_counter()
    resp = client.chat.completions.create(**kwargs)
    total_ms = int((time.perf_counter() - started) * 1000)
    text = (resp.choices[0].message.content or "").strip() if resp.choices else ""
    usage = getattr(resp, "usage", None)
    pt = getattr(usage, "prompt_tokens", 0) or 0
    ct = getattr(usage, "completion_tokens", 0) or 0
    return LLMResult(text=text, model=uri, prompt_tokens=pt, completion_tokens=ct,
                     total_tokens=(getattr(usage, "total_tokens", 0) or pt + ct), total_ms=total_ms, raw=resp)


def yandex_stream(prompt: str, system: str | None = None, temperature: float | None = None,
                  model: str | None = None, **_ignored):
    """("delta", str) ... ("done", LLMResult). Если поток не поддержан — обычный запрос одним куском."""
    client = get_yandex_client()
    uri = model or model_uri()
    kwargs = {"model": uri, "messages": _messages(prompt, system), "stream": True,
              "stream_options": {"include_usage": True}}
    if temperature is not None:
        kwargs["temperature"] = temperature
    started = time.perf_counter()
    parts: list[str] = []
    usage = None
    got_any = False
    try:
        for chunk in client.chat.completions.create(**kwargs):
            if getattr(chunk, "usage", None):
                usage = chunk.usage
            for ch in chunk.choices or []:
                delta = getattr(ch.delta, "content", None) or ""
                if delta:
                    got_any = True
                    parts.append(delta)
                    yield ("delta", delta)
    except GeneratorExit:
        raise
    except Exception:
        if got_any:
            raise
        result = yandex_generate(prompt, system=system, temperature=temperature, model=model)
        if result.text:
            yield ("delta", result.text)
        result.total_ms = int((time.perf_counter() - started) * 1000)
        yield ("done", result)
        return
    pt = getattr(usage, "prompt_tokens", 0) or 0
    ct = getattr(usage, "completion_tokens", 0) or 0
    yield ("done", LLMResult(text="".join(parts).strip(), model=uri, prompt_tokens=pt, completion_tokens=ct,
                             total_tokens=(getattr(usage, "total_tokens", 0) or pt + ct),
                             total_ms=int((time.perf_counter() - started) * 1000)))
