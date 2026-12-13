"""
Единая точка вызова LLM. Провайдер выбирается в .env:
    LLM_PROVIDER=yandex   — YandexGPT (yandex_client.py)   ← по умолчанию
    LLM_PROVIDER=qwen     — Qwen Cloud (qwen_client.py)
    LLM_PROVIDER=local    — локальная модель в контуре университета (local_client.py)
    LLM_PROVIDER=gemini   — Google Gemini (gemini_client.py)
    LLM_PROVIDER=gigachat — GigaChat (gigachat_client.py)
В стенде провайдер и модель выбираются в интерфейсе (backend/providers.py выставляет эти переменные).
"""
import os
import threading
import time
from collections import deque

try:
    from . import gemini_client, gigachat_client, local_client, qwen_client, yandex_client
except ImportError:
    import gemini_client
    import gigachat_client
    import local_client
    import qwen_client
    import yandex_client

DEFAULT_PROVIDER = "yandex"


def provider() -> str:
    p = (os.getenv("LLM_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
    if p not in ("yandex", "qwen", "local", "gemini", "gigachat"):
        raise ValueError(f"LLM_PROVIDER должен быть yandex, qwen, local, gemini или gigachat, а не «{p}»")
    return p


def model_name() -> str:
    if provider() == "yandex":
        return yandex_client.model_uri()
    if provider() == "local":
        return local_client.model_name()
    if provider() == "gemini":
        return gemini_client.model_name()
    if provider() == "gigachat":
        return gigachat_client.model_name()
    return os.getenv("QWEN_MODEL") or qwen_client.DEFAULT_MODEL


# Журнал вызовов модели: токены и время каждого запроса (в т. ч. переписывание поискового запроса,
# которое делает retriever и которое не попадает в usage черновика). Нужен для отчёта по сессии
# (eval/session_report.py). Хранит только метаданные, тексты запросов и ответов не сохраняются.
CALLS: deque = deque(maxlen=2000)
_lock = threading.Lock()


def reset_calls() -> None:
    with _lock:
        CALLS.clear()


def calls_snapshot() -> list[dict]:
    with _lock:
        return list(CALLS)


def _record(kind: str, system: str | None, prompt: str, r) -> None:
    try:
        entry = {
            "ts": time.time(),
            "kind": kind,
            "provider": provider(),
            "model": getattr(r, "model", "") or "",
            "promptTokens": int(getattr(r, "prompt_tokens", 0) or 0),
            "completionTokens": int(getattr(r, "completion_tokens", 0) or 0),
            "totalTokens": int(getattr(r, "total_tokens", 0) or 0),
            "ms": int(getattr(r, "total_ms", 0) or 0),
            "systemHead": " ".join((system or "").split())[:60],
            "promptChars": len(prompt or "") + len(system or ""),
            "answerChars": len(getattr(r, "text", "") or ""),
        }
        with _lock:
            CALLS.append(entry)
    except Exception:  # журнал не должен ронять рабочий вызов
        pass


def llm_generate(prompt: str, system: str | None = None, temperature: float | None = None, **kw):
    """→ объект с полями text, model, prompt_tokens, completion_tokens, total_tokens, total_ms"""
    r = _generate(prompt, system, temperature, **kw)
    _record("generate", system, prompt, r)
    return r


def _generate(prompt: str, system: str | None = None, temperature: float | None = None, **kw):
    if provider() == "yandex":
        return yandex_client.yandex_generate(prompt, system=system, temperature=temperature, **kw)
    if provider() == "local":
        return local_client.local_generate(prompt, system=system, temperature=temperature, **kw)
    if provider() == "gemini":
        return gemini_client.gemini_generate(prompt, system=system, temperature=temperature, **kw)
    if provider() == "gigachat":
        return gigachat_client.gigachat_generate(prompt, system=system, temperature=temperature, **kw)
    return qwen_client.qwen_generate(prompt, system=system, temperature=temperature, **kw)


def llm_stream(prompt: str, system: str | None = None, temperature: float | None = None, **kw):
    """Генератор ("delta", str) ... ("done", результат)"""
    for event in _stream(prompt, system, temperature, **kw):
        if event and event[0] == "done":
            _record("stream", system, prompt, event[1])
        yield event


def _stream(prompt: str, system: str | None = None, temperature: float | None = None, **kw):
    if provider() == "yandex":
        return yandex_client.yandex_stream(prompt, system=system, temperature=temperature, **kw)
    if provider() == "local":
        return local_client.local_stream(prompt, system=system, temperature=temperature, **kw)
    if provider() == "gemini":
        return gemini_client.gemini_stream(prompt, system=system, temperature=temperature, **kw)
    if provider() == "gigachat":
        return gigachat_client.gigachat_stream(prompt, system=system, temperature=temperature, **kw)
    return qwen_client.qwen_stream(prompt, system=system, temperature=temperature, **kw)
