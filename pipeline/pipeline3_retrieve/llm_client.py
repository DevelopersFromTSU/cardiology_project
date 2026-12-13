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


def llm_generate(prompt: str, system: str | None = None, temperature: float | None = None, **kw):
    """→ объект с полями text, model, prompt_tokens, completion_tokens, total_tokens, total_ms"""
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
    if provider() == "yandex":
        return yandex_client.yandex_stream(prompt, system=system, temperature=temperature, **kw)
    if provider() == "local":
        return local_client.local_stream(prompt, system=system, temperature=temperature, **kw)
    if provider() == "gemini":
        return gemini_client.gemini_stream(prompt, system=system, temperature=temperature, **kw)
    if provider() == "gigachat":
        return gigachat_client.gigachat_stream(prompt, system=system, temperature=temperature, **kw)
    return qwen_client.qwen_stream(prompt, system=system, temperature=temperature, **kw)
