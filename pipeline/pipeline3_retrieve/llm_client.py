"""
Единая точка вызова LLM. Провайдер выбирается в .env:
    LLM_PROVIDER=yandex   — YandexGPT (yandex_client.py)   ← по умолчанию
    LLM_PROVIDER=qwen     — Qwen Cloud (qwen_client.py)
    LLM_PROVIDER=local    — локальная модель в контуре университета (local_client.py)
    LLM_PROVIDER=gemini   — Google Gemini (gemini_client.py)
    LLM_PROVIDER=gigachat — GigaChat (gigachat_client.py)
В стенде провайдер и модель выбираются в интерфейсе (backend/providers.py выставляет эти переменные).
"""
import contextlib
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
# (eval/session_report.py). Общий журнал CALLS хранит только метаданные.
CALLS: deque = deque(maxlen=2000)
_lock = threading.Lock()

# Полные запросы (инструкция + сообщение + ответ) собираются только внутри capture() — для сессии
# стенда или анкеты прогона — и только при LLM_LOG_PROMPTS=1 (по умолчанию включено).
_tls = threading.local()
_seq = 0


def log_prompts_enabled() -> bool:
    return (os.getenv("LLM_LOG_PROMPTS") or "1").strip().lower() not in ("0", "false", "no", "off")


@contextlib.contextmanager
def capture():
    """Собрать полные записи всех вызовов модели в текущем потоке: with capture() as calls: ..."""
    prev = getattr(_tls, "buf", None)
    buf: list[dict] = []
    _tls.buf = buf
    try:
        yield buf
    finally:
        _tls.buf = prev


@contextlib.contextmanager
def step(name: str):
    """Подписать вызовы внутри блока шагом конвейера: facts, rewrite, draft, chat…"""
    prev = getattr(_tls, "step", None)
    _tls.step = name
    try:
        yield
    finally:
        _tls.step = prev


def _guess_step(system: str | None) -> str:
    s = (system or "").lower()
    if "дата-аналитик" in s:
        return "facts"
    if "поисковый запрос" in s or "информатик" in s:
        return "rewrite"
    if "уточняющий вопрос" in s:
        return "chat_draft"
    if "черновик протокола" in s:
        return "draft"
    if "вопрос врача" in s:
        return "chat_qa"
    return "other"


def reset_calls() -> None:
    with _lock:
        CALLS.clear()


def calls_snapshot() -> list[dict]:
    with _lock:
        return list(CALLS)


def _finish_info(r) -> dict:
    """Почему модель закончила ответ (stop — сама, length — упёрлась в предел токенов) и сколько токенов
    ушло на рассуждения. Есть только у OpenAI-совместимых ответов (local_client, OpenRouter)."""
    out: dict = {}
    raw = getattr(r, "raw", None)
    try:
        ch = (getattr(raw, "choices", None) or [None])[0]
        fr = getattr(ch, "finish_reason", None) or getattr(r, "finish_reason", None)
        if fr:
            out["finishReason"] = str(fr)
        details = getattr(getattr(raw, "usage", None), "completion_tokens_details", None)
        rt = getattr(details, "reasoning_tokens", None)
        if rt:
            out["reasoningTokens"] = int(rt)
    except Exception:
        pass
    return out


def _record(kind: str, system: str | None, prompt: str, r, temperature=None, error=None, ms=None) -> None:
    global _seq
    try:
        entry = {
            "ts": time.time(),
            "kind": kind,
            "provider": provider(),
            "model": getattr(r, "model", "") or "",
            "promptTokens": int(getattr(r, "prompt_tokens", 0) or 0),
            "completionTokens": int(getattr(r, "completion_tokens", 0) or 0),
            "totalTokens": int(getattr(r, "total_tokens", 0) or 0),
            "ms": int(getattr(r, "total_ms", 0) or 0) or int(ms or 0),
            "systemHead": " ".join((system or "").split())[:60],
            "promptChars": len(prompt or "") + len(system or ""),
            "answerChars": len(getattr(r, "text", "") or ""),
            **_finish_info(r),
        }
        if error is not None:
            entry["error"] = f"{type(error).__name__}: {error}"
            if not entry["model"]:
                try:
                    entry["model"] = model_name()
                except Exception:
                    pass
        with _lock:
            CALLS.append(entry)
            _seq += 1
            seq = _seq
        buf = getattr(_tls, "buf", None)
        if buf is not None:
            full = dict(entry)
            full.pop("systemHead", None)
            full["seq"] = seq
            full["step"] = getattr(_tls, "step", None) or _guess_step(system)
            full["temperature"] = temperature
            if entry["provider"] == "local":
                try:
                    full["maxTokens"] = local_client.max_tokens_limit()
                except Exception:
                    pass
            if log_prompts_enabled():
                full["system"] = system or ""
                full["prompt"] = prompt or ""
                full["answer"] = getattr(r, "text", "") or ""
            buf.append(full)
    except Exception:  # журнал не должен ронять рабочий вызов
        pass


def llm_generate(prompt: str, system: str | None = None, temperature: float | None = None, **kw):
    """→ объект с полями text, model, prompt_tokens, completion_tokens, total_tokens, total_ms"""
    t0 = time.perf_counter()
    try:
        r = _generate(prompt, system, temperature, **kw)
    except Exception as e:
        _record("generate", system, prompt, None, temperature, error=e, ms=(time.perf_counter() - t0) * 1000)
        raise
    _record("generate", system, prompt, r, temperature)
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
            _record("stream", system, prompt, event[1], temperature)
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
