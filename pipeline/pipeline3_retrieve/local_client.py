"""
Клиент локальной модели в контуре университета (OpenAI-совместимый Chat Completions:
vLLM, llama.cpp-server, Ollama, LM Studio и т.п.).

Настройки из .env в корне проекта:
    LOCAL_LLM_BASE_URL         — адрес сервера с /v1 на конце, например http://10.0.0.5:8000/v1
    LOCAL_LLM_API_KEY          — ключ (если сервер без ключа — любое непустое значение, например none)
    LOCAL_LLM_MODEL            — имя модели на сервере, например qwen3.8-27b-q4km
    LOCAL_LLM_ENABLE_THINKING  — true/false: режим рассуждений Qwen3 (по умолчанию false — быстрее)
    LOCAL_LLM_TIMEOUT          — таймаут запроса в секундах (по умолчанию 300)
    LOCAL_LLM_MAX_TOKENS       — предел длины ответа в токенах для ВСЕХ серверов (0 — без предела).
                                 Если не задан, предел зависит от адреса сервера:
    LOCAL_LLM_MAX_TOKENS_LOCAL — для сервера на этой машине или в локальной сети (по умолчанию 4096):
                                 на CPU длинный ответ идёт десятки минут, а Ollama через OpenAI-совместимый
                                 API не применяет num_predict из Modelfile;
    LOCAL_LLM_MAX_TOKENS_REMOTE — для внешнего API, например OpenRouter (по умолчанию 16000):
                                 рассуждающие модели тратят часть предела на рассуждения.
    LOCAL_LLM_MAX_RETRIES      — повторов после таймаута или обрыва (по умолчанию 0: повтор того же
                                 долгого запроса на CPU только удваивает ожидание)

Рассуждения <think>…</think> из ответа вырезаются — в черновик и чат попадает только итоговый ответ.
"""
import os
import re
import time

import openai
from openai import OpenAI

try:
    from .qwen_client import QwenResult as LLMResult
except ImportError:
    from qwen_client import QwenResult as LLMResult

DEFAULT_MODEL = "qwen3.8-27b-q4km"
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.S)

_client = None
_thinking_param_supported = True  # сервер может не знать chat_template_kwargs — тогда перестаём слать
_effort_supported = True          # reasoning_effort: «none» — так рассуждения выключает Ollama (chat_template_kwargs она не читает)


def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None or not v.strip():
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def model_name() -> str:
    return (os.getenv("LOCAL_LLM_MODEL") or DEFAULT_MODEL).strip()


def get_local_client() -> OpenAI:
    global _client
    if _client is None:
        base_url = (os.getenv("LOCAL_LLM_BASE_URL") or "").strip()
        if not base_url:
            raise ValueError("Не задан LOCAL_LLM_BASE_URL в .env (адрес сервера модели, с /v1 на конце)")
        _client = OpenAI(
            api_key=(os.getenv("LOCAL_LLM_API_KEY") or "none").strip() or "none",
            base_url=base_url,
            timeout=float(os.getenv("LOCAL_LLM_TIMEOUT") or 300),
            max_retries=int(os.getenv("LOCAL_LLM_MAX_RETRIES") or 0),
        )
    return _client


def _is_local_url(url: str) -> bool:
    import ipaddress
    from urllib.parse import urlparse
    host = (urlparse(url).hostname or "").lower()
    if host in ("localhost", "") or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback or ip.is_private or ip.is_link_local
    except ValueError:
        return False


def max_tokens_limit() -> int:
    common = (os.getenv("LOCAL_LLM_MAX_TOKENS") or "").strip()
    if common:
        return int(common)
    if _is_local_url(os.getenv("LOCAL_LLM_BASE_URL") or ""):
        return int(os.getenv("LOCAL_LLM_MAX_TOKENS_LOCAL") or 4096)
    return int(os.getenv("LOCAL_LLM_MAX_TOKENS_REMOTE") or 16000)


def _kwargs(prompt: str, system: str | None, temperature: float | None, model: str | None, stream: bool) -> dict:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    kw = {"model": model or model_name(), "messages": msgs}
    if temperature is not None:
        kw["temperature"] = temperature
    max_tokens = max_tokens_limit()
    if max_tokens > 0:
        kw["max_tokens"] = max_tokens
    if stream:
        kw["stream"] = True
        kw["stream_options"] = {"include_usage": True}
    if _thinking_param_supported:
        # vLLM и llama.cpp передают это в шаблон Qwen3; Ollama и др. обычно игнорируют
        thinking = _env_bool("LOCAL_LLM_ENABLE_THINKING", False)
        kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": thinking}}
        # Ollama выключает рассуждения только так; без этого qwen3.5 рассуждает тысячи токенов (на CPU — минуты)
        # и может истратить на них весь предел ответа. Только для сервера на этой машине или в локальной сети:
        # облачным моделям (OpenRouter) режим не меняем.
        if not thinking and _effort_supported and _is_local_url(os.getenv("LOCAL_LLM_BASE_URL") or ""):
            kw["extra_body"]["reasoning_effort"] = "none"
    return kw


def _create(kw: dict):
    """Запрос; если сервер ругается на reasoning_effort или chat_template_kwargs — повторяем без них по очереди."""
    global _thinking_param_supported, _effort_supported
    client = get_local_client()
    try:
        return client.chat.completions.create(**kw)
    except openai.BadRequestError:
        if "extra_body" not in kw:
            raise
        if "reasoning_effort" in kw["extra_body"]:
            _effort_supported = False
            kw = {**kw, "extra_body": {k: v for k, v in kw["extra_body"].items() if k != "reasoning_effort"}}
            return _create(kw)
        _thinking_param_supported = False
        kw = {k: v for k, v in kw.items() if k != "extra_body"}
        return client.chat.completions.create(**kw)


def strip_think(text: str) -> str:
    text = _THINK_RE.sub("", text)
    if "</think>" in text:  # открывающий тег съел шаблон сервера, остался только закрывающий
        text = text.split("</think>", 1)[1]
    return text.strip()


def local_generate(prompt: str, system: str | None = None, temperature: float | None = None,
                   model: str | None = None, **_ignored) -> LLMResult:
    kw = _kwargs(prompt, system, temperature, model, stream=False)
    started = time.perf_counter()
    resp = _create(kw)
    total_ms = int((time.perf_counter() - started) * 1000)
    raw_text = (resp.choices[0].message.content or "") if resp.choices else ""
    usage = getattr(resp, "usage", None)
    pt = getattr(usage, "prompt_tokens", 0) or 0
    ct = getattr(usage, "completion_tokens", 0) or 0
    return LLMResult(text=strip_think(raw_text), model=kw["model"], prompt_tokens=pt, completion_tokens=ct,
                     total_tokens=(getattr(usage, "total_tokens", 0) or pt + ct), total_ms=total_ms, raw=resp)


def local_stream(prompt: str, system: str | None = None, temperature: float | None = None,
                 model: str | None = None, **_ignored):
    """("delta", str) ... ("done", LLMResult). Блок <think>…</think> в поток не попадает."""
    kw = _kwargs(prompt, system, temperature, model, stream=True)
    started = time.perf_counter()
    parts: list[str] = []
    usage = None
    got_any = False
    pending, in_think = "", None  # None — ещё не ясно, начался ли ответ с <think>
    finish_reason = None

    def emit(text: str):
        parts.append(text)
        return ("delta", text)

    try:
        for chunk in _create(kw):
            if getattr(chunk, "usage", None):
                usage = chunk.usage
            for ch in chunk.choices or []:
                finish_reason = getattr(ch, "finish_reason", None) or finish_reason
                delta = getattr(ch.delta, "content", None) or ""
                if not delta:
                    continue
                got_any = True
                if in_think is False:
                    yield emit(delta)
                    continue
                pending += delta
                if in_think is None:
                    head = pending.lstrip()
                    if head.startswith("<think>"):
                        in_think = True
                    elif "<think>".startswith(head):
                        continue  # ждём, пока станет ясно
                    else:
                        in_think = False
                        out, pending = pending, ""
                        yield emit(out)
                        continue
                if in_think and "</think>" in pending:
                    rest = pending.split("</think>", 1)[1].lstrip()
                    pending, in_think = "", False
                    if rest:
                        yield emit(rest)
    except GeneratorExit:
        raise
    except Exception:
        if got_any:
            raise
        result = local_generate(prompt, system=system, temperature=temperature, model=model)
        if result.text:
            yield ("delta", result.text)
        result.total_ms = int((time.perf_counter() - started) * 1000)
        yield ("done", result)
        return
    if pending and in_think is None:  # короткий ответ без <think>
        yield emit(pending)
    pt = getattr(usage, "prompt_tokens", 0) or 0
    ct = getattr(usage, "completion_tokens", 0) or 0
    result = LLMResult(text="".join(parts).strip(), model=kw["model"], prompt_tokens=pt, completion_tokens=ct,
                       total_tokens=(getattr(usage, "total_tokens", 0) or pt + ct),
                       total_ms=int((time.perf_counter() - started) * 1000))
    try:
        result.finish_reason = finish_reason
    except Exception:
        pass
    yield ("done", result)
