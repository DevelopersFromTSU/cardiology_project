"""
Клиент Qwen (Qwen Cloud, OpenAI-совместимый Responses API).

Настройки берутся из .env в корне проекта:
    QWEN_API_KEY          — ключ (если не задан, используется DASHSCOPE_API_KEY)
    QWEN_BASE_URL         — по умолчанию https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1
    QWEN_MODEL            — по умолчанию qwen3.8-27b
    QWEN_ENABLE_THINKING  — true/false, режим рассуждений (по умолчанию true)

Возвращает не только текст, но и токены/тайминг — они нужны панели «Метрики» во фронтенде.
"""
import os
import time
from dataclasses import dataclass, field

from openai import OpenAI

DEFAULT_BASE_URL = "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen3.8-27b"

_client = None


@dataclass
class QwenResult:
    text: str
    model: str
    reasoning: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    total_ms: int = 0
    raw: object = field(default=None, repr=False)


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def get_qwen_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise ValueError("Не задан QWEN_API_KEY (или DASHSCOPE_API_KEY) в .env")
        _client = OpenAI(
            api_key=api_key,
            base_url=os.getenv("QWEN_BASE_URL") or DEFAULT_BASE_URL,
            timeout=120,
            max_retries=2,
        )
    return _client


def qwen_generate(
    prompt: str,
    system: str | None = None,
    temperature: float | None = None,
    thinking: bool | None = None,
    model: str | None = None,
) -> QwenResult:
    """Один запрос к Qwen. Возвращает итоговый ответ (без рассуждений) и метрики."""
    client = get_qwen_client()
    model_name = model or os.getenv("QWEN_MODEL") or DEFAULT_MODEL
    use_thinking = _env_bool("QWEN_ENABLE_THINKING", True) if thinking is None else thinking

    kwargs = {
        "model": model_name,
        "input": prompt,
        "extra_body": {"enable_thinking": use_thinking},
    }
    if system:
        kwargs["instructions"] = system
    if temperature is not None:
        kwargs["temperature"] = temperature

    started = time.perf_counter()
    response = client.responses.create(**kwargs)
    total_ms = int((time.perf_counter() - started) * 1000)

    answer_parts, reasoning_parts = [], []
    for item in response.output or []:
        if item.type == "reasoning":
            for s in getattr(item, "summary", None) or []:
                reasoning_parts.append(s.text)
        elif item.type == "message":
            for c in item.content or []:
                if getattr(c, "text", None):
                    answer_parts.append(c.text)

    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "input_tokens", 0) or 0
    completion_tokens = getattr(usage, "output_tokens", 0) or 0

    return QwenResult(
        text="".join(answer_parts).strip(),
        model=model_name,
        reasoning="\n".join(reasoning_parts).strip(),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=(getattr(usage, "total_tokens", 0) or prompt_tokens + completion_tokens),
        total_ms=total_ms,
        raw=response,
    )


def qwen_stream(
    prompt: str,
    system: str | None = None,
    temperature: float | None = None,
    thinking: bool | None = None,
    model: str | None = None,
):
    """
    Потоковая генерация. Генератор отдаёт кортежи:
        ("delta", str)          — очередной кусок ответа
        ("done", QwenResult)    — финал: полный текст, токены, время (total_ms)
    Если потоковый режим недоступен у провайдера — падаем обратно на обычный запрос
    и отдаём весь ответ одним куском.
    """
    client = get_qwen_client()
    model_name = model or os.getenv("QWEN_MODEL") or DEFAULT_MODEL
    use_thinking = _env_bool("QWEN_ENABLE_THINKING", True) if thinking is None else thinking

    kwargs = {
        "model": model_name,
        "input": prompt,
        "stream": True,
        "extra_body": {"enable_thinking": use_thinking},
    }
    if system:
        kwargs["instructions"] = system
    if temperature is not None:
        kwargs["temperature"] = temperature

    started = time.perf_counter()
    parts: list[str] = []
    usage = None
    got_any = False
    try:
        stream = client.responses.create(**kwargs)
        for event in stream:
            etype = getattr(event, "type", "")
            if etype == "response.output_text.delta":
                delta = getattr(event, "delta", "") or ""
                if delta:
                    got_any = True
                    parts.append(delta)
                    yield ("delta", delta)
            elif etype in ("response.completed", "response.incomplete"):
                resp = getattr(event, "response", None)
                usage = getattr(resp, "usage", None)
            elif etype in ("error", "response.failed"):
                raise RuntimeError(f"Qwen stream error: {event}")
    except GeneratorExit:
        raise
    except Exception:
        if got_any:
            raise
        # Фолбэк: обычный (непотоковый) запрос
        result = qwen_generate(prompt, system=system, temperature=temperature,
                               thinking=thinking, model=model)
        if result.text:
            yield ("delta", result.text)
        result.total_ms = int((time.perf_counter() - started) * 1000)
        yield ("done", result)
        return

    prompt_tokens = getattr(usage, "input_tokens", 0) or 0
    completion_tokens = getattr(usage, "output_tokens", 0) or 0
    yield ("done", QwenResult(
        text="".join(parts).strip(),
        model=model_name,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=(getattr(usage, "total_tokens", 0) or prompt_tokens + completion_tokens),
        total_ms=int((time.perf_counter() - started) * 1000),
    ))
