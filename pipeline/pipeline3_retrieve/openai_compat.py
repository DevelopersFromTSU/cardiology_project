"""Общая часть клиентов OpenAI-совместимых API (Gemini, GigaChat): запрос, поток, подсчёт токенов."""
import time

import openai

try:
    from .qwen_client import QwenResult as LLMResult
except ImportError:
    from qwen_client import QwenResult as LLMResult


def messages(prompt: str, system: str | None) -> list[dict]:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    return msgs


def _create(client, kw: dict):
    """Не все серверы знают stream_options — тогда повторяем без него."""
    try:
        return client.chat.completions.create(**kw)
    except openai.BadRequestError:
        if "stream_options" not in kw:
            raise
        kw = {k: v for k, v in kw.items() if k != "stream_options"}
        return client.chat.completions.create(**kw)


def _result(text: str, model: str, usage, total_ms: int, raw=None) -> LLMResult:
    pt = getattr(usage, "prompt_tokens", 0) or 0
    ct = getattr(usage, "completion_tokens", 0) or 0
    return LLMResult(text=text.strip(), model=model, prompt_tokens=pt, completion_tokens=ct,
                     total_tokens=(getattr(usage, "total_tokens", 0) or pt + ct), total_ms=total_ms, raw=raw)


def generate(client, model: str, prompt: str, system: str | None, temperature: float | None) -> LLMResult:
    kw = {"model": model, "messages": messages(prompt, system)}
    if temperature is not None:
        kw["temperature"] = temperature
    started = time.perf_counter()
    resp = _create(client, kw)
    text = (resp.choices[0].message.content or "") if resp.choices else ""
    return _result(text, model, getattr(resp, "usage", None), int((time.perf_counter() - started) * 1000), resp)


def stream(client, model: str, prompt: str, system: str | None, temperature: float | None):
    """("delta", str) ... ("done", LLMResult). Если поток не получился до первого фрагмента — обычный запрос."""
    kw = {"model": model, "messages": messages(prompt, system), "stream": True,
          "stream_options": {"include_usage": True}}
    if temperature is not None:
        kw["temperature"] = temperature
    started = time.perf_counter()
    parts: list[str] = []
    usage = None
    try:
        for chunk in _create(client, kw):
            if getattr(chunk, "usage", None):
                usage = chunk.usage
            for ch in chunk.choices or []:
                delta = getattr(ch.delta, "content", None) or ""
                if delta:
                    parts.append(delta)
                    yield ("delta", delta)
    except GeneratorExit:
        raise
    except Exception:
        if parts:
            raise
        result = generate(client, model, prompt, system, temperature)
        if result.text:
            yield ("delta", result.text)
        result.total_ms = int((time.perf_counter() - started) * 1000)
        yield ("done", result)
        return
    yield ("done", _result("".join(parts), model, usage, int((time.perf_counter() - started) * 1000)))
