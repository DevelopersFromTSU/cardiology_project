"""Вызовы LLM через pipeline/pipeline3_retrieve/llm_client.py (YandexGPT или Qwen — по LLM_PROVIDER)
+ заглушка для разработки."""
import contextlib
import contextvars
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import providers
from .config import FAKE_LLM


def _llm():
    from pipeline.pipeline3_retrieve import llm_client  # noqa: WPS433

    # провайдер и модель выбираются в интерфейсе; окружение выставляем перед каждым обращением,
    # потому что retriever при импорте перечитывает .env и перетирает переменные
    providers.apply_active()
    return llm_client


_tls = threading.local()  # только для режима-заглушки: настоящие вызовы пишет llm_client


@contextlib.contextmanager
def capture():
    """Полные записи вызовов модели в текущем потоке (см. llm_client.capture)."""
    if FAKE_LLM:
        prev = getattr(_tls, "buf", None)
        buf: list[dict] = []
        _tls.buf = buf
        try:
            yield buf
        finally:
            _tls.buf = prev
        return
    from pipeline.pipeline3_retrieve import llm_client  # noqa: WPS433

    with llm_client.capture() as buf:
        yield buf


@contextlib.contextmanager
def step(name: str):
    if FAKE_LLM:
        prev = getattr(_tls, "step", None)
        _tls.step = name
        try:
            yield
        finally:
            _tls.step = prev
        return
    from pipeline.pipeline3_retrieve import llm_client  # noqa: WPS433

    with llm_client.step(name):
        yield


def call_entry(step_name: str, system: str, prompt: str, result: dict | None, error: Exception | None = None,
               temperature: float | None = None) -> dict:
    """Запись вызова, собранная вручную (чат идёт потоком через разные потоки — capture там не работает)."""
    u = (result or {}).get("usage") or {}
    e = {
        "ts": time.time(), "step": step_name, "kind": "stream", "provider": "fake" if FAKE_LLM else "",
        "model": u.get("model", ""), "temperature": temperature,
        "promptTokens": u.get("promptTokens", 0), "completionTokens": u.get("completionTokens", 0),
        "totalTokens": u.get("totalTokens", 0), "ms": (result or {}).get("ms", 0),
        "promptChars": len(prompt) + len(system), "answerChars": len((result or {}).get("text", "")),
    }
    if error is not None:
        e["error"] = f"{type(error).__name__}: {error}"
    if log_prompts_enabled():
        e.update(system=system, prompt=prompt, answer=(result or {}).get("text", ""))
    return e


def log_prompts_enabled() -> bool:
    if FAKE_LLM:
        return True
    from pipeline.pipeline3_retrieve import llm_client  # noqa: WPS433

    return llm_client.log_prompts_enabled()


def _fake_record(prompt: str, system: str, text: str, temperature: float) -> None:
    buf = getattr(_tls, "buf", None)
    if buf is not None:
        buf.append({
            "ts": time.time(), "seq": len(buf) + 1, "step": getattr(_tls, "step", None) or "other",
            "kind": "generate", "provider": "fake", "model": "fake-llm", "temperature": temperature,
            **{k: v for k, v in _fake_usage(prompt, text).items() if k != "model"}, "ms": 300,
            "promptChars": len(prompt) + len(system), "answerChars": len(text),
            "system": system, "prompt": prompt, "answer": text,
        })


def provider_info() -> dict:
    if FAKE_LLM:
        return {"provider": "fake", "model": "fake-llm", "name": "Заглушка", "cloud": False}
    try:
        client = _llm()
        kind, model = client.provider(), client.model_name()
        sel = providers.active_info()
        return {"provider": kind, "model": model, "name": sel["providerName"] if sel else kind,
                "cloud": sel["cloud"] if sel else kind != "local"}
    except Exception as e:  # нет ключа/каталога — показываем причину в /api/health
        return {"provider": "error", "model": str(e), "name": "Ошибка", "cloud": False}


def generate(prompt: str, system: str, temperature: float = 0.2) -> dict:
    """→ {"text", "usage": Usage, "ms"}"""
    if FAKE_LLM:
        time.sleep(0.3)
        text = _fake_generate(prompt, system)
        _fake_record(prompt, system, text, temperature)
        return {"text": text, "usage": _fake_usage(prompt, text), "ms": 300}
    client = _llm()
    r = client.llm_generate(prompt=prompt, system=system, temperature=temperature)
    out = {"text": r.text, "usage": _usage(r), "ms": r.total_ms}
    try:
        out.update(client._finish_info(r))
    except Exception:
        pass
    return out


def together(name: str, jobs: list, workers: int = 4) -> list[tuple]:
    """Несколько вызовов модели одновременно → [(результат, ошибка)] в том же порядке.
    Записи вызовов и строки журнала попадают туда же, куда у вызвавшего потока."""
    if FAKE_LLM:
        mine = getattr(_tls, "buf", None)
    else:
        mine = getattr(_llm()._tls, "buf", None)

    def one(job):
        calls: list[dict] = []
        try:
            with capture() as calls, step(name):
                return job(), None
        except Exception as e:
            return None, e
        finally:
            if mine is not None:
                mine.extend(calls)

    with ThreadPoolExecutor(workers) as ex:
        return [f.result() for f in [ex.submit(contextvars.copy_context().run, one, j) for j in jobs]]


def stream(prompt: str, system: str, temperature: float = 0.2):
    """Генератор: ("delta", str) ... ("done", {"text", "usage", "ms"})"""
    if FAKE_LLM:
        nums = sorted(set(re.findall(r"^\[(\d+)\]", prompt, flags=re.M)), key=int)[:2] or ["1"]
        text = (
            "**Ответ-заглушка (BACKEND_FAKE_LLM=1).** Реальная модель не вызывалась.\n\n"
            f"- Первый найденный фрагмент [{nums[0]}].\n"
            f"- Второй найденный фрагмент [{nums[-1]}]."
        )
        for part in re.split(r"(\s+)", text):
            if part:
                time.sleep(0.02)
                yield ("delta", part)
        yield ("done", {"text": text, "usage": _fake_usage(prompt, text), "ms": 500})
        return
    for kind, payload in _llm().llm_stream(prompt=prompt, system=system, temperature=temperature):
        if kind == "delta":
            yield ("delta", payload)
        else:
            yield ("done", {"text": payload.text, "usage": _usage(payload), "ms": payload.total_ms})


def parse_json_object(text: str) -> dict:
    """Достаёт первый JSON-объект из ответа модели (на случай ```json-обёртки или текста вокруг)."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    start, end = t.find("{"), t.rfind("}")
    if start != -1 and end > start:
        return json.loads(t[start : end + 1])
    raise ValueError("Модель вернула не JSON")


def _usage(r) -> dict:
    return {
        "promptTokens": r.prompt_tokens,
        "completionTokens": r.completion_tokens,
        "totalTokens": r.total_tokens,
        "model": r.model,
    }


def _fake_usage(prompt: str, text: str) -> dict:
    p, c = len(prompt) // 3, len(text) // 3
    return {"promptTokens": p, "completionTokens": c, "totalTokens": p + c, "model": "fake-llm"}


def _fake_generate(prompt: str, system: str) -> str:
    if '"statements"' in system:
        frags = re.findall(r"^\[(\d+)\] .*\n(.+)$", prompt, flags=re.M)
        st = [
            {"section": "Паспорт анамнеза", "kind": "fact", "text": "Заглушка: факты пациента из анкеты.", "sources": []},
            {"section": "Клиническая гипотеза и тактика", "kind": "fact", "text": "Заглушка: ведущий синдром.", "sources": []},
        ]
        for n, body in frags[:3]:
            st.append({
                "section": "Клиническая гипотеза и тактика",
                "kind": "recommendation",
                "text": f"Заглушка: тезис по фрагменту {n}.",
                "sources": [{"n": int(n), "quote": body[:120]}],
            })
        st.append({"section": "Клиническая гипотеза и тактика", "kind": "recommendation",
                   "text": "Заглушка: тезис с выдуманной цитатой (должен не пройти проверку).",
                   "sources": [{"n": 1, "quote": "Этой фразы во фрагменте нет."}]})
        st.append({"section": "Фокус очного приема", "kind": "fact", "text": "Заглушка: слепые зоны опроса.", "sources": []})
        return json.dumps({"statements": st}, ensure_ascii=False)
    return "ФАКТЫ (заглушка): " + " ".join(prompt.split()[:60])
