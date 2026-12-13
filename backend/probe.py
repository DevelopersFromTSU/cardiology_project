"""Проверка одного провайдера в отдельном процессе: python -m backend.probe
Окружение (ключ, адрес, модель) выставляет backend.providers.test(); результат — одна JSON-строка в stdout."""
import json
import time

try:
    from pipeline.pipeline3_retrieve import llm_client

    t = time.perf_counter()
    r = llm_client.llm_generate("Ответь одним словом: ок", system=None, temperature=0)
    print(json.dumps({"ok": True, "ms": int((time.perf_counter() - t) * 1000), "text": (r.text or "").strip()[:120],
                      "tokens": r.total_tokens}, ensure_ascii=False))
except Exception as e:  # noqa: BLE001 — любая ошибка должна дойти до интерфейса текстом
    print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}, ensure_ascii=False))
