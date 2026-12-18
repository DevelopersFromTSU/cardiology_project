"""Фоновая обработка файлов: разбор → (для анкеты) генерация черновика.
Один рабочий поток: BGE-M3, реранкер и запросы к LLM тяжёлые, параллелить их на одной видеокарте нельзя."""
import logging
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import drafting, llm, sessionlog, storage
from .config import UPLOAD_DIR
from .parsing import ParseError, extract_text

log = logging.getLogger("backend.processing")
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="draft-worker")

TERMINAL = ("ready", "error")


def file_path(session_id: str, f: dict) -> Path:
    return UPLOAD_DIR / session_id / f"{f['id']}{Path(f['name']).suffix.lower()}"


def submit(session_id: str) -> None:
    _executor.submit(_run, session_id)


def _set_file(session_id: str, file_id: str, **fields) -> None:
    def fn(s):
        for f in s["files"]:
            if f["id"] == file_id:
                f.update(fields)
                if fields.get("status") != "error":
                    f.pop("error", None)
    storage.mutate_session(session_id, fn)


def _run(session_id: str) -> None:
    with sessionlog.bind(session_id):
        _run_bound(session_id)


def _run_bound(session_id: str) -> None:
    sessionlog.step("──── Обработка начата ────")
    try:
        _process(session_id)
    except Exception:  # чтобы ошибка не потерялась в потоке
        log.error("processing failed for %s\n%s", session_id, traceback.format_exc())
    finally:
        def finish(s):
            if any(f["status"] not in TERMINAL for f in s["files"]):
                return  # пришли новые файлы — их обработает следующий запуск
            if not s["files"]:
                s["status"] = "created"
            else:
                s["status"] = "error" if s["files"][0]["status"] == "error" else "ready"
        storage.mutate_session(session_id, finish)


def _process(session_id: str) -> None:
    s = storage.get_session(session_id)
    if not s:
        return
    questionnaire_id = s["files"][0]["id"] if s["files"] else None
    pending = [f for f in s["files"] if f["status"] == "pending"]
    # доп. материалы разбираем раньше анкеты, чтобы они попали в контекст черновика
    pending.sort(key=lambda f: f["id"] == questionnaire_id)

    for f in pending:
        started = time.perf_counter()
        sessionlog.step("Файл «%s»: разбор текста", f["name"])
        _set_file(session_id, f["id"], status="uploading")
        _set_file(session_id, f["id"], status="parsing")
        try:
            text = extract_text(file_path(session_id, f))
        except ParseError as e:
            sessionlog.warn("Файл «%s» не разобран: %s", f["name"], e)
            _set_file(session_id, f["id"], status="error", error=str(e),
                      processingMs=int((time.perf_counter() - started) * 1000))
            continue

        def save_text(sess, fid=f["id"], txt=text):
            sess["_ctx"].setdefault("texts", {})[fid] = txt
        storage.mutate_session(session_id, save_text)

        if f["id"] != questionnaire_id:
            _set_file(session_id, f["id"], status="ready",
                      processingMs=int((time.perf_counter() - started) * 1000))
            continue

        _set_file(session_id, f["id"], status="generating")
        sessionlog.step("Анкета прочитана (%d символов). Модель: %s", len(text), _model_name())
        calls: list[dict] = []
        try:
            sess = storage.get_session(session_id)
            texts = sess["_ctx"].get("texts", {})
            extras = [t for fid, t in texts.items() if fid != questionnaire_id]
            try:
                with llm.capture() as calls:
                    result = drafting.build_draft(text, extras)
            finally:  # запросы сохраняем и при ошибке — по ним видно, что ушло в модель
                try:
                    storage.save_llm_calls(session_id, storage.new_id("run"), "Черновик по анкете", calls)
                except Exception:
                    log.warning("не удалось сохранить запросы к модели\n%s", traceback.format_exc())
        except Exception as e:
            log.error("draft generation failed: %s\n%s", e, traceback.format_exc())
            _set_file(session_id, f["id"], status="error",
                      error=f"Ошибка генерации черновика: {e}",
                      processingMs=int((time.perf_counter() - started) * 1000))
            continue

        storage.save_draft(session_id, result["statements"])
        sessionlog.step("Готово: %d тезисов, всего %.1f мин", len(result["statements"]),
                        (time.perf_counter() - started) / 60)
        if result.get("warning"):
            sessionlog.warn(result["warning"])

        def save_ctx(sess):
            sess["_ctx"]["facts"] = result["facts"]
            sess["_ctx"]["query"] = result["query"]
        storage.mutate_session(session_id, save_ctx)

        storage.save_message({
            "id": storage.new_id("msg"),
            "sessionId": session_id,
            "role": "system",
            "mode": "draft",
            "content": result.get("warning") or "Анкета обработана, черновик готов",
            "warning": result.get("warning"),
            "createdAt": storage.now_iso(),
            "status": "done",
            "usage": result["usage"],
            "timing": result["timing"],
            "chunkRefs": result["chunks"],
            "verification": "ok" if all(st["verification"] != "failed" for st in result["statements"]) else "failed",
            **({"finishReason": result["finishReason"]} if result.get("finishReason") else {}),
        })
        _set_file(session_id, f["id"], status="ready",
                  processingMs=int((time.perf_counter() - started) * 1000))


def _model_name() -> str:
    try:
        info = llm.provider_info()
        return f"{info.get('model') or '?'} ({info.get('name') or info.get('provider') or '?'})"
    except Exception:
        return "?"


def recover_after_restart() -> None:
    """Файлы, застрявшие в обработке при остановке сервера, помечаем ошибкой — их можно «Повторить»."""
    for s in storage.list_sessions():
        if not any(f["status"] not in TERMINAL for f in s["files"]):
            if s["status"] == "processing":
                storage.update_session(s["id"], status="ready")
            continue

        def fn(sess):
            for f in sess["files"]:
                if f["status"] not in TERMINAL:
                    f["status"] = "error"
                    f["error"] = "Обработка прервана перезапуском сервера. Нажмите «Повторить»."
            sess["status"] = "error" if sess["files"][0]["status"] == "error" else "ready"
        storage.mutate_session(s["id"], fn)
