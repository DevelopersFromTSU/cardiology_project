"""
FastAPI-бэкенд стенда предпилотного тестирования.
Контракт — frontend/ТЗ-правки.md (разделы 3–4) и frontend/src/api/http.ts.

Запуск из корня проекта:
    uvicorn backend.main:app --port 8000
"""
import asyncio
import json
import logging
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from . import drafting, exporting, kb, llm, processing, providers, rag, report, sessionlog, storage
from .config import ALLOWED_EXT, CHAT_TOP_K, DRAFT_TOP_K, FAKE_LLM, FAKE_RAG, MAX_FILE_MB, RAG_SEARCH, UPLOAD_DIR
from .prompts import DRAFT_CHAT_PROMPT, QA_PROMPT, format_fragments

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("backend")
sessionlog.install()  # журнал обработки по сессиям — вкладка «Логи»

app = FastAPI(title="Стенд предпилотного тестирования — API", version="0.1.0")
app.include_router(kb.router)  # база знаний: /api/kb/* → сервис конвейера

ERROR_TAGS = {"hallucination", "wrong_citation", "missing", "irrelevant", "wording", "other"}


@app.on_event("startup")
def _startup() -> None:
    processing.recover_after_restart()
    if FAKE_RAG or FAKE_LLM:
        log.warning("ВНИМАНИЕ: заглушки включены (FAKE_RAG=%s, FAKE_LLM=%s)", FAKE_RAG, FAKE_LLM)
    log.info("LLM: %s; поиск: %s; фрагментов для черновика: %s", llm.provider_info(), RAG_SEARCH, DRAFT_TOP_K)


# ---------- helpers ----------

def _404(what: str = "Сессия не найдена"):
    raise HTTPException(status_code=404, detail=what)


def _stats(session_id: str) -> dict:
    msgs = [m for m in storage.list_messages(session_id) if m.get("usage") or m.get("timing")]
    draft = storage.get_draft(session_id)
    return {
        "tokensPrompt": sum((m.get("usage") or {}).get("promptTokens", 0) for m in msgs),
        "tokensCompletion": sum((m.get("usage") or {}).get("completionTokens", 0) for m in msgs),
        "tokensTotal": sum((m.get("usage") or {}).get("totalTokens", 0) for m in msgs),
        "totalLatencyMs": sum((m.get("timing") or {}).get("totalMs", 0) for m in msgs),
        "statementsCount": len(draft),
        "errorsCount": sum(1 for s in draft if (s.get("feedback") or {}).get("verdict") == "error"),
    }


def _public(s: dict) -> dict:
    out = {k: v for k, v in s.items() if not k.startswith("_")}
    out["stats"] = _stats(s["id"])
    return out


def _get(session_id: str) -> dict:
    s = storage.get_session(session_id)
    if not s:
        _404()
    return s


def _default_title() -> str:
    return f"Сессия от {datetime.now():%d.%m.%Y}"


async def _save_uploads(session_id: str, uploads: list[UploadFile]) -> list[dict]:
    """Проверка формата/размера и сохранение на диск. Возвращает новые SessionFile."""
    errors, saved = [], []
    target_dir = UPLOAD_DIR / session_id
    target_dir.mkdir(parents=True, exist_ok=True)
    for up in uploads:
        name = Path(up.filename or "file").name
        ext = Path(name).suffix.lower()
        if ext not in ALLOWED_EXT:
            errors.append(f"«{name}»: неподдерживаемый формат")
            continue
        data = await up.read()
        if len(data) > MAX_FILE_MB * 1024 * 1024:
            errors.append(f"«{name}»: больше {MAX_FILE_MB} МБ")
            continue
        f = {
            "id": storage.new_id("f"),
            "name": name,
            "size": len(data),
            "mime": up.content_type or "",
            "status": "pending",
        }
        (target_dir / f"{f['id']}{ext}").write_bytes(data)
        saved.append(f)
    if errors and not saved:
        raise HTTPException(status_code=400, detail="; ".join(errors))
    return saved


# ---------- сессии ----------

class CreateSessionIn(BaseModel):
    title: str | None = None


class RenameIn(BaseModel):
    title: str


@app.get("/api/sessions")
def list_sessions(
    q: str | None = None,
    status: str | None = None,
    from_: str | None = Query(default=None, alias="from"),
    page: int = 1,
    pageSize: int = 200,
):
    items = storage.list_sessions()
    if status:
        items = [s for s in items if s["status"] == status]
    if from_:
        items = [s for s in items if s["createdAt"] >= from_]
    if q:
        ql = q.lower()
        items = [s for s in items if ql in " ".join([s["title"], *[f["name"] for f in s["files"]]]).lower()]
    total = len(items)
    page_items = items[(page - 1) * pageSize : page * pageSize]
    return {"items": [_public(s) for s in page_items], "total": total, "page": page, "pageSize": pageSize}


@app.post("/api/sessions")
def create_session(body: CreateSessionIn | None = None):
    title = (body.title if body else None) or _default_title()
    return _public(storage.create_session(title.strip()))


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str):
    return _public(_get(session_id))


@app.patch("/api/sessions/{session_id}")
def rename_session(session_id: str, body: RenameIn):
    _get(session_id)
    if body.title.strip():
        storage.update_session(session_id, title=body.title.strip())
    return _public(_get(session_id))


@app.delete("/api/sessions/{session_id}", status_code=204)
def delete_session(session_id: str):
    _get(session_id)
    storage.delete_session(session_id)
    shutil.rmtree(UPLOAD_DIR / session_id, ignore_errors=True)
    sessionlog.forget(session_id)
    return Response(status_code=204)


# ---------- файлы ----------

@app.post("/api/sessions/{session_id}/files")
async def upload_files(session_id: str, files: list[UploadFile] = File(...)):
    _get(session_id)
    new_files = await _save_uploads(session_id, files)

    def fn(s):
        first_upload = not s["files"]
        s["files"].extend(new_files)
        if first_upload and s["title"].startswith("Сессия от") and new_files:
            s["title"] = Path(new_files[0]["name"]).stem
        s["status"] = "processing"

    s = storage.mutate_session(session_id, fn)
    processing.submit(session_id)
    return s["files"]


@app.post("/api/sessions/{session_id}/files/{file_id}/retry")
def retry_file(session_id: str, file_id: str):
    s = _get(session_id)
    if not any(f["id"] == file_id for f in s["files"]):
        _404("Файл не найден")

    def fn(sess):
        for f in sess["files"]:
            if f["id"] == file_id:
                f["status"] = "pending"
                f.pop("error", None)
        sess["status"] = "processing"

    s = storage.mutate_session(session_id, fn)
    processing.submit(session_id)
    return next(f for f in s["files"] if f["id"] == file_id)


# ---------- пакеты ----------

@app.post("/api/batches")
async def create_batch(files: list[UploadFile] = File(...)):
    sessions = []
    for up in files:
        s = storage.create_session(Path(up.filename or "Анкета").stem, status="processing")
        try:
            new_files = await _save_uploads(s["id"], [up])
        except HTTPException as e:
            new_files = [{
                "id": storage.new_id("f"), "name": Path(up.filename or "file").name, "size": 0,
                "mime": up.content_type or "", "status": "error", "error": str(e.detail),
            }]
        storage.update_session(s["id"], files=new_files,
                               status="error" if new_files[0]["status"] == "error" else "processing")
        sessions.append(s["id"])
    batch_id = storage.create_batch(sessions)
    for sid in sessions:
        storage.update_session(sid, batch_id=batch_id)
        processing.submit(sid)  # очередь из одного потока — анкеты обрабатываются по очереди
    return {"batchId": batch_id, "sessions": [_public(storage.get_session(sid)) for sid in sessions]}


@app.get("/api/batches/{batch_id}")
def get_batch(batch_id: str):
    b = storage.get_batch(batch_id)
    if not b:
        _404("Пакет не найден")
    rows = []
    for sid in b["sessionIds"]:
        s = storage.get_session(sid)
        if not s:
            continue
        st = _stats(sid)
        first = s["files"][0] if s["files"] else {}
        rows.append({
            "sessionId": sid,
            "fileName": first.get("name", s["title"]),
            "status": s["status"],
            "statementsCount": st["statementsCount"],
            "errorsCount": st["errorsCount"],
            "tokensTotal": st["tokensTotal"],
            "totalMs": first.get("processingMs") or st["totalLatencyMs"],
        })
    return {"id": b["id"], "createdAt": b["createdAt"], "rows": rows}


# ---------- сообщения и чат ----------

@app.get("/api/sessions/{session_id}/messages")
def list_messages(session_id: str, mode: Literal["draft", "qa"] | None = None):
    _get(session_id)
    return storage.list_messages(session_id, mode)


class ChatIn(BaseModel):
    mode: Literal["draft", "qa"]
    content: str


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _chat_prompt(session: dict, mode: str, question: str, chunks: list[dict]) -> tuple[str, str]:
    history = [m for m in storage.list_messages(session["id"], mode) if m["role"] in ("user", "assistant")]
    hist_txt = "\n\n".join(
        f"{'ВРАЧ' if m['role'] == 'user' else 'АССИСТЕНТ'}: {m['content']}" for m in history[-6:]
    )
    parts = []
    if mode == "draft":
        facts = session["_ctx"].get("facts")
        if facts:
            parts.append(f"ФАКТЫ ПАЦИЕНТА:\n{facts}")
        draft = storage.get_draft(session["id"])
        if draft:
            parts.append("ТЕКУЩИЙ ЧЕРНОВИК:\n" + "\n".join(f"{i}. {s['text']}" for i, s in enumerate(draft, 1)))
    if hist_txt:
        parts.append(f"ИСТОРИЯ ДИАЛОГА:\n{hist_txt}")
    parts.append(f"ФРАГМЕНТЫ:\n{format_fragments(chunks)}")
    parts.append(f"ВОПРОС ВРАЧА:\n{question}")
    return "\n\n".join(parts), (DRAFT_CHAT_PROMPT if mode == "draft" else QA_PROMPT)


def _chat_search(question: str, ctx: dict) -> list[dict]:
    with llm.capture() as ctx["calls"]:  # выбор разделов — тоже запрос к модели, он виден во вкладке «Запросы»
        return rag.search(question, CHAT_TOP_K)


def _save_chat_call(session_id: str, mode: str, question: str, ctx: dict, result, error=None) -> None:
    try:
        entry = llm.call_entry("chat_draft" if mode == "draft" else "chat_qa", ctx["system"], ctx["prompt"],
                               result, error, temperature=0.2)
        label = "Вопрос: " + (question if len(question) <= 60 else question[:57] + "…")
        storage.save_llm_calls(session_id, storage.new_id("run"), label, [*ctx.get("calls", []), entry])
    except Exception:
        log.warning("не удалось сохранить запрос чата", exc_info=True)


@app.get("/api/sessions/{session_id}/logs")
def session_logs(session_id: str, after: int = Query(0, ge=0)):
    """Журнал обработки анкеты: строки с seq > after. Фронтенд опрашивает, пока идёт обработка."""
    _get(session_id)
    return sessionlog.get(session_id, after)


@app.get("/api/sessions/{session_id}/llm-calls")
def list_llm_calls(session_id: str):
    _get(session_id)
    return {"enabled": llm.log_prompts_enabled(), "items": storage.list_llm_calls(session_id)}


@app.post("/api/sessions/{session_id}/chat")
async def chat(session_id: str, body: ChatIn):
    session = _get(session_id)
    question = body.content.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Пустой вопрос")

    storage.save_message({
        "id": storage.new_id("msg"), "sessionId": session_id, "role": "user", "mode": body.mode,
        "content": question, "createdAt": storage.now_iso(), "status": "done",
    })
    msg = {
        "id": storage.new_id("msg"), "sessionId": session_id, "role": "assistant", "mode": body.mode,
        "content": "", "createdAt": storage.now_iso(), "status": "streaming",
    }

    call_ctx: dict = {}

    async def events():
        started = time.perf_counter()
        ttft_ms = None
        finished = False
        gen = None
        try:
            yield _sse("start", {"messageId": msg["id"], "mode": body.mode})

            t_r = time.perf_counter()
            chunks = await run_in_threadpool(_chat_search, question, call_ctx)
            retrieval_ms = int((time.perf_counter() - t_r) * 1000)
            msg["chunkRefs"] = chunks
            yield _sse("chunks", {"chunks": chunks})

            prompt, system = _chat_prompt(session, body.mode, question, chunks)
            call_ctx["prompt"], call_ctx["system"] = prompt, system
            gen = llm.stream(prompt, system)
            t_g = time.perf_counter()
            result = None
            async for kind, payload in iterate_in_threadpool(gen):
                if kind == "delta":
                    if ttft_ms is None:
                        ttft_ms = int((time.perf_counter() - started) * 1000)
                    msg["content"] += payload
                    yield _sse("delta", {"text": payload})
                else:
                    result = payload
            generation_ms = int((time.perf_counter() - t_g) * 1000)

            t_v = time.perf_counter()
            cited = rag.cite_ranks_in_text(msg["content"])
            rag.mark_cited(chunks, cited)
            verification_ms = int((time.perf_counter() - t_v) * 1000)
            total_ms = int((time.perf_counter() - started) * 1000)
            msg["timing"] = {
                "ttftMs": ttft_ms or total_ms, "totalMs": total_ms, "retrievalMs": retrieval_ms,
                "generationMs": generation_ms, "verificationMs": verification_ms,
            }
            msg["usage"] = (result or {}).get("usage")
            _save_chat_call(session_id, body.mode, question, call_ctx, result)
            msg["status"] = "done"
            msg["chunkRefs"] = chunks
            storage.save_message(msg)
            storage.touch_session(session_id)
            finished = True

            yield _sse("chunks", {"chunks": chunks})
            yield _sse("timing", msg["timing"])
            if msg["usage"]:
                yield _sse("usage", msg["usage"])
            if body.mode == "draft":
                yield _sse("draft", {"statements": storage.get_draft(session_id)})
            yield _sse("done", {"messageId": msg["id"]})
        except asyncio.CancelledError:
            # врач нажал «Стоп» — сохраняем полученный текст с пометкой «прервано»
            if not finished:
                msg["status"] = "aborted"
                msg["timing"] = {"ttftMs": ttft_ms or 0, "totalMs": int((time.perf_counter() - started) * 1000)}
                storage.save_message(msg)
                storage.touch_session(session_id)
                finished = True
            raise
        except Exception as e:
            log.exception("chat failed")
            if call_ctx.get("prompt"):
                _save_chat_call(session_id, body.mode, question, call_ctx, None, e)
            if not finished:
                msg["status"] = "error"
                msg["error"] = str(e)
                storage.save_message(msg)
                storage.touch_session(session_id)
                finished = True
            yield _sse("error", {"code": "generation_failed", "message": str(e)})
        finally:
            if not finished:  # закрытие соединения без CancelledError
                msg["status"] = "aborted"
                storage.save_message(msg)
            if gen is not None:
                try:
                    gen.close()
                except Exception:
                    pass

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/messages/{message_id}/verify")
def verify_message(message_id: str):
    """Проверка без перегенерации: все ссылки [n] в ответе указывают на реально переданные фрагменты."""
    m = storage.get_message(message_id)
    if not m:
        _404("Сообщение не найдено")
    chunks = m.get("chunkRefs") or []
    ranks = {c["rank"] for c in chunks}
    cited = rag.cite_ranks_in_text(m.get("content", ""))
    ok = bool(cited) and cited <= ranks
    rag.mark_cited(chunks, cited & ranks)
    m["verification"] = "ok" if ok else "failed"
    m["chunkRefs"] = chunks
    storage.save_message(m)
    storage.touch_session(m["sessionId"])
    return {"verification": m["verification"], "chunkRefs": chunks}


# ---------- черновик и разметка ----------

@app.get("/api/sessions/{session_id}/draft")
def get_draft(session_id: str):
    _get(session_id)
    return storage.get_draft(session_id)


@app.post("/api/sessions/{session_id}/statements/{statement_id}/verify")
def verify_statement(session_id: str, statement_id: str):
    _get(session_id)
    st = drafting.reverify_statement(session_id, statement_id)
    if not st:
        _404("Тезис не найден")
    return st


class FeedbackIn(BaseModel):
    verdict: Literal["correct", "error"]
    tags: list[str] = []
    comment: str | None = None


@app.post("/api/sessions/{session_id}/statements/{statement_id}/feedback")
def send_feedback(session_id: str, statement_id: str, body: FeedbackIn):
    _get(session_id)
    tags = [t for t in body.tags if t in ERROR_TAGS]
    if body.verdict == "error" and not tags:
        raise HTTPException(status_code=422, detail="Для ошибки нужен хотя бы один тег")
    statements = storage.get_draft(session_id)
    st = next((s for s in statements if s["id"] == statement_id), None)
    if not st:
        _404("Тезис не найден")
    st["feedback"] = {
        "statementId": statement_id,
        "verdict": body.verdict,
        "tags": tags if body.verdict == "error" else [],
        "comment": (body.comment or "").strip() or None,
        "createdAt": storage.now_iso(),
    }
    storage.save_draft(session_id, statements)
    storage.touch_session(session_id)
    return st


# ---------- экспорт ----------

def _file_response(data: bytes, fmt: str, name: str) -> Response:
    from urllib.parse import quote

    media = (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        if fmt == "docx" else "text/plain; charset=utf-8"
    )
    return Response(
        content=data, media_type=media,
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}.{fmt}"},
    )


def _build(reports, fmt: str) -> bytes:
    return exporting.build_docx(reports) if fmt == "docx" else exporting.build_txt(reports)


@app.get("/api/sessions/{session_id}/export")
def export_session(session_id: str, format: Literal["docx", "txt"] = "docx"):
    s = _get(session_id)
    return _file_response(_build([(s["title"], storage.get_draft(session_id))], format), format, s["title"])


@app.get("/api/sessions/{session_id}/report")
def session_report(session_id: str, parts: str = "draft,sources,metrics,llm", format: Literal["md", "json"] = "md"):
    """Выгрузка для анализа: черновик, источники и цитаты, метрики, полные запросы к модели."""
    from urllib.parse import quote

    s = _get(session_id)
    sel = tuple(p for p in parts.split(",") if p in report.ALL_PARTS) or report.ALL_PARTS
    data = report.build(session_id, sel, format)
    suffix = "" if set(sel) == set(report.ALL_PARTS) else " (" + ", ".join(sel) + ")"
    media = "application/json; charset=utf-8" if format == "json" else "text/markdown; charset=utf-8"
    name = f"{s['title']} — отчёт{suffix}.{format}"
    return Response(content=data, media_type=media,
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"})


@app.get("/api/batches/{batch_id}/export")
def export_batch(batch_id: str, format: Literal["docx", "txt"] = "docx"):
    b = storage.get_batch(batch_id)
    if not b:
        _404("Пакет не найден")
    reports = []
    for sid in b["sessionIds"]:
        s = storage.get_session(sid)
        if s:
            reports.append((s["title"], storage.get_draft(sid)))
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return _file_response(_build(reports, format), format, f"Пакет {stamp}")


class ProviderIn(BaseModel):
    name: str = ""
    kind: Literal["yandex", "qwen", "gemini", "gigachat", "openai"] | None = None
    apiKey: str | None = None  # пусто — не менять
    clearKey: bool = False
    baseUrl: str | None = None
    folderId: str | None = None
    scope: str | None = None
    caBundle: str | None = None
    verifySsl: bool | None = None
    cloud: bool | None = None
    models: list[str] | None = None


class ActiveIn(BaseModel):
    providerId: str
    model: str


class TestIn(BaseModel):
    model: str | None = None


def _llm_call(fn, *args):
    try:
        return fn(*args)
    except KeyError:
        raise HTTPException(status_code=404, detail="Провайдер не найден")
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/api/llm")
def llm_state():
    return providers.state()


@app.post("/api/llm/providers")
def llm_create(body: ProviderIn):
    return _llm_call(providers.create, body.model_dump())


@app.put("/api/llm/providers/{provider_id}")
def llm_update(provider_id: str, body: ProviderIn):
    return _llm_call(providers.update, provider_id, body.model_dump(exclude={"kind"}))


@app.delete("/api/llm/providers/{provider_id}")
def llm_delete(provider_id: str):
    return _llm_call(providers.delete, provider_id)


@app.put("/api/llm/active")
def llm_set_active(body: ActiveIn):
    return _llm_call(providers.set_active, body.providerId, body.model)


@app.post("/api/llm/providers/{provider_id}/test")
async def llm_test(provider_id: str, body: TestIn | None = None):
    return await run_in_threadpool(_llm_call, providers.test, provider_id, body.model if body else None)


@app.get("/api/health")
def health():
    return {"ok": True, "fakeRag": FAKE_RAG, "fakeLlm": FAKE_LLM, "llm": llm.provider_info(), "draftTopK": DRAFT_TOP_K,
            "search": RAG_SEARCH}
