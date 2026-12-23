"""База знаний на сайте: запросы /api/kb/* передаются сервису конвейера (FineTuningV2, scripts/kb/server.py).

Разметка, векторы и обучение живут рядом с конвейером и его библиотеками, поэтому бэкенду сайта новые зависимости не нужны.
Адрес сервиса — KB_URL в .env (по умолчанию http://127.0.0.1:8010)."""
import os

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask

from . import intents, storage

router = APIRouter()
KB_URL = (os.getenv("KB_URL") or "http://127.0.0.1:8010").rstrip("/")
# правка пересобирает книгу, чтение картинки ждёт модель — ответ может идти минуты; соединение проверяется быстро
_client = httpx.AsyncClient(base_url=KB_URL, timeout=httpx.Timeout(900, connect=3), trust_env=False)
_PASS = ("content-type", "content-length", "cache-control", "etag", "last-modified")


class GoalsIn(BaseModel):
    sessionId: str


@router.post("/api/kb-goals")
def goals(body: GoalsIn):
    """Цели поиска по анкете сессии (те же правила, что у черновика) — для золотого набора метрик.
    Слова пациента и название сессии (в нём бывает фамилия) в набор не попадают: вопросы набора может оценивать облачная модель."""
    s = storage.get_session(body.sessionId)
    if not s:
        raise HTTPException(404, "Сессия не найдена")
    text = (s["_ctx"].get("texts") or {}).get(s["files"][0]["id"] if s["files"] else None)
    if not text:
        raise HTTPException(409, "Анкета этой сессии ещё не прочитана")
    tails = [" " + a.lower()[:120] for a in intents.answers(text).splitlines() if a]
    items = []
    for i in intents.build(text):
        q = i.query
        for x in tails:  # правила дописывают в запрос слова пациента — убираем их
            q = q.removesuffix(x)
        items.append({"case": f"Анкета {s['id'][-6:]}", "goal": i.label, "query": q})
    return {"items": items}


@router.api_route("/api/kb/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
async def proxy(path: str, request: Request):
    headers = {k: v for k, v in request.headers.items() if k in ("content-type", "content-length", "if-none-match", "if-modified-since")}
    body = request.stream() if request.method in ("POST", "PUT") else None
    try:
        res = await _client.send(_client.build_request(request.method, "/" + path, params=request.query_params, headers=headers, content=body), stream=True)
    except (httpx.ConnectError, httpx.ConnectTimeout):
        raise HTTPException(503, "Сервис базы знаний не запущен. Запустите kb.ps1 (Windows) или kb.sh (Ubuntu) в папке конвейера FineTuningV2.") from None
    except httpx.HTTPError as e:
        raise HTTPException(502, f"Сервис базы знаний не ответил: {type(e).__name__}") from None
    return StreamingResponse(res.aiter_raw(), res.status_code, {k: v for k, v in res.headers.items() if k in _PASS}, background=BackgroundTask(res.aclose))
