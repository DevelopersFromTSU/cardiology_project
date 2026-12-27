"""Поиск в новой базе (rko_guidelines) через сервис базы знаний (kb/, адрес KB_URL).

Сервис отдаёт 60 ближайших к запросу разделов с резюме → модель, выбранная на сайте, отмечает нужные →
сервис ищет фрагменты внутри них. Разделы выбирает именно модель сайта: запрос по пациенту не должен уходить
в другую модель, если врач выбрал локальную.

RAG_SEARCH=chapters — так, как описано; vectors — без выбора разделов моделью; old — прежняя база (retriever.py)."""
import math
import re
import time

import httpx

from . import llm, sessionlog
from .config import FAKE_LLM, KB_URL, RAG_SEARCH
from .prompts import SECTIONS_PROMPT

MAX_SECTIONS = 6
# первый запрос после простоя загружает модели поиска, на процессоре поиск идёт до полутора минут
_client = httpx.Client(base_url=KB_URL, timeout=httpx.Timeout(600, connect=3), trust_env=False)
_picks: dict[tuple, list[str]] = {}  # запросы по целям у разных анкет в основном одинаковые: второй раз модель не спрашиваем


def _post(path: str, body: dict) -> list:
    try:
        r = _client.post(path, json=body)
    except (httpx.ConnectError, httpx.ConnectTimeout):
        raise RuntimeError("Сервис базы знаний не запущен, искать негде. Запустите проект заново: start.ps1 (Windows) "
                           "или bash kb/kb.sh (Ubuntu). Прежний поиск включается строкой RAG_SEARCH=old в .env") from None
    except httpx.HTTPError as e:
        raise RuntimeError(f"Сервис базы знаний не ответил: {type(e).__name__}") from None
    if r.status_code == 404:
        raise RuntimeError("Сервис базы знаний старой версии: перезапустите его (start.ps1 -Restart)")
    if r.status_code != 200:
        try:
            detail = r.json()["detail"]
        except (ValueError, KeyError, TypeError):
            detail = f"код {r.status_code}"
        raise RuntimeError(f"База знаний: {detail}")
    return r.json()["items"]


def _choose(query: str, near: list[dict]) -> list[str]:
    """Ключи разделов, которые выбрала модель (лучший первым)."""
    toc = "\n".join(f"{i}. [{s['bookTitle']}] {s['path']}" + (f" — {s['summary']}" if s["summary"] else "")
                    for i, s in enumerate(near, 1))
    r = llm.generate(f"ЗАПРОС:\n{query}\n\nОГЛАВЛЕНИЕ:\n{toc}", SECTIONS_PROMPT, temperature=0.0)
    got = llm.parse_json_object(r["text"]).get("sections") or []
    nums = dict.fromkeys(int(x) for x in got if str(x).isdigit())
    keys = [near[n - 1]["key"] for n in nums if 1 <= n <= len(near)][:MAX_SECTIONS]
    if not keys:
        raise ValueError("модель не выбрала ни одного раздела")
    return keys


def _pick(queries: list[str]) -> list[list[str]]:
    """Разделы для каждого запроса. Если модель не ответила, запрос ищется по всей базе — без выбора разделов."""
    near = _post("/sections", {"queries": queries})
    if FAKE_LLM:
        return [[s["key"] for s in n[:MAX_SECTIONS]] for n in near]
    model = llm.provider_info().get("model")
    keys = [(model, q, tuple(s["key"] for s in n)) for q, n in zip(queries, near)]
    out = [_picks.get(k, []) for k in keys]
    todo = [i for i, s in enumerate(out) if not s]
    if todo:
        sessionlog.step("  Модель выбирает разделы: запросов %d…", len(todo))
        t = time.perf_counter()
        if len(_picks) > 2000:
            _picks.clear()
        done = llm.together("sections", [lambda i=i: _choose(queries[i], near[i]) for i in todo])
        for i, (got, err) in zip(todo, done):
            if err is None:
                out[i] = _picks[keys[i]] = got
            else:
                sessionlog.warn("Разделы не выбраны (%s: %s) — ищу по всей базе: %s", type(err).__name__, err, queries[i][:60])
        sessionlog.step("  Разделы выбраны за %.1f с", time.perf_counter() - t)
    return out


def find(queries: list[tuple[str, int]], chapters: bool | None = None) -> list[list[dict]]:
    """[(запрос, сколько фрагментов)] → для каждого запроса фрагменты в том же виде, что отдаёт retriever.hybrid_search.
    chapters — выбирать ли разделы моделью (не задано — по RAG_SEARCH)."""
    qs = [q for q, _ in queries]
    picked = _pick(qs) if (RAG_SEARCH == "chapters" if chapters is None else chapters) else [[] for _ in qs]
    items = [{"q": q, "sections": s, "top": top} for (q, top), s in zip(queries, picked)]
    return [[_hit(v) for v in found] for found in _post("/search/sections", {"items": items})]


_BRACKET = re.compile(r"\s*\(группы? заболеван.*$", re.I)  # «(группы заболеваний или состояний)» есть почти в каждом названии


def _hit(v: dict) -> dict:
    return {
        "text": v["text"],
        "page": str(v.get("page") or "—"),
        "score": round(100 / (1 + math.exp(-v["score"])), 1),  # оценка реранкера в проценты
        "book": v["bookTitle"],
        "chunk_id": v["key"],
        "section": _BRACKET.sub("", v["path"].split(" › ")[-1])[:120],
        "needs_review": v["needsReview"],
    }
