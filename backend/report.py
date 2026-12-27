"""Выгрузка сессии для анализа: черновик, источники и цитаты, метрики, полные запросы к модели.

GET /api/sessions/{id}/report?parts=draft,sources,metrics,llm&format=md|json
Markdown — чтобы читать и пересылать; JSON — для скриптов сравнения моделей.
"""
import json
from collections import Counter, defaultdict
from datetime import datetime

from . import storage
from .exporting import KR_ID, STATUS

ALL_PARTS = ("draft", "sources", "metrics", "llm")
STEP_NAMES = {
    "facts": "1. Извлечение фактов из анкеты",
    "facts_retry": "1а. Факты, повтор (ответ был оборван)",
    "rewrite": "2. Поисковый запрос к базе КР (модель)",
    "sections": "2а. Выбор разделов КР",
    "draft": "3. Черновик",
    "draft_retry": "3а. Черновик, повтор (ответ был не JSON)",
    "draft_incomplete": "3б. Черновик, повтор (ответ был неполным)",
    "chat_draft": "Вопрос по черновику",
    "chat_qa": "Вопрос по рекомендациям",
}
VERIF = {"ok": "подтверждено", "failed": "не подтверждено", "pending": "без проверки по КР"}
FENCE = "````"
FINISH = {"stop": "модель закончила сама", "length": "упёрлась в предел токенов", "content_filter": "фильтр содержимого"}


def _last_draft_message(sid: str) -> dict | None:
    msgs = [m for m in storage.list_messages(sid) if m.get("role") == "system" and m.get("chunkRefs")]
    return msgs[-1] if msgs else None


def collect(sid: str, parts: tuple[str, ...] = ALL_PARTS) -> dict:
    s = storage.get_session(sid) or {}
    msg = _last_draft_message(sid) or {}
    statements = storage.get_draft(sid)
    chunks = msg.get("chunkRefs") or []
    calls = storage.list_llm_calls(sid) if "llm" in parts or "metrics" in parts else []
    data: dict = {
        "session": {"id": sid, "title": s.get("title"), "createdAt": s.get("createdAt"),
                    "files": [f.get("name") for f in s.get("files", [])]},
        "query": (s.get("_ctx") or {}).get("query"),
        "exportedAt": datetime.now().isoformat(timespec="seconds"),
        "rankByChunk": {c.get("chunkId"): c.get("rank") for c in chunks},
    }
    if "draft" in parts:
        data["statements"] = statements
    if "sources" in parts:
        cited_by: dict[str, list] = defaultdict(list)
        for i, st in enumerate(statements, 1):
            for c in st.get("citations") or []:
                cited_by[c.get("chunkId")].append({"statement": i, "section": st.get("section"),
                                                   "quote": c.get("quote"), "verification": st.get("verification")})
        data["chunks"] = [{**c, "citedBy": cited_by.get(c.get("chunkId"), [])} for c in chunks]
    if "metrics" in parts:
        v = Counter(st.get("verification") for st in statements)
        fb = Counter((st.get("feedback") or {}).get("verdict") for st in statements if st.get("feedback"))
        steps: dict[str, dict] = defaultdict(lambda: {"calls": 0, "promptTokens": 0, "completionTokens": 0, "ms": 0})
        for c in calls:
            st = steps[c.get("step") or "other"]
            st["calls"] += 1
            st["promptTokens"] += c.get("promptTokens") or 0
            st["completionTokens"] += c.get("completionTokens") or 0
            st["ms"] += c.get("ms") or 0
        by_intent = Counter(c.get("intentLabel") or "—" for c in chunks)
        cited_intent = Counter(c.get("intentLabel") or "—" for c in chunks if c.get("cited"))
        data["metrics"] = {
            "usage": msg.get("usage"), "timing": msg.get("timing"),
            "chunks": len(chunks), "cited": sum(1 for c in chunks if c.get("cited")),
            "byIntent": {k: {"found": n, "cited": cited_intent.get(k, 0)} for k, n in by_intent.items()},
            "statements": len(statements),
            "warning": msg.get("warning"),
            "verification": {k: v.get(k, 0) for k in ("ok", "failed", "pending")},
            "feedback": {"correct": fb.get("correct", 0), "error": fb.get("error", 0),
                         "unmarked": len(statements) - sum(fb.values())},
            "steps": dict(steps),
        }
    if "llm" in parts:
        data["llmCalls"] = calls
    return data


def _ms(v) -> str:
    return f"{(v or 0) / 1000:.1f} с"


def to_markdown(d: dict, parts: tuple[str, ...] = ALL_PARTS) -> str:
    s = d["session"]
    out = [f"# Отчёт по сессии — {s.get('title') or s['id']}", "",
           f"Выгружено: {d['exportedAt']}; анкета: {', '.join(x for x in s.get('files') or [] if x) or '—'}", "",
           f"_{STATUS}_", ""]
    if "metrics" in parts and d.get("metrics"):
        m = d["metrics"]
        u, t = m.get("usage") or {}, m.get("timing") or {}
        out += ["## Метрики", "", "| Показатель | Значение |", "|---|---|",
                f"| Модель | {u.get('model', '—')} |",
                f"| Токены: запрос / ответ / всего | {u.get('promptTokens', 0)} / {u.get('completionTokens', 0)} / {u.get('totalTokens', 0)} |",
                f"| Время: всего / поиск / генерация / проверка | {_ms(t.get('totalMs'))} / {_ms(t.get('retrievalMs'))} / {_ms(t.get('generationMs'))} / {_ms(t.get('verificationMs'))} |",
                f"| Фрагментов найдено / процитировано | {m['chunks']} / {m['cited']} |",
                f"| Тезисов | {m['statements']}" + (f" — **{m['warning']}**" if m.get("warning") else "") + " |",
                f"| Проверка цитат: подтверждено / не подтверждено / без проверки | {m['verification']['ok']} / {m['verification']['failed']} / {m['verification']['pending']} |",
                f"| Разметка врача: верно / ошибка / не размечено | {m['feedback']['correct']} / {m['feedback']['error']} / {m['feedback']['unmarked']} |",
                ""]
        if m.get("byIntent"):
            out += ["**Фрагменты по целям поиска**", "", "| Цель | Найдено | Процитировано |", "|---|---|---|"]
            out += [f"| {k} | {v['found']} | {v['cited']} |" for k, v in m["byIntent"].items()] + [""]
        if m.get("steps"):
            out += ["**Вызовы модели по шагам**", "", "| Шаг | Вызовов | Токены запроса | Токены ответа | Время |", "|---|---|---|---|---|"]
            out += [f"| {STEP_NAMES.get(k, k)} | {v['calls']} | {v['promptTokens']} | {v['completionTokens']} | {_ms(v['ms'])} |"
                    for k, v in m["steps"].items()] + [""]
    if d.get("query"):
        out += ["## Поисковые запросы", ""] + [f"- {q}" for q in str(d["query"]).splitlines() if q.strip()] + [""]
    if "draft" in parts and d.get("statements") is not None:
        out += ["## Черновик", ""]
        sec = None
        for i, st in enumerate(d["statements"], 1):
            if st.get("section") != sec:
                sec = st.get("section")
                out += ["", f"### {sec or 'Без раздела'}", ""]
            fb = st.get("feedback") or {}
            mark = f"; разметка: {fb.get('verdict')}" + (f" ({', '.join(fb.get('tags') or [])})" if fb.get("tags") else "") if fb else ""
            out.append(f"{i}. {st.get('text')}  \n   _{st.get('kind')}, {VERIF.get(st.get('verification'), st.get('verification'))}{mark}_")
            if fb.get("comment"):
                out.append(f"   Комментарий: {fb['comment']}")
            for c in st.get("citations") or []:
                out.append(f"   - [{d['rankByChunk'].get(c.get('chunkId'), '?')}] {KR_ID.get(c.get('documentTitle'), c.get('documentTitle'))}"
                           + (f", раздел {c['clause']}" if c.get("clause") else "") + f", с. {c.get('page')}: «{c.get('quote')}»")
        out.append("")
    if "sources" in parts and d.get("chunks") is not None:
        out += ["## Источники (фрагменты КР, переданные модели)", ""]
        for c in d["chunks"]:
            head = (f"### [{c.get('rank')}] {c.get('documentTitle')}, с. {c.get('page')}"
                    + (f", раздел {c['clause']}" if c.get("clause") else ""))
            out += [head, "",
                    f"Цель поиска: {c.get('intentLabel') or '—'}; оценка реранкера: {c.get('score')}; "
                    f"процитирован: {'да' if c.get('cited') else 'нет'}", ""]
            for cb in c.get("citedBy") or []:
                out.append(f"- тезис {cb['statement']} ({cb.get('section') or '—'}, {VERIF.get(cb.get('verification'), '')}): «{cb.get('quote')}»")
            out += ["", FENCE + "text", c.get("text") or "", FENCE, ""]
    if "llm" in parts and d.get("llmCalls") is not None:
        out += ["## Запросы к модели", ""]
        if not d["llmCalls"]:
            out += ["_Запросов не сохранено (сессия обработана до включения журнала или LLM_LOG_PROMPTS=0)._", ""]
        for c in d["llmCalls"]:
            out += [f"### {c.get('runLabel', '')} — {STEP_NAMES.get(c.get('step'), c.get('step'))}", "",
                    f"- Модель: {c.get('model') or '—'}; температура {c.get('temperature')}; предел ответа {c.get('maxTokens', '—')}",
                    f"- Токены: запрос {c.get('promptTokens', 0)}, ответ {c.get('completionTokens', 0)}"
                    + (f" (из них рассуждения {c['reasoningTokens']})" if c.get("reasoningTokens") else "")
                    + f"; время {_ms(c.get('ms'))}",
                    f"- Окончание ответа: {FINISH.get(c.get('finishReason'), c.get('finishReason') or 'не сообщено сервером')}"]
            if c.get("error"):
                out.append(f"- **Ошибка:** {c['error']}")
            if "system" not in c:
                out += ["", "_Тексты не сохранялись._", ""]
                continue
            for title, key in (("Системная инструкция", "system"), ("Сообщение", "prompt"), ("Ответ модели", "answer")):
                out += ["", f"#### {title}", "", FENCE + "text", c.get(key) or "", FENCE]
            out.append("")
    return "\n".join(out)


def build(sid: str, parts: tuple[str, ...], fmt: str) -> bytes:
    d = collect(sid, parts)
    if fmt == "json":
        return json.dumps(d, ensure_ascii=False, indent=1).encode("utf-8")
    return to_markdown(d, parts).encode("utf-8")
