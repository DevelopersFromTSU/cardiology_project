"""Анкета → факты → поисковый запрос → фрагменты КР → черновик протокола (тезисы с цитатами)."""
import os
import re
import time
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

from . import calc
from . import intents as intents_mod
from . import llm, negations, rag, sessionlog, storage
from .config import DRAFT_TOP_K, FAKE_LLM
from .prompts import DRAFT_PROMPT, DRAFT_SECTIONS, FACTS_PROMPT, format_fragments


_BAD_DIR = Path(__file__).resolve().parents[1] / "logs" / "llm_bad_json"


def _dump_bad(text: str, draft: dict, attempt: int) -> None:
    """Сохранить ответ модели, который не разобрался как JSON, — чтобы потом увидеть, что пошло не так."""
    try:
        _BAD_DIR.mkdir(parents=True, exist_ok=True)
        u = draft.get("usage") or {}
        name = f"{datetime.now():%Y%m%d_%H%M%S}_try{attempt}.txt"
        head = (f"model: {u.get('model')}\nprompt_tokens: {u.get('promptTokens')}\n"
                f"completion_tokens: {u.get('completionTokens')}\nlength_chars: {len(text or '')}\n"
                f"{'-' * 60}\n")
        (_BAD_DIR / name).write_text(head + (text or "<пустой ответ>"), encoding="utf-8")
        print(f"   [draft] ответ не JSON, сохранён: logs/llm_bad_json/{name}")
    except Exception:
        pass


def _norm(s: str) -> str:
    s = s.lower().replace("ё", "е")
    s = re.sub(r"[«»\"“”„'`]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .;:")


def quote_in_chunk(quote: str, chunk_text: str) -> bool:
    """Дословная цитата есть во фрагменте (с допуском на пробелы/кавычки/мелкие расхождения)."""
    if re.search(r"\.\.\.|…", quote or ""):
        return False  # «…» = склейка или сокращение, это уже не дословная цитата
    q, t = _norm(quote), _norm(chunk_text)
    if len(q) < 8 or not t:
        return False
    if q in t:
        return True
    if re.search(r"\d", q):
        return False  # в цитате с числами (дозы, пороги, строки таблиц) допускается только точное совпадение
    m = SequenceMatcher(None, t, q, autojunk=False).find_longest_match(0, len(t), 0, len(q))
    return m.size / len(q) >= 0.85


def verify_statement(st: dict, chunks_by_id: dict[str, dict]) -> str:
    """ok — все цитаты найдены в своих фрагментах; failed — нет цитат у рекомендации или цитата не найдена;
    pending — факт из анкеты (по КР не проверяется)."""
    cits = st.get("citations") or []
    if not cits:
        return "pending" if st.get("kind") == "fact" else "failed"
    for c in cits:
        ch = chunks_by_id.get(c["chunkId"])
        if not ch or not quote_in_chunk(c.get("quote", ""), ch["text"]):
            return "failed"
    return "ok"


_SECTION_KEYS = [
    (r"жалоб", 0), (r"анамнез заболевания", 1), (r"анамнез жизни|фактор\w* риска", 2), (r"препарат|лекарств|терапи", 3),
    (r"оценк|гипотез", 4), (r"тактик|план обследования|маршрут", 5), (r"уточнить|вопрос", 6), (r"формулировк|медицинской карт", 7),
]


def normalize_section(name: str | None) -> str | None:
    """Название раздела от модели → одно из DRAFT_SECTIONS («Тактика» → «6. Тактика и план обследования»)."""
    if not name:
        return None
    s = name.lower()
    for sec in DRAFT_SECTIONS:
        if s.strip() == sec.lower():
            return sec
    for rx, idx in _SECTION_KEYS:
        if re.search(rx, s):
            return DRAFT_SECTIONS[idx]
    return name.strip()


def _section_order(st: dict) -> int:
    try:
        return DRAFT_SECTIONS.index(st.get("section") or "")
    except ValueError:
        return len(DRAFT_SECTIONS)


def _to_statements(parsed: dict, chunks: list[dict]) -> list[dict]:
    by_rank = {c["rank"]: c for c in chunks}
    by_id = {c["chunkId"]: c for c in chunks}
    out = []
    for raw in parsed.get("statements") or []:
        text = str(raw.get("text", "")).strip()
        if not text:
            continue
        kind = "fact" if raw.get("kind") == "fact" else "recommendation"
        citations, bad_ref = [], False
        for src in raw.get("sources") or []:
            try:
                n = int(src.get("n"))
            except (TypeError, ValueError, AttributeError):
                bad_ref = True
                continue
            ch = by_rank.get(n)
            quote = str(src.get("quote", "")).strip()
            if not ch or not quote_in_chunk(quote, ch["text"]):
                # модель часто путает номер соседнего фрагмента: если цитата дословно есть в другом
                # найденном фрагменте — ссылаемся на него (проверка цитаты при этом остаётся строгой)
                other = next((c for c in chunks if c is not ch and quote_in_chunk(quote, c["text"])), None)
                if other:
                    ch = other
            if not ch:
                bad_ref = True  # модель сослалась на несуществующий фрагмент
                continue
            citations.append({
                "chunkId": ch["chunkId"],
                "documentTitle": ch["documentTitle"],
                "page": ch["page"],
                "clause": ch.get("clause"),
                "quote": quote,
                "score": ch["score"],
            })
        st = {
            "id": storage.new_id("st"),
            "section": normalize_section(str(raw.get("section", "")).strip() or None),
            "kind": kind,
            "text": text,
            "citations": citations,
        }
        st["verification"] = "failed" if bad_ref else verify_statement(st, by_id)
        out.append(st)
    out.sort(key=_section_order)  # сортировка устойчивая: порядок тезисов внутри раздела сохраняется
    return out


REQUIRED_SECTIONS = DRAFT_SECTIONS[4:]  # 5–8: оценка, тактика, вопросы, формулировка — ради них черновик и нужен


def draft_gaps(statements: list[dict]) -> list[str]:
    """Чего не хватает в черновике: разделы 5–8 и минимальное число тезисов (DRAFT_MIN_STATEMENTS, по умолчанию 18)."""
    have = {s.get("section") for s in statements}
    gaps = [sec for sec in REQUIRED_SECTIONS if sec not in have]
    need = int(os.getenv("DRAFT_MIN_STATEMENTS") or 18)
    if len(statements) < need:
        gaps.append(f"тезисов {len(statements)} из минимум {need}")
    return gaps


def _gaps_text(gaps: list[str]) -> str:
    secs = [g.split(".")[0] for g in gaps if g in REQUIRED_SECTIONS]
    other = [g for g in gaps if g not in REQUIRED_SECTIONS]
    parts = ([("нет разделов " if len(secs) > 1 else "нет раздела ") + ", ".join(secs)] if secs else []) + other
    return "; ".join(parts)


FACTS_SECTIONS = 8  # разделы FACTS_PROMPT: «1. ПАСПОРТНЫЕ ДАННЫЕ» … «8. ДОПОЛНИТЕЛЬНАЯ ИНФОРМАЦИЯ»


def facts_problem(f: dict) -> str | None:
    """Что не так с ответом шага фактов: оборван сервером или пределом токенов, нет части разделов."""
    if FAKE_LLM:  # заглушка отвечает без разделов — не переспрашиваем
        return None
    if f.get("finishReason") in ("length", "error"):
        return f"ответ оборван (finishReason={f['finishReason']})"
    found = {int(m) for m in re.findall(r"(?m)^\W*(\d)\.\s*[А-ЯЁ]", f.get("text") or "")}
    missing = [n for n in range(1, FACTS_SECTIONS + 1) if n not in found]
    if len(missing) > 2:  # пара пропущенных заголовков — ещё нормально, больше — ответ оборван или сломан
        return "нет разделов " + ", ".join(map(str, missing))
    return None


def _parse_draft(prompt: str, label: str, temperature: float, attempt: int) -> tuple[dict, dict | None]:
    """Один запрос черновика → (ответ модели, разобранный JSON или None)."""
    with llm.step(label):
        draft = llm.generate(prompt, DRAFT_PROMPT, temperature=temperature)
    try:
        return draft, llm.parse_json_object(draft["text"])
    except ValueError:
        _dump_bad(draft["text"], draft, attempt)
        return draft, None


def _call_info(r: dict) -> str:
    u = r.get("usage") or {}
    fin = r.get("finishReason") or "—"
    return f"{(r.get('ms') or 0) / 1000:.1f} с, ответ {u.get('completionTokens', 0)} ток., окончание: {fin}"


def _sum_usage(*usages: dict) -> dict:
    u = {"promptTokens": 0, "completionTokens": 0, "totalTokens": 0, "model": ""}
    models = []
    for x in usages:
        for k in ("promptTokens", "completionTokens", "totalTokens"):
            u[k] += int(x.get(k) or 0)
        if x.get("model") and x["model"] not in models:
            models.append(x["model"])
    u["model"] = ", ".join(models)
    return u


def build_draft(questionnaire: str, extras: list[str]) -> dict:
    """→ {"statements", "facts", "query", "chunks", "usage", "timing"}"""
    t0 = time.perf_counter()
    source = questionnaire
    if extras:
        source += "\n\nДОПОЛНИТЕЛЬНЫЕ МАТЕРИАЛЫ:\n" + "\n\n".join(extras)

    sessionlog.step("Шаг 1/4. Извлечение фактов из анкеты — запрос к модели…")
    with llm.step("facts"):
        facts = llm.generate(source, FACTS_PROMPT, temperature=0.1)
    sessionlog.step("Факты получены: %s", _call_info(facts))
    facts_calls = [facts]
    problem = facts_problem(facts)
    if problem:  # без полных фактов черновик теряет препараты, анамнез, семью — переспрашиваем один раз
        sessionlog.warn("Факты неполные (%s) — повторный запрос", problem)
        with llm.step("facts_retry"):
            again = llm.generate(source, FACTS_PROMPT, temperature=0.1)
        sessionlog.step("Повтор фактов: %s", _call_info(again))
        facts_calls.append(again)
        if not facts_problem(again) or len(again.get("text") or "") > len(facts.get("text") or ""):
            facts = again

    t_r = time.perf_counter()
    # Поиск по целям, собранным кодом из анкеты (RAG_QUERY_MODE=intents, по умолчанию); если правила
    # ничего клинического не нашли или включён старый режим (llm) — один запрос, который пишет модель.
    mode = (os.getenv("RAG_QUERY_MODE") or "intents").strip().lower()
    found = intents_mod.build(questionnaire) if mode == "intents" else []
    if intents_mod.has_clinical(found):
        sessionlog.step("Шаг 2/4. Поиск по клиническим рекомендациям: %d целей", len(found))
        query = "\n".join(f"{i.label}: {i.query}" for i in found)
        chunks = rag.search_intents(found)
    else:
        sessionlog.step("Шаг 2/4. Поиск по рекомендациям: запрос пишет модель")
        with llm.step("rewrite"):
            query = rag.rewrite_query(facts["text"])
        chunks = rag.search(query, DRAFT_TOP_K)
    retrieval_ms = int((time.perf_counter() - t_r) * 1000)
    sessionlog.step("Поиск завершён: %d фрагментов за %.1f с", len(chunks), retrieval_ms / 1000)

    prompt = (
        f"АНКЕТА ПАЦИЕНТА (исходные ответы):\n{source.strip()}\n\n"
        f"ФАКТЫ (извлечены из анкеты):\n{facts['text'].strip()}\n\n"
        f"РАСЧЁТЫ ПРОГРАММЫ (использовать как есть):\n{calc.block(questionnaire)}\n\n"
        f"ФРАГМЕНТЫ РЕКОМЕНДАЦИЙ:\n{format_fragments(chunks)}"
    )
    calls = []  # все попытки черновика — для токенов и времени
    sessionlog.step("Шаг 3/4. Черновик — запрос к модели (промпт %d символов)…", len(prompt))
    draft, parsed = _parse_draft(prompt, "draft", 0.2, 1)
    calls.append(draft)
    sessionlog.step("Черновик получен: %s", _call_info(draft))
    if parsed is None:
        sessionlog.warn("Ответ модели не JSON — повторный запрос")
        # одна повторная попытка — модели иногда добавляют текст вокруг JSON или обрывают ответ
        draft, parsed = _parse_draft(prompt + "\n\nВерни ТОЛЬКО JSON-объект.", "draft_retry", 0.1, 2)
        calls.append(draft)
        if parsed is None:
            raise ValueError("Модель вернула не JSON")

    t_v = time.perf_counter()
    statements = _to_statements(parsed, chunks)
    verification_ms = int((time.perf_counter() - t_v) * 1000)

    # Неполный черновик (модель закончила раньше: нет тактики, вопросов, формулировки) — переспрашиваем
    # один раз и оставляем более полный вариант. Если и он неполный — врач увидит предупреждение.
    gaps = draft_gaps(statements)
    if statements and gaps and (os.getenv("DRAFT_COMPLETE_RETRY") or "1").strip() not in ("0", "false", "no"):
        why = " (ответ оборвался на пределе токенов)" if draft.get("finishReason") == "length" else ""
        sessionlog.warn("Черновик неполный%s: %s — повторный запрос", why, _gaps_text(gaps))
        note = (f"\n\nВНИМАНИЕ: прошлый ответ был неполным — {_gaps_text(gaps)}. Верни ПОЛНЫЙ черновик: все 8 разделов "
                "по порядку, 18–30 тезисов, разделы 6–8 обязательны. Только JSON-объект.")
        draft2, parsed2 = _parse_draft(prompt + note, "draft_incomplete", 0.2, 3)
        calls.append(draft2)
        sessionlog.step("Повтор черновика: %s", _call_info(draft2))
        if parsed2 is not None:
            st2 = _to_statements(parsed2, chunks)
            if (len(draft_gaps(st2)), -len(st2)) < (len(gaps), -len(statements)):
                statements, draft, gaps = st2, draft2, draft_gaps(st2)
    if not statements:
        raise ValueError("Модель не вернула ни одного тезиса")
    n_neg = negations.mark(questionnaire, statements)  # «отрицает», где в анкете «нет данных» → «Требует проверки»
    if n_neg:
        sessionlog.warn("Тезисов с отрицанием там, где в анкете «нет данных»: %d — помечены «Требует проверки»", n_neg)
    warning = f"Черновик неполный: {_gaps_text(gaps)}. Проверьте или запустите обработку повторно." if gaps else None

    n_cit = sum(len(s["citations"]) for s in statements)
    n_bad = sum(1 for s in statements if s.get("verification") == "failed")
    sessionlog.step("Шаг 4/4. Проверка цитат: %d тезисов, %d цитат, не подтверждено тезисов: %d",
                    len(statements), n_cit, n_bad)
    cited_ids = {c["chunkId"] for s in statements for c in s["citations"]}
    for c in chunks:
        c["cited"] = c["chunkId"] in cited_ids

    total_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "statements": statements,
        "facts": facts["text"],
        "query": query,
        "chunks": chunks,
        "usage": _sum_usage(*(c["usage"] for c in facts_calls), *(c["usage"] for c in calls)),
        "warning": warning,
        "finishReason": draft.get("finishReason"),
        "timing": {
            "ttftMs": total_ms - verification_ms,
            "totalMs": total_ms,
            "retrievalMs": retrieval_ms,
            "generationMs": sum(c["ms"] for c in facts_calls) + sum(c["ms"] for c in calls),
            "verificationMs": verification_ms,
        },
    }


def reverify_statement(session_id: str, statement_id: str) -> dict | None:
    statements = storage.get_draft(session_id)
    st = next((s for s in statements if s["id"] == statement_id), None)
    if not st:
        return None
    chunks = {}
    for m in storage.list_messages(session_id, "draft"):
        for c in m.get("chunkRefs") or []:
            chunks[c["chunkId"]] = c
    # сомнение кода (ложное отрицание) цитатой не снимается: тезис остаётся «Требует проверки»
    st["verification"] = "failed" if st.get("doubt") else verify_statement(st, chunks)
    storage.save_draft(session_id, statements)
    storage.touch_session(session_id)
    return st
