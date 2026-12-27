"""Поиск по клиническим рекомендациям для черновика и чата: новая база по разделам (kb_search.py)
или прежняя (pipeline/pipeline3_retrieve/retriever.py) — по настройке RAG_SEARCH."""
import re
import time

from . import kb_search, providers, sessionlog
from .config import CHUNKS_X, DRAFT_CHAPTERS, FAKE_RAG, RAG_SEARCH


def _retriever():
    # импорт ленивый: retriever при импорте подключается к Qdrant и тянет torch
    from pipeline.pipeline3_retrieve import retriever  # noqa: WPS433

    return retriever


def rewrite_query(facts: str) -> str:
    if FAKE_RAG:
        return " ".join(facts.split()[:25])
    from pipeline.pipeline3_retrieve.query_rewriter import rewrite_patient_query  # noqa: WPS433

    if RAG_SEARCH == "old":
        _retriever()  # при импорте перетирает переменные окружения значениями из .env, поэтому он раньше apply_active
    providers.apply_active()
    return rewrite_patient_query(facts)


def _raw(query: str, top_k: int, expand: int = 3, chapters: bool | None = None) -> list[dict]:
    if FAKE_RAG:
        return _fake_hits(query, top_k)
    if RAG_SEARCH != "old":
        return kb_search.find([(query, top_k)], chapters)[0]
    return _retriever().hybrid_search(search_query=query, top_k=top_k, expand_top_neighbors=expand)


_SCORE_TABLE = re.compile(r"Шкала SCORE|Условия: \[(Мужчины|Женщины|Легенда риска)|^(?:Рисунок|Таблица) \w+: SCORE", re.M)


def _norm_text(t: str) -> str:
    t = re.sub(r"Трактат:[^\n]*", "", t)
    if RAG_SEARCH != "old":
        t = t.split("\n\n", 1)[-1]  # без пути раздела: у соседних фрагментов он одинаковый
    return re.sub(r"\W+", " ", t).lower().strip()[:300]


def _spread(hits: list[dict], per_section: int = 2) -> list[dict]:
    """Вперёд — не больше двух фрагментов из одного раздела, остальные следом. Без этого один подробный раздел
    занимает всю цель, а соседние (анализы, инструментальные обследования) в черновик не попадают."""
    first, rest, count = [], [], {}
    for h in hits:
        k = (h["book"], h["section"])
        count[k] = count.get(k, 0) + 1
        (first if count[k] <= per_section else rest).append(h)
    return first + rest


def search_intents(intents, per_intent_extra: int = 3) -> list[dict]:
    """Поиск по нескольким запросам с целями (backend/intents.py). Каждая цель получает свою квоту
    фрагментов; таблицы SCORE отбрасываются (без холестерина и при подозрении на ИБС они только шумят),
    повторы — и по номеру фрагмента, и по одинаковому тексту из разных книг — убираются.
    Фрагменты нумеруются подряд; у каждого поле intent / intentLabel."""
    chunks: list[dict] = []
    seen_ids, seen_text = set(), set()
    n = len(intents)
    new = None
    if RAG_SEARCH != "old" and not FAKE_RAG:  # новая база: все цели одним обращением, разделы для них выбираются параллельно
        new = [_spread(h) for h in kb_search.find([(f"{it.label}. {it.query}", 40) for it in intents], DRAFT_CHAPTERS)]
    for i, it in enumerate(intents, 1):
        taken, quota = 0, it.quota * CHUNKS_X
        t = time.perf_counter()
        if new is None:
            sessionlog.step("  [%d/%d] %s…", i, n, it.label)
        for h in new[i - 1] if new is not None else _raw(it.query, quota + per_intent_extra, expand=1):
            text = h.get("text", "")
            if _SCORE_TABLE.search(text):
                continue
            cid = str(h.get("chunk_id") or "")
            key = _norm_text(text)
            if (cid and cid in seen_ids) or key in seen_text:
                continue
            seen_ids.add(cid)
            seen_text.add(key)
            chunks.append(_chunk(h, len(chunks) + 1, it))
            taken += 1
            if taken >= quota:
                break
        took = f", {time.perf_counter() - t:.1f} с" if new is None else ""
        sessionlog.step("  [%d/%d] %s: %d фрагм.%s", i, n, it.label, taken, took)
    return chunks


# заголовок «## 6.1. …» или строка «2.1 Жалобы…» (номер с точкой внутри); «2. Масса тела…» из списков не считаем
_SECTION_RX = re.compile(r"^\s*(?:#+\s*(\d{1,2}(?:\.\d{1,2}){0,4})|(\d{1,2}(?:\.\d{1,2}){1,4}))\.?\s+([^\n]{3,120})", re.M)


def section_of(text: str) -> str | None:
    """Номер и название раздела КР из первого заголовка во фрагменте («6.1. Показания для госпитализации»).
    Без заголовка — None (тема фрагмента остаётся в его тексте)."""
    m = _SECTION_RX.search(re.sub(r"Трактат:[^\n]*", "", text or ""))
    if not m:
        return None
    title = m.group(3).strip().rstrip(".:")
    return f"{m.group(1) or m.group(2)} «{title[:80]}»"


def _chunk(h: dict, rank: int, intent=None) -> dict:
    book = h.get("book") or "Клинические рекомендации"
    c = {
        "chunkId": str(h.get("chunk_id") or f"{book}:{h.get('page')}:{rank}"),
        "documentTitle": book,
        "page": str(h.get("page", "—")),
        "clause": h["section"] if "section" in h else section_of(h.get("text", "")),
        "score": float(h.get("score", 0.0)),
        "rank": rank,
        "text": h.get("text", ""),
        "cited": False,
    }
    if h.get("needs_review"):
        c["needsReview"] = True  # текст распознан неуверенно и ещё не сверен с книгой
    if intent is not None:
        c["intent"] = intent.key
        c["intentLabel"] = intent.label
    return c


def search(query: str, top_k: int, chapters: bool | None = None) -> list[dict]:
    """Возвращает ChunkRef[] (camelCase, как ждёт фронтенд), rank с 1, cited=False."""
    raw = _raw(query, top_k, chapters=chapters)
    chunks = []
    for i, h in enumerate(raw, start=1):
        chunks.append(_chunk(h, i))
    return chunks


def mark_cited(chunks: list[dict], ranks: set[int]) -> list[dict]:
    for c in chunks:
        c["cited"] = c["rank"] in ranks
    return chunks


def cite_ranks_in_text(text: str) -> set[int]:
    """[3], [3, 5], [3][5] → {3, 5}"""
    found: set[int] = set()
    for grp in re.findall(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]", text):
        for n in re.split(r"\s*[,;]\s*", grp):
            if n.isdigit():
                found.add(int(n))
    return found


def _fake_hits(query: str, top_k: int) -> list[dict]:
    base = [
        ("Артериальная гипертония 2024 РКО", "31", "Целевой уровень систолического АД для большинства пациентов 18–64 лет — 120–130 мм рт. ст. при хорошей переносимости."),
        ("Артериальная гипертония 2024 РКО", "40", "Стартовая терапия — фиксированная двухкомпонентная комбинация иАПФ или БРА с дигидропиридиновым АК или диуретиком."),
        ("Хроническая сердечная недостаточность 2024 РКО", "12", "При подозрении на ХСН рекомендуется определение NT-proBNP."),
        ("Фибрилляция предсердий РКО 2025", "51", "Для оценки риска инсульта рекомендуется шкала CHA2DS2-VASc."),
        ("Нарушения липидного обмена 2023 РКО", "27", "Для пациентов очень высокого риска целевой ХС ЛНП — менее 1,4 ммоль/л."),
    ]
    out = []
    for i in range(min(top_k, 12)):
        b, p, t = base[i % len(base)]
        out.append({"book": b, "page": p, "text": f"[ЗАГЛУШКА] {t}", "score": 95 - i * 6, "chunk_id": f"fake:{i}"})
    return out
