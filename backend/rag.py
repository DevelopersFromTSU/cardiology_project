"""Поиск по клиническим рекомендациям: обёртка над pipeline/pipeline3_retrieve/retriever.py."""
import re

from . import providers
from .config import FAKE_RAG


def _retriever():
    # импорт ленивый: retriever при импорте подключается к Qdrant и тянет torch
    from pipeline.pipeline3_retrieve import retriever  # noqa: WPS433

    return retriever


def rewrite_query(facts: str) -> str:
    if FAKE_RAG:
        return " ".join(facts.split()[:25])
    retriever = _retriever()
    providers.apply_active()  # импорт retriever мог перетереть переменные окружения значениями из .env
    return retriever.rewrite_patient_query(facts)


def search(query: str, top_k: int) -> list[dict]:
    """Возвращает ChunkRef[] (camelCase, как ждёт фронтенд), rank с 1, cited=False."""
    if FAKE_RAG:
        raw = _fake_hits(query, top_k)
    else:
        raw = _retriever().hybrid_search(search_query=query, top_k=top_k)
    chunks = []
    for i, h in enumerate(raw, start=1):
        book = h.get("book") or "Клинические рекомендации"
        chunks.append(
            {
                "chunkId": str(h.get("chunk_id") or f"{book}:{h.get('page')}:{i}"),
                "documentTitle": book,
                "page": str(h.get("page", "—")),
                "clause": None,
                "score": float(h.get("score", 0.0)),
                "rank": i,
                "text": h.get("text", ""),
                "cited": False,
            }
        )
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
