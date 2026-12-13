"""Метрики без LLM-судьи по сохранённым прогонам.

    python -m eval.report old
    python -m eval.report old new
"""
import csv
import json
import re
import sys
from pathlib import Path
from statistics import mean

from backend.drafting import quote_in_chunk

RUNS = Path(__file__).resolve().parent / "runs"
# этот тезис промпт велит писать без источников, это не ошибка модели
NO_LIMITS = "прямых ограничений в предоставленном контексте не найдено"


def numbers(s: str) -> set[str]:
    return {n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", s)}


def tokens_total(r: dict) -> int:
    """Токены всех вызовов модели (с переписыванием запроса); если журнала нет — как в черновике."""
    calls = r.get("calls") or []
    return sum(c["totalTokens"] for c in calls) if calls else r["usage"]["totalTokens"]


def row(r: dict) -> dict:
    chunks = {c["chunkId"]: c for c in r["chunks"]}
    recs = [s for s in r["statements"]
            if s["kind"] == "recommendation" and NO_LIMITS not in s["text"].lower()]
    cits = [c for s in r["statements"] for c in s["citations"]]
    found = [c for c in cits if quote_in_chunk(c["quote"], chunks[c["chunkId"]]["text"])]
    # quote_in_chunk допускает 15% расхождений, поэтому числа проверяются отдельно
    bad_numbers = [c for c in found if numbers(c["quote"]) - numbers(chunks[c["chunkId"]]["text"])]
    t = r["timing"]
    return {
        "anketa": r["meta"]["questionnaire"],
        "statements": len(r["statements"]),
        "recommendations": len(recs),
        "recs_verified": sum(s["verification"] == "ok" for s in recs),
        "recs_no_source": sum(not s["citations"] for s in recs),
        "quotes": len(cits),
        "quotes_found": len(found),
        "quotes_number_mismatch": len(bad_numbers),
        "chunks": len(r["chunks"]),
        "chunks_cited": sum(bool(c["cited"]) for c in r["chunks"]),
        "books_in_context": len({c["documentTitle"] for c in r["chunks"]}),
        "retrieval_s": round(t["retrievalMs"] / 1000, 1),
        "generation_s": round(t["generationMs"] / 1000, 1),
        "total_s": round(t["totalMs"] / 1000, 1),
        "tokens": tokens_total(r),
    }


def share(rows: list[dict], a: str, b: str) -> str:
    num, den = sum(r[a] for r in rows), sum(r[b] for r in rows)
    return f"{num}/{den} ({num / den:.0%})" if den else "нет данных"


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for label in sys.argv[1:]:
        files = sorted((RUNS / label).glob("anketa_*.json"))
        if not files:
            print(f"{label}: прогонов нет")
            continue
        rows = [row(json.loads(f.read_text(encoding="utf-8"))) for f in files]
        out = RUNS / label / "summary.csv"
        with open(out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
            w.writeheader()
            w.writerows(rows)
        print(f"\n=== {label}: анкет {len(rows)} ===")
        print("Рекомендации с подтверждённой цитатой:", share(rows, "recs_verified", "recommendations"))
        print("Найденные цитаты:                     ", share(rows, "quotes_found", "quotes"))
        print("Цитаты с расхождением в числах:       ", share(rows, "quotes_number_mismatch", "quotes_found"))
        print("Использованные фрагменты:             ", share(rows, "chunks_cited", "chunks"))
        print(f"Среднее время: поиск {mean(r['retrieval_s'] for r in rows):.1f} с, "
              f"всего {mean(r['total_s'] for r in rows):.1f} с")
        print("Таблица:", out)


if __name__ == "__main__":
    main()
