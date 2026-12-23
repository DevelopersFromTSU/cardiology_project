"""Поиск в Qdrant с добором частей: нашли один кусок таблицы или схемы — достаём все её куски (книга + объект) и склеиваем.

    python scripts/report/find_table.py "бета-блокаторы противопоказания при астме"
    python scripts/report/find_table.py "вопрос" --top 3 --full     # три находки, таблицы печатать целиком

Qdrant должен быть запущен (localhost:6333, коллекция rko_guidelines). Только читает.
"""
import argparse, json, os, re, sys, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("DISABLE_KERNEL_MAPPING", "1")

import common
from qdrant_client import QdrantClient, models

HEADER = re.compile(r"; полный текст — объект [TF]\d{3}\n")


def all_parts(client, coll, book, obj):
    """Все куски одной таблицы/рисунка по порядку."""
    flt = models.Filter(must=[models.FieldCondition(key="book_title", match=models.MatchValue(value=book)),
                              models.FieldCondition(key="object", match=models.MatchValue(value=obj))])
    pts, _ = client.scroll(coll, scroll_filter=flt, limit=500, with_payload=True)
    return sorted((p.payload for p in pts), key=lambda p: p["part"])


def glue(parts):
    """Куски -> один текст: шапка таблицы и повторённые в начале куска строки схемы не дублируются."""
    out = []
    for p in parts:
        lines = HEADER.split(p["text"], maxsplit=1)[-1].split("\n")
        k = 0
        if p["part"] > 1:
            while k < len(lines) and lines[k] in out:      # повторы стоят только в начале куска
                k += 1
        out += lines[k:]
    return "\n".join(out)


def lost_words(book, obj, text):
    """Проверка: какие слова полного объекта (objects.jsonl) не попали в склеенный из Qdrant текст."""
    want = unicodedata.normalize("NFC", book)
    folder = next(d for d in (ROOT / "work/pipeline").iterdir() if unicodedata.normalize("NFC", d.name) == want)
    for line in open(folder / "final" / "objects.jsonl", encoding="utf-8"):
        o = json.loads(line)
        if o["id"] == obj:
            words = lambda s: set(re.findall(r"\w+", s))
            return words(o["text"]) - words(text), len(words(o["text"]))
    return set(), 0


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--top", type=int, default=1, help="сколько разных находок показать")
    ap.add_argument("--full", action="store_true", help="печатать склеенный текст целиком")
    ap.add_argument("--url", default="http://localhost:6333"); ap.add_argument("--collection", default="rko_guidelines")
    a = ap.parse_args()
    client = QdrantClient(url=a.url)
    idx = common.Index()

    # 30 кандидатов из Qdrant, затем реранкер
    hits = [h.payload for h in client.query_points(a.collection, query=idx._enc([a.query])[0].tolist(), limit=30).points]
    scores = idx.v.rerank(a.query, [h.get("search_text") or h["text"] for h in hits]).tolist()
    hits = [h for _, h in sorted(zip(scores, hits), key=lambda x: -x[0])]

    seen, shown = set(), 0
    for h in hits:
        key = (h["book_title"], h.get("object") or h["id"])
        if key in seen:                       # вторая часть уже показанной таблицы
            continue
        seen.add(key); shown += 1
        print(f"\n=== находка {shown}: {h['book_title']}, стр. {h.get('page')}, тип {h['type']}")
        if not h.get("object"):
            print("обычный текст:\n" + h["text"])
        else:
            parts = all_parts(client, a.collection, h["book_title"], h["object"])
            text = glue(parts)
            lost, total = lost_words(h["book_title"], h["object"], text)
            print(h["text"].split("\n\n", 1)[-1].split("\n")[0])
            print(f"поиск попал в часть {h['part']} из {h['parts']}; добрано частей: {len(parts)}; "
                  f"склеено {len(text)} знаков; слов объекта на месте: {total - len(lost)} из {total}")
            if lost:
                print("не хватает:", ", ".join(sorted(lost)[:20]))
            print(text if a.full else text[:600] + "\n[...]\n" + text[-600:])
        if shown >= a.top:
            break


if __name__ == "__main__":
    main()
