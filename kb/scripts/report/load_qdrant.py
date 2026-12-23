"""Загрузка всех чанков всех книг в Qdrant (то же делает сервис базы знаний после каждой правки, scripts/kb/vectors.py).

Вектор — USER-bge-m3 по полю search_text; в payload — текст, книга, раздел, путь, страницы, ссылка на объект, пометка needs_review и её причины.
Точка = (книга, id чанка): меняются только отличающиеся точки, лишние удаляются.

    python scripts/report/load_qdrant.py                       # QDRANT_URL и KB_COLLECTION из .env.kb, по умолчанию localhost:6333, rko_guidelines
    python scripts/report/load_qdrant.py --recreate            # пересоздать коллекцию
    python scripts/report/load_qdrant.py --check "целевое давление при АГ"   # после загрузки: пробный поиск
"""
import argparse, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kb"))
import _env  # noqa: F401,E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url"); ap.add_argument("--collection"); ap.add_argument("--recreate", action="store_true"); ap.add_argument("--check")
    a = ap.parse_args()
    if a.url:
        os.environ["QDRANT_URL"] = a.url
    if a.collection:
        os.environ["KB_COLLECTION"] = a.collection
    import search, store, vectors
    vectors.ensure(vectors.client(), a.recreate)
    n = 0
    for d in store._dirs().values():
        if (d / "final/quality.json").exists():
            r = vectors.sync(store.nfc(d.name), store.read(d, "chunks.jsonl"), store.read(d, "quality.json")["chunks"])
            n += r["total"]
            print(f"  {r['total']:4}  {store.nfc(d.name)}: обновлено {r['updated']}, удалено {r['deleted']}")
    print(f"загружено {n} чанков в коллекцию «{vectors.COLLECTION}»; всего точек: {vectors.client().count(vectors.COLLECTION).count}")
    if a.check:
        for c, s in search.run(a.check, "dense", 5)[0]:
            print(f"{s:.3f} [{c['bookTitle']}] стр.{c['page']} {c['path']}: {c['text'][:100]!r}")


if __name__ == "__main__":
    main()
