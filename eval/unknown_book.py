"""Фрагменты без названия книги (unknown_book) в коллекции Qdrant: проверка и удаление.

    python -m eval.unknown_book            # проверка: на что похожи эти фрагменты (ничего не меняет)
    python -m eval.unknown_book --delete   # снимок коллекции + удаление фрагментов без поля book

Проверка берёт каждый фрагмент unknown_book и ищет самый похожий фрагмент (по dense-вектору) среди
книг с названием. Если почти у всех есть близкий двойник в «Артериальная гипертония 2024 РКО» —
это вторая копия той же КР, её можно удалять.
"""
import argparse
import sys
from collections import Counter

NO_BOOK = None  # заполняется после импорта qdrant-моделей


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--delete", action="store_true", help="сделать снимок коллекции и удалить фрагменты без book")
    ap.add_argument("--sample", type=int, default=0, help="проверить только N фрагментов (0 — все)")
    args = ap.parse_args()

    from backend import rag

    r = rag._retriever()
    m, q, col = r.models, r.qdrant, r.COLLECTION_NAME
    no_book = m.Filter(must=[m.IsEmptyCondition(is_empty=m.PayloadField(key="book"))])
    has_book = m.Filter(must_not=[m.IsEmptyCondition(is_empty=m.PayloadField(key="book"))])

    ids, offset = [], None
    while True:
        pts, offset = q.scroll(collection_name=col, scroll_filter=no_book, limit=512, offset=offset,
                               with_payload=False, with_vectors=False)
        ids += [p.id for p in pts]
        if offset is None:
            break
    print(f"Коллекция {col}: фрагментов без названия книги — {len(ids)}")
    if not ids:
        return

    if not args.delete:
        sample = ids[: args.sample] if args.sample else ids
        books, sims = Counter(), []
        for pid in sample:
            res = q.query_points(collection_name=col, query=pid, using="dense", query_filter=has_book,
                                 limit=1, with_payload=["book", "page"]).points
            if res:
                books[res[0].payload.get("book")] += 1
                sims.append(res[0].score)
        sims.sort()
        n = len(sims)
        print(f"Проверено: {n}")
        print("Ближайший двойник по книгам:", ", ".join(f"{b} — {c}" for b, c in books.most_common()))
        if n:
            q25, med = sims[n // 4], sims[n // 2]
            close = sum(s >= 0.9 for s in sims)
            print(f"Похожесть (косинус): медиана {med:.3f}, нижняя четверть {q25:.3f}, минимум {sims[0]:.3f}; "
                  f"≥0.90 у {close} из {n} ({close * 100 // n}%)")
        print("\nНичего не изменено. Для удаления: python -m eval.unknown_book --delete")
        return

    print("Делаю снимок коллекции (резервная копия внутри Qdrant)…", flush=True)
    snap = q.create_snapshot(collection_name=col)
    print(f"Снимок: {snap.name if snap else '?'}  (лежит в qdrant_data/snapshots/{col}/)")
    if input(f"Удалить {len(ids)} фрагментов без названия книги из {col}? Введите да: ").strip().lower() != "да":
        sys.exit("Отменено, ничего не удалено.")
    q.delete(collection_name=col, points_selector=m.FilterSelector(filter=no_book), wait=True)
    left = q.count(collection_name=col, count_filter=no_book, exact=True).count
    total = q.count(collection_name=col, exact=True).count
    print(f"Готово. Осталось без книги: {left}; всего фрагментов в коллекции: {total}")


if __name__ == "__main__":
    main()
