"""Перезалить одну книгу в Qdrant после правки её page_N.json.

    python -m eval.kb_fix_reload "Артериальная гипертония 2024 РКО"

1. Удаляет из коллекции все фрагменты этой книги (поле book). Перед удалением спрашивает подтверждение.
2. Загружает книгу заново: pipeline/pipeline2_vectorize/vectorizer.py --book "<книга>".
Удалять нужно обязательно: если после правки фрагментов станет меньше, старые «лишние» остались бы в базе.
Резервная копия базы — скопировать папку qdrant_data, пока Qdrant остановлен (bash start.sh --stop).
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    book = sys.argv[1]
    if not (ROOT / "pipeline" / "result" / book).is_dir():
        sys.exit(f"Нет папки pipeline/result/{book}")

    from qdrant_client import QdrantClient, models
    q = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
    coll = os.getenv("COLLECTION_NAME", "medical_docs")
    flt = models.Filter(must=[models.FieldCondition(key="book", match=models.MatchValue(value=book))])
    n = q.count(coll, count_filter=flt, exact=True).count
    print(f"В коллекции {coll} фрагментов книги «{book}»: {n}")
    if n and input("Удалить их и загрузить книгу заново? Введите «да»: ").strip().lower() != "да":
        sys.exit("Отменено")
    if n:
        q.delete(coll, points_selector=models.FilterSelector(filter=flt), wait=True)
        print("Удалено.")
    subprocess.run([sys.executable, "-m", "pipeline.pipeline2_vectorize.vectorizer", "--book", book], cwd=ROOT, check=True)
    print(f"Готово. Фрагментов теперь: {q.count(coll, count_filter=flt, exact=True).count}")


if __name__ == "__main__":
    main()
