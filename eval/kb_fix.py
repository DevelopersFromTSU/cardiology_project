"""Точечные исправления базы знаний: ошибки, найденные сверкой с PDF (eval/kb_audit.py) и проверенные глазами.

    python -m eval.kb_fix            # показать, что будет исправлено (ничего не меняет)
    python -m eval.kb_fix --apply    # исправить page_N.json (старые версии — в pipeline/result/_backup/)

После --apply книгу нужно перезалить в Qdrant (команды выводятся в конце).
Каждое исправление — точная замена строки на одной странице. Если строка не найдена (уже исправлено
или текст другой), исправление пропускается, ничего не ломается. Новые ошибки добавлять в FIXES
с источником: страница PDF и цитата оттуда.
"""
import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "pipeline" / "result"

AG = "Артериальная гипертония 2024 РКО"
STEMI = "Инфаркт миокарда с подъемом сегмента ST РКО 2024"

# (книга, страница, было, стало, что в PDF)
FIXES = [
    (AG, 15, "составляет 3045%", "составляет 30–45%", "с. 15: «составляет 30–45%»"),
    (AG, 20, "или 3,434  мг/ммоль", "или 3,4–34 мг/ммоль", "с. 20: «3,4-34 мг/ммоль»"),
    (AG, 23, "гипертензию 13й степени", "гипертензию 1–3-й степени", "с. 23: «1–3-й степени»"),
    (AG, 44, "приблизительно 24 недели", "приблизительно 2–4 недели", "с. 44: «приблизительно 2-4 недели»"),
    (AG, 11, "в возрасте 6 0 лет", "в возрасте 60 лет", "с. 11: «в возрасте 60 лет и старше»"),
    (STEMI, 90, "паузах более 3000 мс", "паузах более 300 мс", "с. 90: «паузах более 300 мс»"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="записать исправления (иначе только показать)")
    a = ap.parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    changed_books = set()
    for book, page, old, new, src in FIXES:
        f = RESULT_DIR / book / f"page_{page}.json"
        if not f.exists():
            print(f"нет файла: {f}")
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        text = data.get("refined_text") or ""
        n = text.count(old)
        if n != 1:
            state = "уже исправлено" if new in text else f"строка найдена {n} раз — пропуск"
            print(f"  {book}, с. {page}: {state}")
            continue
        print(f"{'ИСПРАВЛЕНО' if a.apply else 'будет исправлено'}: {book}, с. {page}: «{old}» → «{new}»  (PDF {src})")
        if a.apply:
            backup = RESULT_DIR / "_backup" / stamp / book
            backup.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, backup / f.name)
            data["refined_text"] = text.replace(old, new)
            data.setdefault("manual_fixes", []).append({"date": stamp, "old": old, "new": new, "pdf": src})
            f.write_text(json.dumps(data, ensure_ascii=False, indent=4), encoding="utf-8")
            changed_books.add(book)
    if not a.apply:
        print("\nНичего не изменено. Чтобы исправить: python -m eval.kb_fix --apply")
        return
    if changed_books:
        print(f"\nКопии исходных файлов: pipeline/result/_backup/{stamp}/")
        print("Перезалить исправленные книги в Qdrant (старые фрагменты книги удаляются, затем загружаются заново):")
        for b in sorted(changed_books):
            print(f'  python -m eval.kb_fix_reload "{b}"')


if __name__ == "__main__":
    main()
