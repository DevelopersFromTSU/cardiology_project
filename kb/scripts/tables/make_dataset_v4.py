"""Данные v4 = данные v3 без изменений + два типа трудных искусственных примеров (только из обучающих книг):
  second  — новая строка с пустой первой колонкой (вторая дозировка того же препарата): answer new_row;
  mixed   — смешанный разрыв: в первых колонках начинается новая строка, в остальных дописывается ячейка сверху: answer split.
Формат запроса тот же, что в v3. Проверочные файлы совпадают с v3 (копируются под именем v4).

Запуск: python scripts/tables/make_dataset_v4.py   (после make_dataset_v3.py)
Результат: work/joints_data/v4_train.jsonl, v4_test.jsonl, v4_all_real.jsonl
"""
import json, random, re, shutil, unicodedata
from joint_format import flat, ordered
from make_dataset_pairs import cut_text, GRID, DATA, TEST_BOOKS
from make_dataset_v3 import example

PER_TYPE = 70
INDEPENDENT = re.compile(r"[A-ZА-ЯЁ0-9#«(≥≤<>]")      # так начинается самостоятельное значение, а не продолжение фразы


CONTINUES = re.compile(r"[a-zа-яё]|[-•–—]\s|[;,)]")   # продолжение оборванной фразы или следующий пункт списка
NAME = re.compile(r"[A-Za-zА-Яа-яЁё]{4}")                # в первой колонке название, а не номер пункта


def independent(cell):
    return bool(INDEPENDENT.match(flat(cell["text"])))


def second_dose(rows, k, rnd, book):
    """Строка k идёт новой строкой, но без названия в первой колонке (оно общее со строкой выше)."""
    row, prev = rows[k], rows[k - 1]
    first = [c for c in row if c["col_from"] == 0]
    rest = [c for c in row if c["col_from"] > 0 and flat(c["text"])]
    if not first or not NAME.search(first[0]["text"]) or not rest or not all(independent(c) for c in rest):
        return None
    if not any(re.search(r"\d", c["text"]) for c in rest):
        return None
    if not any(c["col_from"] == 0 and flat(c["text"]) for c in prev):
        return None
    b_row = [{**c, "text": ""} if c["col_from"] == 0 else c for c in row]
    return example(rows[:k], b_row, "new_row", [], source="synth", kind="second", book=book, pages=None)


def mixed_split(rows, k, rnd, book):
    """Ячейки строки k (не первая колонка) разрезаны, а в остальных колонках на странице Б стоят значения строки k+1."""
    upper, lower = rows[k], rows[k + 1]
    cand = [c for c in upper if c["col_from"] > 0 and len(flat(c["text"])) >= 60]
    if not cand:
        return None
    rnd.shuffle(cand)
    cut = {}
    for c in cand[:rnd.choice((1, 1, 2, 3))]:
        parts = cut_text(flat(c["text"]), rnd)
        if parts and CONTINUES.match(parts[1]) and not parts[0].endswith((".", ":")):
            cut[c["col_from"]] = (c, parts)
    if not cut:
        return None
    busy = [(c["col_from"], c["col_to"]) for c, _ in cut.values()]
    fresh = [c for c in lower if not any(min(c["col_to"], b) > max(c["col_from"], a) for a, b in busy)]
    new_values = [c for c in fresh if flat(c["text"])]
    if not any(c["col_from"] == 0 and NAME.search(c["text"]) for c in new_values) or not all(independent(c) for c in new_values):
        return None
    a_last = [{**c, "text": cut[c["col_from"]][1][0]} if c["col_from"] in cut else c for c in upper]
    b_row = fresh + [{**c, "text": parts[1]} for c, parts in cut.values()]
    return example(rows[:k] + [a_last], b_row, "split", [col + 1 for col in cut], source="synth", kind="mixed", book=book, pages=None)


def collect(make, parts, n, rnd, book, seen):
    spots = [(i, k) for i, rows in enumerate(parts) for k in range(1, len(rows) - (make is mixed_split))]
    rnd.shuffle(spots)
    spots.sort(key=lambda s: s[1] < 2)          # сначала разрезы с двумя и более строками контекста
    out, used = [], {}
    for i, k in spots:
        if len(out) >= n:
            break
        if used.get(i, 0) >= 8:
            continue
        ex = None
        for _ in range(6):                      # место разреза случайное: несколько попыток найти правдоподобное
            ex = ex or make(parts[i], k, rnd, book)
        if ex and ex["messages"][0]["content"] not in seen:
            seen.add(ex["messages"][0]["content"])
            out.append(ex)
            used[i] = used.get(i, 0) + 1
    return out


def main():
    books = []
    for gf in sorted(GRID.glob("*.json")):
        g = json.loads(gf.read_text(encoding="utf-8"))
        if not unicodedata.normalize("NFC", g["book"]).startswith(TEST_BOOKS):
            books.append((g["book"], [p["rows"] for t in g["tables"] for p in t["parts"] if len(p["rows"]) >= 2]))
    base = [json.loads(l) for l in (DATA / "v3_train.jsonl").read_text(encoding="utf-8").splitlines()]
    seen = {x["messages"][0]["content"] for x in base}
    extra = []
    for make in (second_dose, mixed_split):
        got, left = [], len(books)
        for book, parts in sorted(books, key=lambda b: len(b[1])):     # маленькие книги вперёд: недостачу доберут большие
            quota = (PER_TYPE - len(got) + left - 1) // left
            got += collect(make, parts, quota, random.Random(4), book, seen)
            left -= 1
        extra += got
        print(f"{make.__name__}: добавлено {len(got)}")
    rows = base + extra
    random.Random(4).shuffle(rows)
    (DATA / "v4_train.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")
    for name in ("test", "all_real"):
        shutil.copyfile(DATA / f"v3_{name}.jsonl", DATA / f"v4_{name}.jsonl")
    print(f"v4_train: {len(rows)} (v3: {len(base)} + новых {len(extra)}, это {len(extra) / len(rows):.0%})")


if __name__ == "__main__":
    main()
