"""Данные v3: прежний короткий формат (три последние строки страницы А целиком + первая строка Б),
но колонки по ОБЩЕЙ сетке (одинаковы на обеих страницах) и у каждой ячейки ширина в % от ширины таблицы.
У ячеек страницы А показан КОНЕЦ текста (по нему видно, оборвана ли ячейка), у Б — начало.

Запуск: python scripts/tables/make_dataset_v3.py   (стандартная библиотека; рядом лежат make_dataset_pairs.py, joint_format.py)
Результат: work/joints_data/v3_train.jsonl, v3_test.jsonl, v3_all_real.jsonl
Ответ модели: {"answer": "split" | "new_row", "cols": [номера колонок (первая колонка ячейки) страницы Б, дописывающие ячейку А]}
"""
import json, random, unicodedata
from pathlib import Path
from joint_format import flat, ordered
from make_dataset_pairs import cut_text, spanned_row, GRID, DATA, TEST_BOOKS, CUTS_PER_PART

ROW_CAP, LAST_CAP, B_CAP = 120, 250, 250

PROMPT = """Таблица из клинических рекомендаций разорвана границей страницы. Ячейка записана как [кол.с–по, ширина % таблицы] текст; (пусто) — пустая ячейка. Колонки пронумерованы по общей сетке таблицы, номера одинаковы на обеих страницах. У ячеек страницы А показан конец текста, у страницы Б начало.

Страница А, последние строки таблицы:
{tail}

Страница Б, первая строка:
{first}

Разрезала ли граница страницы ячейку посередине (текст на странице А оборван, на странице Б продолжается) или на странице Б начинается новая строка?
Ответь только JSON: {{"answer": "split" или "new_row", "cols": [номера колонок страницы Б, дописывающих ячейку страницы А]}}"""


def cell_str(c, text):
    a, b = c["col_from"] + 1, c["col_to"]
    return f"[кол.{a}–{b}, {c['width_pct']}%] {text or '(пусто)'}"


def row_a(row, cap):
    out = []
    for c in ordered(row):
        t = flat(c["text"])
        out.append(cell_str(c, ("…" + t[-cap:]) if len(t) > cap else t))
    return " | ".join(out)


def row_b(row):
    return " | ".join(cell_str(c, flat(c["text"])[:B_CAP]) for c in ordered(row))


def overlap(a, b):
    return min(a["col_to"], b["col_to"]) - max(a["col_from"], b["col_from"]) > 0


def merged_above(rows_a, first_b):
    """Ячейки, начавшиеся выше последних трёх строк (rowspan) и доходящие до низа страницы А, под которыми на Б есть ячейка."""
    out = []
    for i, row in enumerate(rows_a[:-3]):
        for c in row:
            if i + c["rowspan"] >= len(rows_a) and any(overlap(c, b) for b in first_b):
                out.append((c, len(rows_a) - i))
    return sorted(out, key=lambda x: x[0]["col_from"])


def prompt(rows_a, first_b):
    tail = rows_a[-3:]
    lines = [row_a(r, ROW_CAP) for r in tail[:-1]] + [row_a(tail[-1], LAST_CAP)]
    up = merged_above(rows_a, first_b)
    if up:
        parts = []
        for c, n in up:
            t = flat(c["text"])
            parts.append(cell_str(c, ("…" + t[-LAST_CAP:]) if len(t) > LAST_CAP else t).replace("%]", f"%, объединена на {n} строк]", 1))
        lines.append("Ячейки, начавшиеся выше этих строк и доходящие до низа страницы А: " + " | ".join(parts))
    return PROMPT.format(tail="\n".join(lines), first=row_b(first_b))


def example(rows_a, first_b, label, cols, **meta):
    ans = json.dumps({"answer": label, "cols": sorted(cols)}, ensure_ascii=False)
    return {"messages": [{"role": "user", "content": prompt(rows_a, first_b)}, {"role": "assistant", "content": ans}], **meta}


def synth(parts, n, rnd, book):
    out, used = [], {}
    pool = [rows for rows in parts if len(rows) >= 4]
    for _ in range(n * 8):
        if len(out) >= n or not pool:
            break
        idx = rnd.randrange(len(pool))
        if used.get(idx, 0) >= CUTS_PER_PART:
            continue
        rows = pool[idx]
        want = "split" if len(out) % 2 == 0 else "new_row"
        k = rnd.randrange(2, len(rows)) if want == "new_row" else rnd.randrange(1, len(rows))
        if want == "new_row":
            out.append(example(rows[:k], spanned_row(rows, k), "new_row", [], source="synth", book=book, pages=None))
        else:
            row = rows[k]
            long_cells = [c for c in row if len(c["text"]) >= 25 and cut_text(" ".join(c["text"].split()), rnd)]
            if not long_cells:
                continue
            chosen = rnd.sample(long_cells, k=2 if len(long_cells) > 1 and rnd.random() < 0.3 else 1)
            a_row, b_row, cols = [], [], []
            for c in row:
                if c in chosen:
                    x, y = cut_text(" ".join(c["text"].split()), rnd)
                    a_row.append({**c, "text": x}); b_row.append({**c, "text": y}); cols.append(c["col_from"] + 1)
                else:
                    a_row.append(c); b_row.append({**c, "text": ""})
            out.append(example(rows[:k] + [a_row], b_row, "split", cols, source="synth", book=book, pages=None))
        used[idx] = used.get(idx, 0) + 1
    return out


def main():
    train, test, all_real, disputed = [], [], [], 0
    for gf in sorted(GRID.glob("*.json")):
        g = json.loads(gf.read_text(encoding="utf-8"))
        book = g["book"]
        is_test = unicodedata.normalize("NFC", book).startswith(TEST_BOOKS)
        labels = {tuple(r["pages"]): r for r in json.loads((DATA / f"{book}.json").read_text(encoding="utf-8"))["real"]
                  if r["kind"] == "joint" and r["label"] is not None}
        parts_rows = []
        for t in g["tables"]:
            parts = t["parts"]
            for pa, pb in zip(parts, parts[1:]):
                r = labels.get((pa["page"], pb["page"]))
                if not r:
                    continue
                first_b = pb["rows"][0]
                old = sorted(r["first"], key=lambda c: c["bbox"][0])
                cols = []
                if r["label"] == "split":
                    cols = [ordered(first_b)[i]["col_from"] + 1 for i, c in enumerate(old) if c["col"] in set(r["cols"])]
                ex = example(pa["rows"], first_b, r["label"], cols, source="real", book=book, pages=r["pages"])
                dis = r["label"] != r["rule"]
                ex.update(rule=r["rule"], disputed=dis, group="спорный" if dis else ("проверка" if is_test else "обучение"))
                all_real.append(ex)
                if dis:
                    disputed += 1
                else:
                    (test if is_test else train).append(ex)
            parts_rows += [p["rows"] for p in parts]
        if not is_test:
            train += synth(parts_rows, 300, random.Random(1), book)
    random.Random(1).shuffle(train)
    for name, rows in (("v3_train", train), ("v3_test", test), ("v3_all_real", all_real)):
        (DATA / f"{name}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")
    cnt = lambda rows, k: sum(json.loads(x["messages"][1]["content"])["answer"] == k for x in rows)
    for name, rows in (("train", train), ("test", test)):
        real = [x for x in rows if x["source"] == "real"]
        print(f"{name}: {len(rows)} (настоящих {len(real)}, искусственных {len(rows) - len(real)}); split {cnt(rows, 'split')}, new_row {cnt(rows, 'new_row')}")
    print(f"спорных: {disputed}; всего настоящих: {len(all_real)}")


if __name__ == "__main__":
    main()
