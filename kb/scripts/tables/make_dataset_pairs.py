"""Данные для обучения в формате пар (см. joint_format.py).

Запуск: python scripts/tables/make_dataset_pairs.py   (только стандартная библиотека)
Нужны work/tables_grid/*.json (grid_tables.py) и work/joints_data/*.json (метки настоящих стыков).
Результат: work/joints_data/pairs_train.jsonl, pairs_test.jsonl, pairs_all_real.jsonl.
Деление то же, что в make_dataset.py: проверка = книги TEST_BOOKS (только настоящие стыки), спорные (метка != правила) отдельно.
"""
import json, random, unicodedata
from pathlib import Path
from joint_format import build_prompt, ordered

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "work" / "joints_data"
GRID = ROOT / "work" / "tables_grid"
TEST_BOOKS = ("Артериальная гипертония", "Фибрилляция предсердий", "Хроническая сердечная недостаточность")
CUTS_PER_PART = 8


def example(rows_a, row_b, label, cells, **meta):
    ans = json.dumps({"answer": label, "cells": cells}, ensure_ascii=False)
    return {"messages": [{"role": "user", "content": build_prompt(rows_a, row_b)}, {"role": "assistant", "content": ans}], **meta}


def cut_text(text, rnd):
    words = text.split(" ")
    if len(words) < 4:
        return None
    k = max(2, min(len(words) - 2, round(len(words) * rnd.uniform(0.3, 0.7))))
    if rnd.random() < 0.25 and len(words[k]) >= 6:       # посреди слова
        m = rnd.randint(2, len(words[k]) - 2)
        return " ".join(words[:k] + [words[k][:m]]), words[k][m:] + (" " + " ".join(words[k + 1:]) if len(words) > k + 1 else "")
    return " ".join(words[:k]), " ".join(words[k:])


def spanned_row(rows, k):
    """Строка k так, как она выглядит на новой странице: колонки, занятые сверху ячейкой с rowspan, получают пустую ячейку."""
    row = [dict(c) for c in rows[k]]
    for i in range(k):
        for c in rows[i]:
            if i + c["rowspan"] > k and not any(min(x["col_to"], c["col_to"]) - max(x["col_from"], c["col_from"]) > 0 for x in row):
                row.append({**c, "text": "", "rowspan": 1})
    return row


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
            row_b = spanned_row(rows, k)
            out.append(example(rows[:k], row_b, "new_row", [], source="synth", book=book, pages=None))
        else:
            row = rows[k]
            long_cells = [c for c in row if len(c["text"]) >= 25 and cut_text(" ".join(c["text"].split()), rnd)]
            if not long_cells:
                continue
            chosen = rnd.sample(long_cells, k=2 if len(long_cells) > 1 and rnd.random() < 0.3 else 1)
            a_row, b_row = [], []
            for c in row:
                if c in chosen:
                    x, y = cut_text(" ".join(c["text"].split()), rnd)
                    a_row.append({**c, "text": x}); b_row.append({**c, "text": y})
                else:
                    a_row.append(c); b_row.append({**c, "text": ""})
            ids = [i for i, c in enumerate(ordered(b_row), 1) if c["text"] and any(c["col_from"] == ch["col_from"] and c["col_to"] == ch["col_to"] for ch in chosen)]
            out.append(example(rows[:k] + [a_row], b_row, "split", ids, source="synth", book=book, pages=None))
        used[idx] = used.get(idx, 0) + 1
    return out


def main():
    train, test, all_real, disputed, skipped = [], [], [], 0, 0
    for gf in sorted(GRID.glob("*.json")):
        g = json.loads(gf.read_text(encoding="utf-8"))
        book = g["book"]
        is_test = unicodedata.normalize("NFC", book).startswith(TEST_BOOKS)
        jf = DATA / f"{book}.json"
        labels = {}
        for r in json.loads(jf.read_text(encoding="utf-8"))["real"]:
            if r["kind"] == "joint" and r["label"] is not None:
                labels[tuple(r["pages"])] = r
        parts_rows = []
        for t in g["tables"]:
            parts = t["parts"]
            for pa, pb in zip(parts, parts[1:]):
                r = labels.get((pa["page"], pb["page"]))
                if not r:
                    continue
                row_b = pb["rows"][0]
                first = sorted(r["first"], key=lambda c: c["bbox"][0])
                if len(first) != len(row_b):
                    skipped += 1
                    continue
                cols = set(r["cols"])
                ids = [i for i, c in enumerate(first, 1) if c["col"] in cols] if r["label"] == "split" else []
                ex = example(pa["rows"], row_b, r["label"], ids, source="real", book=book, pages=r["pages"])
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
    for name, rows in (("pairs_train", train), ("pairs_test", test), ("pairs_all_real", all_real)):
        (DATA / f"{name}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")
    cnt = lambda rows, k: sum(json.loads(x["messages"][1]["content"])["answer"] == k for x in rows)
    for name, rows in (("train", train), ("test", test)):
        real = [x for x in rows if x["source"] == "real"]
        print(f"{name}: {len(rows)} (настоящих {len(real)}, искусственных {len(rows) - len(real)}); split {cnt(rows, 'split')}, new_row {cnt(rows, 'new_row')}")
    print(f"спорных: {disputed}; пропущено из-за разного числа ячеек: {skipped}; всего настоящих: {len(all_real)}")


if __name__ == "__main__":
    main()
