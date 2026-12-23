"""Данные для обучения решению «стык страниц»: настоящие стыки таблиц и искусственные из целых таблиц.

Запуск (нужен pymupdf, берём из CardiologyV2):
    /d/PythonProject/CardiologyV2/.venv/Scripts/python.exe scripts/tables/build_joints.py "книга.pdf" [--synth 400]

Результат: work/joints_data/<книга>.json
    real   — настоящие стыки: таблица кончается внизу страницы, таблица начинается вверху следующей.
             tail = последние 3 строки страницы А, first = первая строка страницы Б (ячейки с col и bbox),
             rule = ответ правил кода (только для сравнения, это НЕ эталон), kind = joint | new_table (по подписи «Таблица ...»).
             label = None: ставится потом (scripts/tables/label_joints.py).
    synth  — из таблиц, целиком лежащих на одной странице: режем между строками (new_row)
             или посреди ячейки (split). Верный ответ известен заранее: label и cols уже стоят.
"""
import argparse, json, random, re
from pathlib import Path
import pymupdf
from prepare_tables import ROOT
from join_tables import page_blocks, mark_breaks, is_continuation, line

CAP = 400   # длиннее в обучающий вход не берём


def slim(row):
    return [{"col": c["col"], "bbox": c["bbox"], "text": c["text"][:CAP] if c["text"] else ""} for c in row]


def with_spanned(rows, k):
    """Строка k, как её увидели бы на новой странице: колонки, занятые ячейкой сверху (rowspan), получают пустую ячейку."""
    covered = set()
    for i in range(k):
        for c in rows[i]:
            if i + c["rowspan"] > k:
                covered.update(range(c["col"], c["col"] + c["colspan"]))
    row = [dict(c) for c in rows[k]]
    have = {c["col"] for c in row}
    for col in sorted(covered - have):
        # bbox берём у ячейки сверху в той же колонке
        src = next(c for r in reversed(rows[:k]) for c in r if c["col"] == col)
        row.append({"col": col, "rowspan": 1, "colspan": 1, "bbox": [src["bbox"][0], rows[k][0]["bbox"][1], src["bbox"][2], rows[k][0]["bbox"][3]], "text": ""})
    return sorted(row, key=lambda c: c["col"])


def cut_text(text, rnd):
    """Разрезать текст ячейки на 30-70%: чаще по границе слова, в 25% случаев посреди слова (как «индек | с»)."""
    words = text.split(" ")
    if len(words) < 4:
        return None
    k = max(2, min(len(words) - 2, round(len(words) * rnd.uniform(0.3, 0.7))))
    if rnd.random() < 0.25 and len(words[k]) >= 6:
        m = rnd.randint(2, len(words[k]) - 2)
        return " ".join(words[:k] + [words[k][:m]]), words[k][m:] + (" " if len(words) > k + 1 else "") + " ".join(words[k + 1:])
    return " ".join(words[:k]), " ".join(words[k:])


def synth(tables, n, rnd):
    out, used = [], {}
    pool = [t for t in tables if len(t["rows"]) >= 4]
    for _ in range(n * 6):
        if len(out) >= n or not pool:
            break
        want = "split" if len(out) % 2 == 0 else "new_row"
        t = rnd.choice(pool)
        if used.get(id(t), 0) >= 8:                      # одну таблицу режем не больше 8 раз
            continue
        used[id(t)] = used.get(id(t), 0) + 1
        rows = t["rows"]
        k = rnd.randrange(2, len(rows)) if want == "new_row" else rnd.randrange(1, len(rows))
        if want == "new_row":
            out.append({"source": "synth", "label": "new_row", "cols": [], "tail": [slim(r) for r in rows[max(0, k - 3):k]],
                        "first": slim(with_spanned(rows, k))})
            continue
        row = rows[k]
        long_cells = [c for c in row if len(c["text"]) >= 25 and cut_text(c["text"].replace("\n", " "), rnd)]
        if not long_cells:
            continue
        chosen = rnd.sample(long_cells, k=2 if len(long_cells) > 1 and rnd.random() < 0.3 else 1)
        a_row, b_row, cols = [], [], []
        for c in row:
            if c in chosen:
                x, y = cut_text(c["text"].replace("\n", " "), rnd)
                a_row.append({**c, "text": x}); b_row.append({**c, "text": y}); cols.append(c["col"])
            else:
                a_row.append(c); b_row.append({**c, "text": ""})
        out.append({"source": "synth", "label": "split", "cols": sorted(cols),
                    "tail": [slim(r) for r in rows[max(0, k - 2):k]] + [slim(a_row)], "first": slim(b_row)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--synth", type=int, default=300, help="сколько искусственных стыков с книги")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    doc = pymupdf.open(a.pdf)
    book = Path(a.pdf).stem
    pages = {p: page_blocks(doc, p) for p in range(1, doc.page_count + 1)}
    mark_breaks(pages)
    real, whole = [], []
    for p, blocks in pages.items():
        for i, b in enumerate(blocks):
            if b["type"] != "table":
                continue
            if b.get("continues_prev") and pages.get(p - 1):
                prev = pages[p - 1][-1]
                first = b["rows"][0]
                kind = "new_table" if line(first).startswith("Таблица") else "joint"
                real.append({"source": "real", "book": book, "pages": [p - 1, p], "kind": kind, "label": None, "cols": [],
                             "rule": "split" if is_continuation(prev["rows"], first) else "new_row",
                             "tail": [slim(r) for r in prev["rows"][-3:]], "first": slim(first)})
            if not b.get("continues_prev") and not b.get("continues_next") and len(b["rows"]) >= 4:
                whole.append(b)
    out = ROOT / "work" / "joints_data"
    out.mkdir(parents=True, exist_ok=True)
    old = out / f"{book}.json"
    if old.exists():                                      # разметку настоящих стыков не теряем
        real = json.loads(old.read_text(encoding="utf-8"))["real"]
    rnd = random.Random(a.seed)
    syn = synth(whole, a.synth, rnd)
    for s in syn:
        s["book"] = book
    (out / f"{book}.json").write_text(json.dumps({"book": book, "pages": doc.page_count, "real": real, "synth": syn}, ensure_ascii=False, indent=1), encoding="utf-8")
    j = [r for r in real if r["kind"] == "joint"]
    print(f"{book}: страниц {doc.page_count}, настоящих стыков {len(j)} (split по правилам {sum(r['rule'] == 'split' for r in j)}), "
          f"новых таблиц {len(real) - len(j)}, целых таблиц {len(whole)}, искусственных {len(syn)}", flush=True)


if __name__ == "__main__":
    main()
