"""Объединённые ячейки: разворачивание внутри страницы и правило «протянуть значение через стык страниц».

expand(rows)           -> матрица строка×колонка: значение объединённой (rowspan/colspan) ячейки стоит в каждой клетке, которую она занимает.
continuing(rows_a, row_b) -> пары (ячейка А, ячейка Б): объединённая по вертикали ячейка А (rowspan>1) доходит до низа страницы А,
                          а над ней... под ней на странице Б в тех же колонках ячейка есть. Если ячейка Б пуста — значение надо
                          протянуть на первые строки Б (carry); если в ней текст — это хвост текста ячейки А (его склеивает split).
Ячейка = словарь с text, rowspan и колонками: либо col_from/col_to (общая сетка, grid_tables.py), либо bbox (x0, x1).
Проверка на стыке 181→182 и на гипертонии: python scripts/tables/carry_rule.py
"""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def span(c):
    return (c["col_from"], c["col_to"]) if "col_from" in c else (c["bbox"][0], c["bbox"][2])


def overlap(a, b, tol=0):
    (a0, a1), (b0, b1) = span(a), span(b)
    return min(a1, b1) - max(a0, b0) > tol


def expand(rows):
    """Только для общей сетки (есть col_from/col_to)."""
    ncol = max(c["col_to"] for r in rows for c in r)
    grid = [[None] * ncol for _ in rows]
    for i, r in enumerate(rows):
        for c in r:
            for k in range(i, min(len(rows), i + c["rowspan"])):
                for j in range(c["col_from"], c["col_to"]):
                    grid[k][j] = c["text"]
    return grid


def continuing(rows_a, row_b):
    """Объединённые по вертикали ячейки А, которые касаются низа страницы А, с ячейкой Б под ними."""
    out = []
    for i, row in enumerate(rows_a):
        for a in row:
            if a["rowspan"] > 1 and i + a["rowspan"] >= len(rows_a):
                below = [b for b in row_b if overlap(a, b)]
                if below:
                    out.append((a, below))
    return out


def carry_cells(rows_a, row_b):
    """Правило carry: ячейка А продолжается вниз, а все ячейки Б под ней пусты."""
    return [a for a, below in continuing(rows_a, row_b) if all(not b["text"].strip() for b in below)]


def demo_181_182():
    g = json.loads(next((ROOT / "work" / "tables_grid").glob("Желудочковые*.json")).read_text(encoding="utf-8"))
    t = next(t for t in g["tables"] if 179 in t["pages"])
    parts = {p["page"]: p["rows"] for p in t["parts"]}
    a, b = parts[181], parts[182]
    flat = lambda s: re.sub(r"\s+", " ", s).strip()
    print("=== Стык 181→182 (таблица А3.1)")
    print("Первая строка страницы Б:")
    for c in sorted(b[0], key=lambda c: c["col_from"]):
        print(f"   колонки {c['col_from'] + 1}–{c['col_to']}, rowspan {c['rowspan']}: {flat(c['text'])[:70]!r}")
    print("Объединённые ячейки А, дошедшие до низа страницы:")
    for cell, below in continuing(a, b[0]):
        kind = "ПУСТО → протянуть (carry)" if all(not x["text"].strip() for x in below) else "в Б есть текст → хвост ячейки (склеить)"
        print(f"   колонки {cell['col_from'] + 1}–{cell['col_to']} (rowspan {cell['rowspan']}): {flat(cell['text'])[:45]!r}…  под ней на Б: {[flat(x['text'])[:25] for x in below]}  → {kind}")
    print("carry по правилу:", [(c["col_from"] + 1, c["col_to"]) for c in carry_cells(a, b[0])])


def eval_hypertension():
    """Правило против ответов модели (поле carry в answer_*.json) на таблицах гипертонии."""
    base = next((ROOT / "work" / "tables_json").glob("Артериальная*")) / "tables"
    tp = fp = fn = tn = 0
    bad = []
    for d in sorted(base.glob("t*_p*-*")):
        parts = sorted(d.glob("part_*.json"), key=lambda f: int(f.stem.split("_")[1]))
        ans = {int(f.name.split("_")[-2]): json.loads(f.read_text(encoding="utf-8")) for f in d.glob("answer_*.json")}
        loaded = [json.loads(f.read_text(encoding="utf-8")) for f in parts]
        for pa, pb in zip(loaded, loaded[1:]):
            model = set(ans[pb["page"]].get("carry", []))
            rule = {a["id"] for a in carry_cells(pa["rows"], pb["rows"][0])}
            tp += len(model & rule); fp += len(rule - model); fn += len(model - rule)
            tn += 1 if not model and not rule else 0
            if model != rule:
                bad.append((d.name, pa["page"], pb["page"], sorted(model), sorted(rule)))
    print(f"\n=== Гипертония: правило против ответов модели (carry)\nсовпало ячеек {tp}, правило лишнее {fp}, правило пропустило {fn}, стыков без carry у обоих {tn}")
    for b in bad:
        print("  расхождение:", b)


if __name__ == "__main__":
    demo_181_182()
    eval_hypertension()


# ---------------------------------------------------------------- склейка частей, затем пересчёт rowspan, затем разворачивание
def touches_bottom(rows, i, a):
    return i + a["rowspan"] >= len(rows)


def find_above(rows, b):
    """Ячейка А той же колонки (точно те же колонки), доходящая до низа части; (индекс строки, ячейка)."""
    for i in range(len(rows) - 1, -1, -1):
        for a in rows[i]:
            if (a["col_from"], a["col_to"]) == (b["col_from"], b["col_to"]) and touches_bottom(rows, i, a):
                return i, a
    return None, None


def join_parts(rows, part_b, label, log=None):
    """Присоединить следующую страницу. split: первая строка Б — продолжение последней строки А (одна строка).
    new_row: Б начинается новой строкой, но объединённая сверху ячейка (rowspan>1), под которой на Б пусто, продолжается вниз.
    label может быть списком 0/1 по ячейкам первой строки Б слева направо (joint_cells.py): все непустые 1 — split, все 0 — new_row,
    иначе ячейки с 1 дописываются в ячейку над ними (она растягивается на новую строку), остальные — новая строка."""
    rows = [[dict(c) for c in r] for r in rows]
    b = [[dict(c) for c in r] for r in part_b]
    if isinstance(label, list):
        first = sorted(b[0], key=lambda c: c["col_from"])
        filled = [v for v, c in zip(label, first) if c["text"].strip()]
        if filled and all(filled):
            label = "split"
        elif not any(label):
            label = "new_row"
        else:
            for v, c in zip(label, first):
                i, a = find_above(rows, c)
                if v and a is not None:
                    old = a["rowspan"]
                    a["text"] = (a["text"] + " " + c["text"]).strip()
                    a["rowspan"] = old + c["rowspan"]              # первая строка Б — новая строка, ячейка А растягивается на неё
                    b[0].remove(c)
                    if log is not None:
                        log.append(f"mixed: колонки {a['col_from'] + 1}–{a['col_to']}: дописана, rowspan {old} + {c['rowspan']} = {a['rowspan']}")
            label = "new_row"                                     # остальное — как новая строка (с протягиванием пустых)
    if label == "split":
        for c in b[0]:
            i, a = find_above(rows, c)
            if a is not None:
                if c["text"].strip():
                    a["text"] = (a["text"] + " " + c["text"]).strip()
                old = a["rowspan"]
                a["rowspan"] = old + c["rowspan"] - 1          # первая строка Б — та же строка, что последняя в А
                if log is not None and (old > 1 or c["rowspan"] > 1):
                    log.append(f"split: колонки {a['col_from'] + 1}–{a['col_to']}: rowspan {old} + {c['rowspan']} − 1 = {a['rowspan']}")
            else:
                rows[-1].append(c)                              # колонки нет над ней в А: новая ячейка в той же строке
        return rows + b[1:]
    for c in list(b[0]):
        i, a = find_above(rows, c)
        if a is not None and a["rowspan"] > 1 and not c["text"].strip():
            old = a["rowspan"]
            a["rowspan"] = old + c["rowspan"]                  # продолжается вниз по новым строкам
            b[0].remove(c)
            if log is not None:
                log.append(f"carry: колонки {a['col_from'] + 1}–{a['col_to']}: rowspan {old} + {c['rowspan']} = {a['rowspan']}")
    return rows + b


def assemble(parts, labels, log=None):
    rows = parts[0]["rows"]
    for k, p in enumerate(parts[1:], 1):
        rows = join_parts(rows, p["rows"], labels.get((parts[k - 1]["page"], p["page"]), "new_row"), log)
    return rows


def demo_assemble():
    g = json.loads(next((ROOT / "work" / "tables_grid").glob("Желудочковые*.json")).read_text(encoding="utf-8"))
    t = next(t for t in g["tables"] if 179 in t["pages"])
    jd = json.loads(next((ROOT / "work" / "joints_data").glob("Желудочковые*.json")).read_text(encoding="utf-8"))
    labels = {tuple(r["pages"]): r["label"] for r in jd["real"] if r["kind"] == "joint"}
    log = []
    rows = assemble(t["parts"], labels, log)
    print("\n=== Склейка таблицы А3.1, стр. 179–183. Решения по стыкам:", {k: v for k, v in labels.items() if k[0] in range(179, 183)})
    print("Пересчёт rowspan при склейке:", *log, sep="\n   ") if log else print("(rowspan не менялся)")
    grid = expand(rows)
    flat = lambda s: re.sub(r"\s+", " ", s or "").strip()
    print(f"\nПосле склейки строк: {len(rows)}; развёрнутая таблица (ячейки обрезаны):")
    for i, r in enumerate(grid, 1):
        print(f" {i:2}. " + " | ".join(flat(c)[:20].ljust(20) for c in r))


if __name__ == "__main__":
    demo_assemble()
