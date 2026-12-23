"""Таблицы книги с ОБЩЕЙ сеткой колонок на все страницы таблицы + проверки.

Запуск (нужен pymupdf):
    python scripts/tables/grid_tables.py "книга.pdf"
Результат: work/tables_grid/<книга>.json и сводка в консоль.

Для каждой таблицы (цепочка частей по страницам):
  grid     — границы колонок по x (собраны со всех страниц, соседние ближе GRID_TOL pt склеены);
  cell     — col_from, col_to (какие колонки занимает; номера одни на всех страницах), width_pct (% ширины таблицы), rowspan, text.
Проверки (таблица «чистая», если прошли все):
  coverage — символов в ячейках не меньше 98% и не больше 110% от символов текста внутри рамки таблицы (ничего не потеряно и не задвоено);
  overlap  — ячейки одной строки не налезают друг на друга;
  outline  — рамки ячеек частей таблицы на разных страницах совпадают по x (допуск OUTLINE_TOL pt);
  filled   — каждая строка занимает всю ширину таблицы (с учётом ячеек, объединённых по вертикали сверху);
  merged   — внутри ячейки на несколько колонок не проходит нарисованная граница колонки (иначе ячейки слились при извлечении).
"""
import argparse, json, re
from pathlib import Path
import pymupdf
from prepare_tables import ROOT
from join_tables import page_blocks, mark_breaks, line

GRID_TOL, OUTLINE_TOL = 3.0, 4.0


def chars(text):
    return len(re.sub(r"\s+", "", text))


def build_grid(parts):
    # строка из одной ячейки на всю ширину (подзаголовок, сноска) колонок не задаёт: берём строки хотя бы из двух ячеек
    rows = [row for _, b in parts for row in b["rows"] if len(row) > 1] or [row for _, b in parts for row in b["rows"]]
    edges = sorted(x for row in rows for c in row for x in (c["bbox"][0], c["bbox"][2]))
    grid = []
    for x in edges:
        if grid and x - grid[-1][-1] <= GRID_TOL:
            grid[-1].append(x)
        else:
            grid.append([x])
    return [sum(g) / len(g) for g in grid]


def index(grid, x):
    return min(range(len(grid)), key=lambda i: abs(grid[i] - x))


def vertical_lines(page):
    """Вертикальные линии страницы (x, y0, y1): отрезки, тонкие прямоугольники и стороны обведённых рамок."""
    out = []
    for d in page.get_drawings():
        for it in d["items"]:
            if it[0] == "l" and abs(it[1].x - it[2].x) < 1:
                out.append((it[1].x, min(it[1].y, it[2].y), max(it[1].y, it[2].y)))
            elif it[0] == "re":
                r = it[1]
                if r.width < 2:
                    out.append(((r.x0 + r.x1) / 2, r.y0, r.y1))
                elif "s" in d["type"]:
                    out += [(r.x0, r.y0, r.y1), (r.x1, r.y0, r.y1)]
    return out


def crossed(vlines, bbox, grid):
    """Внутри ячейки проходит линия границы колонки: значит, несколько ячеек слились в одну."""
    x0, y0, x1, y1 = bbox
    for x in grid:
        if x0 + GRID_TOL < x < x1 - GRID_TOL:
            covered = sum(max(0, min(b, y1) - max(a, y0)) for lx, a, b in vlines if abs(lx - x) <= GRID_TOL)
            if covered > 0.5 * (y1 - y0):
                return True
    return False


def check_table(doc, parts):
    grid = build_grid(parts)
    width = grid[-1] - grid[0]
    problems = []
    out_parts = []
    for p, b in parts:
        rows = []
        covered = {}                                    # строка -> занятые колонки сверху (rowspan)
        cells_chars = 0
        vlines = vertical_lines(doc[p - 1])
        for r, row in enumerate(b["rows"]):
            used = set(covered.get(r, ()))
            out = []
            for c in sorted(row, key=lambda c: c["bbox"][0]):
                i, j = index(grid, c["bbox"][0]), index(grid, c["bbox"][2])
                cols = set(range(i, j))
                if len(cols) > 1 and crossed(vlines, c["bbox"], grid):
                    problems.append(f"merged p{p} строка {r + 1}")
                if cols & used:
                    problems.append(f"overlap p{p} строка {r + 1}")
                used |= cols
                for k in range(1, c["rowspan"]):
                    covered.setdefault(r + k, set()).update(cols)
                cells_chars += chars(c["text"])
                out.append({"col_from": i, "col_to": j, "width_pct": round(100 * (grid[j] - grid[i]) / width), "rowspan": c["rowspan"], "text": c["text"]})
            if used != set(range(len(grid) - 1)):
                problems.append(f"filled p{p} строка {r + 1}")
            rows.append(out)
        boxes = [c["bbox"] for row in b["rows"] for c in row]       # область самих ячеек: подпись «Таблица ...» над ней не считаем
        area = pymupdf.Rect(min(x[0] for x in boxes), min(x[1] for x in boxes), max(x[2] for x in boxes), max(x[3] for x in boxes))
        region = " ".join(w[4] for w in doc[p - 1].get_text("words", clip=area))
        ratio = cells_chars / max(1, chars(region))
        if not 0.98 <= ratio <= 1.10:      # сверху допуск шире: слова, обрезанные границей ячейки, мы берём целиком, рамка их не видит
            problems.append(f"coverage p{p} {ratio:.2f}")
        out_parts.append({"page": p, "bbox": b["bbox"], "rows": rows})
    multi = [m for m in ([c for row in b["rows"] if len(row) > 1 for c in row] for _, b in parts) if m]    # часть из одних одноячеечных строк (сноска) рамку не задаёт
    x0s = [min(c["bbox"][0] for c in m) for m in multi] or [0]; x1s = [max(c["bbox"][2] for c in m) for m in multi] or [0]
    if max(x0s) - min(x0s) > OUTLINE_TOL or max(x1s) - min(x1s) > OUTLINE_TOL:
        problems.append("outline")
    return {"grid": [round(x, 1) for x in grid], "parts": out_parts, "problems": problems}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    a = ap.parse_args()
    doc = pymupdf.open(a.pdf)
    book = Path(a.pdf).stem
    pages = {p: page_blocks(doc, p) for p in range(1, doc.page_count + 1)}
    mark_breaks(pages)
    chains, cur = [], None
    for p, blocks in pages.items():
        for b in blocks:
            if b["type"] != "table":
                continue
            if b.get("continues_prev") and cur and not line(b["rows"][0]).startswith("Таблица"):
                cur["parts"].append((p, b))
            else:
                cur = {"title": b["title"], "parts": [(p, b)]}
                chains.append(cur)
    tables = []
    for t in chains:
        r = check_table(doc, t["parts"])
        r["title"] = t["title"]; r["pages"] = [p for p, _ in t["parts"]]
        tables.append(r)
    out = ROOT / "work" / "tables_grid"; out.mkdir(parents=True, exist_ok=True)
    (out / f"{book}.json").write_text(json.dumps({"book": book, "tables": tables}, ensure_ascii=False, indent=1), encoding="utf-8")
    kinds = {}
    for t in tables:
        for k in {x.split()[0] for x in t["problems"]}:
            kinds[k] = kinds.get(k, 0) + 1
    clean = sum(not t["problems"] for t in tables)
    multi = [t for t in tables if len(t["pages"]) > 1]
    print(f"{book[:40]}: таблиц {len(tables)} (многостраничных {len(multi)}), чистых {clean} ({100 * clean // max(1, len(tables))}%), проблемы по видам: {kinds}", flush=True)


if __name__ == "__main__":
    main()
