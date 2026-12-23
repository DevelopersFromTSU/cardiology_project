"""Данные v8: те же стыки и те же ответы, что в v7, но запрос другой — две последние строки страницы А и две первые страницы Б.
Раньше было три последние строки А и одна первая Б. Ответ о стыке по-прежнему только про первую строку Б.

Запуск: python scripts/tables/make_dataset_v8.py   (стандартная библиотека)
Нужны v7_train.jsonl, v7_test.jsonl, work/tables_grid/ и work/tables_grid_rko/.
Результат в work/joints_data/: v8_train.jsonl (только настоящие стыки), v8_test.jsonl (те же 46 проверочных).
Варианты (v7_mix_train) не пересобираются.
"""
import json, unicodedata
from pathlib import Path
from joint_format import flat, ordered
from make_dataset_v3 import row_a, row_b, cell_str, overlap, ROW_CAP, LAST_CAP

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "work/joints_data"
GRIDS = (ROOT / "work/tables_grid", ROOT / "work/tables_grid_rko")
TAIL, B2_CAP = 2, 150

PROMPT = """Таблица из клинических рекомендаций разорвана границей страницы. Ячейка записана как [кол.с–по, ширина % таблицы] текст; (пусто) — пустая ячейка. Колонки пронумерованы по общей сетке таблицы, номера одинаковы на обеих страницах. У ячеек страницы А показан конец текста, у страницы Б начало.

Страница А, последние строки таблицы:
{tail}

Страница Б, первые строки таблицы (вторая — для сравнения):
{first}

Вопрос только про ПЕРВУЮ строку страницы Б. Разрезала ли граница страницы ячейку посередине (текст на странице А оборван, на странице Б продолжается) или на странице Б начинается новая строка?
Ответь только JSON: {{"answer": "split" или "new_row", "cols": [номера колонок первой строки страницы Б, дописывающих ячейку страницы А]}}"""


def merged_above(rows_a, first_b):
    """Ячейки, начавшиеся выше показанных строк (rowspan) и доходящие до низа страницы А, под которыми на Б есть ячейка."""
    out = []
    for i, row in enumerate(rows_a[:-TAIL]):
        for c in row:
            if i + c["rowspan"] >= len(rows_a) and any(overlap(c, b) for b in first_b):
                out.append((c, len(rows_a) - i))
    return sorted(out, key=lambda x: x[0]["col_from"])


def prompt(rows_a, rows_b):
    tail = rows_a[-TAIL:]
    lines = [row_a(r, ROW_CAP) for r in tail[:-1]] + [row_a(tail[-1], LAST_CAP)]
    up = merged_above(rows_a, rows_b[0])
    if up:
        parts = []
        for c, n in up:
            t = flat(c["text"])
            parts.append(cell_str(c, ("…" + t[-LAST_CAP:]) if len(t) > LAST_CAP else t).replace("%]", f"%, объединена на {n} строк]", 1))
        lines.append("Ячейки, начавшиеся выше этих строк и доходящие до низа страницы А: " + " | ".join(parts))
    first = [row_b(rows_b[0])]
    if len(rows_b) > 1:
        first.append(" | ".join(cell_str(c, flat(c["text"])[:B2_CAP]) for c in ordered(rows_b[1])))
    return PROMPT.format(tail="\n".join(lines), first="\n".join(first))


def parts_index():
    index = {}
    for folder in GRIDS:
        for gf in folder.glob("*.json"):
            g = json.loads(gf.read_text(encoding="utf-8"))
            for t in g["tables"]:
                for pa, pb in zip(t["parts"], t["parts"][1:]):
                    index[(unicodedata.normalize("NFC", g["book"]), pa["page"], pb["page"])] = (pa["rows"], pb["rows"])
    return index


def convert(rows, index):
    out = []
    for x in rows:
        a, b = index[(unicodedata.normalize("NFC", x["book"]), *x["pages"])]
        old = x["messages"][0]["content"]
        assert row_b(b[0]) in old, (x["book"], x["pages"])          # первая строка Б та же, что была
        out.append({**x, "messages": [{"role": "user", "content": prompt(a, b)}, x["messages"][1]]})
    return out


def main():
    index = parts_index()
    for src, dst in (("v7_train", "v8_train"), ("v7_test", "v8_test")):
        rows = [json.loads(l) for l in (DATA / f"{src}.jsonl").read_text(encoding="utf-8").splitlines() if l]
        rows = [x for x in rows if x["source"] == "real"]
        new = convert(rows, index)
        (DATA / f"{dst}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in new) + "\n", encoding="utf-8")
        ans = [json.loads(x["messages"][1]["content"])["answer"] for x in new]
        lens = [len(x["messages"][0]["content"]) for x in new]
        print(f"{dst}: {len(new)} (split {ans.count('split')}, new_row {ans.count('new_row')}); запрос: средний {sum(lens) // len(lens)}, самый длинный {max(lens)} знаков")


if __name__ == "__main__":
    main()
