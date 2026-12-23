"""Формат запроса к модели для стыка таблицы: пары «ячейка страницы Б ↔ ячейка над ней на странице А».

Ячейки берутся из work/tables_grid/*.json (общая сетка колонок: col_from, col_to, width_pct, rowspan, text).
Привязка по положению: ячейка Б сопоставляется с ячейками А, чьи колонки пересекаются с её колонками;
берётся ближайшая строка выше, где такие есть (длинные ячейки, начавшиеся много строк назад, находятся тоже).
Ответ модели: {"answer": "split" | "new_row", "cells": [номера пар страницы Б, дописывающих ячейку А]}.
"""
import re

CAP = 220

PROMPT = """Таблица из клинических рекомендаций разорвана границей страницы. Ячейки первой строки страницы Б сопоставлены по положению с ячейками над ними на странице А.

Последняя строка страницы А начинается с: «{row_a}»
Первая строка страницы Б начинается с: «{row_b}»

{pairs}

Разрезала ли граница страницы ячейку посередине (текст на странице А оборван, на странице Б продолжается) или на странице Б начинается новая строка?
Ответь только JSON: {{"answer": "split" или "new_row", "cells": [номера ячеек страницы Б, дописывающих ячейку страницы А]}}"""


def flat(text):
    return re.sub(r"\s+", " ", text).strip()


def above(rows_a, cell):
    for row in reversed(rows_a):
        found = [c for c in row if min(c["col_to"], cell["col_to"]) - max(c["col_from"], cell["col_from"]) > 0]
        if found:
            return sorted(found, key=lambda c: c["col_from"])
    return []


def ordered(row_b):
    return sorted(row_b, key=lambda c: c["col_from"])


def describe(rows_a, row_b):
    out = []
    for i, c in enumerate(ordered(row_b), 1):
        up = above(rows_a, c)
        where = f"колонки {c['col_from'] + 1}–{c['col_to']}, {c['width_pct']}% ширины" + (", на всю ширину таблицы" if c["width_pct"] >= 95 else "")
        a = " ‖ ".join(flat(t["text"])[-CAP:] or "(пусто)" for t in up) if up else "(над ней на странице А ничего нет)"
        if len(up) > 1:
            where += f", над ней {len(up)} ячейки"
        b = flat(c["text"])[:CAP] or "(пусто)"
        out.append(f"Ячейка {i} ({where})\n  А: {('…' if a and not a.startswith('(') else '')}{a}\n  Б: {b}")
    return "\n".join(out)


def build_prompt(rows_a, row_b):
    row_a = flat(rows_a[-1][0]["text"])[:60] if rows_a[-1] else ""
    first_b = ordered(row_b)
    return PROMPT.format(row_a=row_a, row_b=flat(first_b[0]["text"])[:60] if first_b else "", pairs=describe(rows_a, row_b))
