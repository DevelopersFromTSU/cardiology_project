"""Разрыв таблицы между страницами: шесть правил по очереди, без языковой модели.

decide(grid, pa, pb, page_a, bottom) -> {"answer": "split" | "new_row", "rule": 0..6, "check": нужно ли проверить человеку, "why": причина}
split — первая строка новой страницы дописывает последнюю строку прежней, new_row — начинается новая строка.
Вход — таблица конвейера (run_book.extract_tables): сетка колонок, части таблицы на страницах А и Б, страница А из PDF.
В конвейер пока не включено: стыки решает модель (--joints). Замеры — docs/PICTURES_AND_JOINTS.md."""
import re
import statistics as st

import pymupdf

GAP = 0.95                                    # сколько пустых строк под текстом считается «место осталось»
CONJ = set("и или а но либо то что чтобы если при для с со в во на по от до из за к ко у о об под над без через между после перед не ни как "
           "также более менее чем который которые которых его их the of and or in for with to".split())
BUL = "•●▪\xad"
SURE = {2, 3, 5}                              # эти правила верны в 221 случае из 223; остальные ответы отмечаются для проверки
WHY = {0: "на новой странице пустая строка", 1: "строка устроена иначе, чем предыдущая", 2: "под текстом осталось пустое место",
       3: "фраза разрезана", 4: "первая ячейка заполнена, других признаков нет", 5: "первая ячейка пуста, заполнена часть остальных",
       6: "первая ячейка пуста, остальные заполнены"}


def cut_phrase(a, b):
    """Фраза разрезана: сверху оборвана или снизу начата с середины."""
    a, b = a.strip(), b.strip()
    if not a or not b:
        return False
    w = re.findall(r"[^\W\d_]+", a.split("\n")[-1].lower())
    last = w[-1] if w and re.search(r"[^\W\d_]$", a) else ""
    tail = a[-160:]
    if a[-1] == ":" and b[0] in BUL:          # «…симптомов:» и дальше перечень
        return True
    if b[0] in BUL:
        return False
    return (a[-1] in ",-–—(/:" or last in CONJ or (tail.count("(") > tail.count(")") and b.count(")") > b.count("("))
            or b[0] in ")];,.%([+" or b[:1].islower())


def last_line(page, box):
    """(нижний край последней строчки текста, её высота) внутри рамки."""
    r = pymupdf.Rect(box)
    W = [w for w in page.get_text("words") if r.contains(pymupdf.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))]
    if not W:
        return None
    c = max((w[1] + w[3]) / 2 for w in W)
    L = [w for w in W if abs((w[1] + w[3]) / 2 - c) < (w[3] - w[1]) * .45]
    return max(w[3] for w in L), st.median([w[3] - w[1] for w in W])


def above(pa, b):
    """Ячейка над b и стоит ли она в последней строке; объединённая сверху ищется в строках выше."""
    rows = pa["rows"]; x = (b["col_from"] + b["col_to"]) / 2
    for i in range(len(rows) - 1, -1, -1):
        for c in rows[i]:
            if c["col_from"] <= x < c["col_to"] and (i == len(rows) - 1 or i + c["rowspan"] >= len(rows)):
                return c, i == len(rows) - 1
    return None, False


def number(s):
    m = re.match(r"\s*(\d{1,3})[.)]?(?=\s|$)", s)
    return int(m[1]) if m else None


def decide(grid, pa, pb, page_a, bottom):
    """bottom — самый низкий край таблиц в книге: насколько выше него кончилась эта."""
    A, B0 = pa["rows"][-1], pb["rows"][0]; first = B0[0]["text"].strip()
    B = [(b, *above(pa, b)) for b in B0 if b["text"].strip()]

    def out(ans, n):
        sure = n in SURE
        if not sure:                          # номера строк идут подряд или таблица кончилась заметно выше края страницы
            x, y = number(A[0]["text"]), number(first)
            sure = bool(x and y == x + 1 and len(B0) > 1) or bottom - pa["bbox"][3] > 30
        return {"answer": ans, "rule": n, "check": not sure, "why": WHY[n]}

    if not B:
        return out("split", 0)
    if first and (len(A) == 1) != (len(B0) == 1):                       # 1. подзаголовок на всю ширину, потом обычная строка, или наоборот
        return out("new_row", 1)
    cut = [cut_phrase(a["text"], b["text"]) for b, a, _ in B if a and a["text"].strip()]
    gaps = []
    for b, a, own in B:
        if a and own and a["text"].strip():
            l = last_line(page_a, (grid[int(a["col_from"])] + .5, pa["bbox"][1], grid[int(a["col_to"])] - .5, pa["bbox"][3] + 1))
            if l:
                gaps.append((pa["bbox"][3] - l[0]) / l[1])
    if gaps and max(gaps) >= (GAP if not any(cut) else 2):              # 2. строка закончилась сама, а не упёрлась в край страницы
        return out("new_row", 2)
    a0 = above(pa, B0[0])[0]
    if any(cut) and (not first or cut_phrase((a0 or {"text": ""})["text"], first) or sum(cut) >= 2 or first[0] in BUL):   # 3. фраза разрезана
        return out("split", 3)
    if first:                                                           # 4. первая ячейка начата заново
        return out("new_row", 4)
    if len(B) < len(B0) - 1 or len(B) == 1 or all(re.match(r"[•\-–\xad]", b["text"].strip()) for b, *_ in B):             # 5. дописывается прежняя строка
        return out("split", 5)
    return out("new_row", 6)                                            # 6. новая строка внутри объединённой ячейки
