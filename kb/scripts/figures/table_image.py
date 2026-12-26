"""Таблица картинкой -> строки «ячейка | ячейка», без модели.

    parse(img) -> {"size", "rows": [[текст ячейки]], "cols": [x границ], "seps": [y границ], "lines": строки OCR, "by": ...}

Границы столбцов и строк — длинные линии картинки: тёмные линии сетки, белые швы между цветными ячейками, края плашек
(перепад яркости, который тянется больше чем на 40 % высоты или ширины таблицы). Где линий нет (легенды шкал), столбцы —
промежутки между словами, общие для всех строк, а строки — строки текста. Текст ячеек — OCR (ocr.lines), строки одной
ячейки склеиваются, перенос «восприни-»+«маемая» снимается. Цветной квадратик в начале строки (легенда риска) становится
ячейкой «зелёный» / «жёлтый» / «красный».
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ocr  # noqa: E402

COVER = 0.4          # доля высоты (ширины) таблицы, которую должна пройти линия


def runs(mask_1d, min_len):
    """Отрезки True длиной >= min_len -> [(начало, конец)]."""
    out, start = [], None
    for i, v in enumerate(list(mask_1d) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    return out


def separators(gray, axis, x0, x1, y0, y1, lines):
    """Длинные линии вдоль axis (0 — вертикальные, 1 — горизонтальные) внутри рамки текста -> координаты.
    Перепады яркости внутри рамок OCR не считаются: иначе длинная строка текста сама сойдёт за линию."""
    g = gray[y0:y1, x0:x1].astype(np.int16)
    text = np.zeros(g.shape, bool)
    for l in lines:
        b = l["box"]
        text[max(0, b[1] - y0 + 2):max(0, b[3] - y0 - 1), max(0, b[0] - x0 + 2):max(0, b[2] - x0 - 1)] = True
    if axis == 0:
        e = (np.abs(np.diff(g, axis=1)) > 40) & ~text[:, 1:]
        e = e | np.roll(e, 1, axis=1) | np.roll(e, -1, axis=1)   # линия в 1–2 пикселя или под наклоном
        long_ = e.sum(axis=0) / max(1, g.shape[0])
    else:
        e = (np.abs(np.diff(g, axis=0)) > 40) & ~text[1:, :]
        e = e | np.roll(e, 1, axis=0) | np.roll(e, -1, axis=0)
        long_ = e.sum(axis=1) / max(1, g.shape[1])
    pos = [i for i, v in enumerate(long_) if v > COVER]
    merged = []
    for p in pos:                                         # линия толщиной в несколько пикселей — одна граница
        if merged and p - merged[-1][-1] <= 6:
            merged[-1].append(p)
        else:
            merged.append([p])
    off = x0 if axis == 0 else y0
    return [off + int(np.mean(m)) for m in merged]


def color_name(rgb_patch):
    import cv2
    hsv = cv2.cvtColor(rgb_patch.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    hsv = hsv[(hsv[:, 1] > 80) & (hsv[:, 2] > 60)]
    if len(hsv) < 0.5 * len(rgb_patch.reshape(-1, 3)):
        return ""
    h = float(np.median(hsv[:, 0]))
    return "зелёный" if 35 <= h <= 95 else "жёлтый" if 15 <= h < 35 else "синий" if 95 < h <= 135 else "красный"


def swatch(patch):
    """Сплошное цветное пятно в полосе -> название цвета (у текста и рамок насыщенных пикселей мало)."""
    import cv2
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    m = (hsv[..., 1] > 80) & (hsv[..., 2] > 60)
    cols_ = m.mean(axis=0) > 0.6                          # столбцы пикселей, почти целиком цветные
    idx = np.flatnonzero(cols_)
    if len(idx) < 10 or idx[-1] > len(cols_) - 8:         # квадратик с промежутком до текста, а не фон всей ячейки
        return ""
    return color_name(patch[:, cols_])


def join_lines(texts):
    out = ""
    for t in texts:
        if out.endswith("-") and t[:1].islower():
            out = out[:-1] + t                            # «восприни-» + «маемая»
        else:
            out = (out + " " + t).strip()
    return out


def gutters(lines, x0, x1, min_gap=14):
    """Общие для строк промежутки между словами -> границы столбцов (для таблиц без линий)."""
    narrow = [l for l in lines if l["box"][2] - l["box"][0] < 0.6 * (x1 - x0)]
    cover = np.zeros(x1 - x0 + 1, bool)
    for l in narrow:
        cover[max(0, l["box"][0] - x0):l["box"][2] - x0 + 1] = True
    return [x0 + (a + b) // 2 for a, b in runs(~cover, min_gap) if a > 0 and b < len(cover)]


def text_rows(lines):
    rows = []
    for l in sorted(lines, key=lambda l: (l["box"][1] + l["box"][3]) / 2):
        cy, h = (l["box"][1] + l["box"][3]) / 2, l["box"][3] - l["box"][1]
        if rows and abs(rows[-1][0] - cy) < 0.6 * h:
            rows[-1][1].append(l)
        else:
            rows.append([cy, [l]])
    return rows


def parse(img):
    import cv2
    from PIL import Image
    im = Image.open(img) if isinstance(img, (str, Path)) else img
    rgb = np.array(im.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lines = [l for l in ocr.lines(im, cls=False) if l["text"].strip()]
    if not lines:
        return None
    x0 = max(0, min(l["box"][0] for l in lines) - 40)
    x1 = min(rgb.shape[1] - 1, max(l["box"][2] for l in lines) + 40)
    y0 = max(0, min(l["box"][1] for l in lines) - 20)
    y1 = min(rgb.shape[0] - 1, max(l["box"][3] for l in lines) + 20)
    vs = separators(gray, 0, x0, x1, y0, y1, lines)
    hs = separators(gray, 1, x0, x1, y0, y1, lines)
    by = "линии"
    gv = gutters(lines, x0, x1)
    filled = lambda bs: sum(any(a <= (l["box"][0] + l["box"][2]) / 2 < b for l in lines) for a, b in zip([x0] + bs, bs + [x1]))
    if filled(sorted(gv)) > filled(sorted(vs)):            # линий меньше, чем столбцов текста (легенда без сетки)
        vs, by = gv, "промежутки"
    cols = [x0] + sorted(vs) + [x1]
    if len(hs) >= 1:
        bounds = [y0] + sorted(hs) + [y1]
        groups = [[l for l in lines if bounds[i] <= (l["box"][1] + l["box"][3]) / 2 < bounds[i + 1]] for i in range(len(bounds) - 1)]
        spans = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    else:
        tr = text_rows(lines)
        groups = [r[1] for r in tr]
        spans = [(min(l["box"][1] for l in g), max(l["box"][3] for l in g)) for g in groups]
    # надпись шире 60 % таблицы (заголовок над легендой) — отдельной строкой во всю ширину
    wide = lambda l: l["box"][2] - l["box"][0] > 0.6 * (x1 - x0)
    g2, s2 = [], []
    for g, sp in zip(groups, spans):
        w = [l for l in g if wide(l)]
        if w and len(w) < len(g):
            rest = [l for l in g if not wide(l)]
            parts = sorted([(min(l["box"][1] for l in w), w), (min(l["box"][1] for l in rest), rest)], key=lambda t: t[0])
            for _, part in parts:
                g2.append(part)
                s2.append((min(l["box"][1] for l in part), max(l["box"][3] for l in part)))
        else:
            g2.append(g)
            s2.append(sp)
    groups, spans = g2, s2
    # полоса между линиями, где во всех столбцах одинаковое число строк текста на одной высоте, — это несколько строк
    # таблицы без линий между ними (легенда в общей рамке)
    split_g, split_s = [], []
    for g, sp in zip(groups, spans):
        per_col = {}
        for l in g:
            k = int(np.searchsorted(cols, (l["box"][0] + l["box"][2]) / 2))
            per_col.setdefault(k, []).append(l)
        trs = [text_rows(v) for v in per_col.values()]
        n = {len(t) for t in trs}
        if len(per_col) >= 2 and len(n) == 1 and n.pop() >= 2:
            ys_ = [[r[0] for r in t] for t in trs]
            hgt = np.median([l["box"][3] - l["box"][1] for l in g])
            cont = lambda a, b: a.rstrip().endswith(("-", ",")) or b.lstrip()[:1] == "(" or b.lstrip()[:1].islower()
            wrapped = any(cont(" ".join(x["text"] for x in t[i][1]), " ".join(x["text"] for x in t[i + 1][1]))
                          for t in trs for i in range(len(t) - 1))
            if not wrapped and all(abs(a - b) < 0.6 * hgt for col in ys_ for a, b in zip(col, ys_[0])):
                for i in range(len(trs[0])):
                    part = [r for t in trs for r in t[i][1]]
                    split_g.append(part)
                    split_s.append((min(l["box"][1] for l in part) - 4, max(l["box"][3] for l in part) + 4))
                continue
        split_g.append(g)
        split_s.append(sp)
    groups, spans = split_g, split_s
    rows = []
    for g, (ry0, ry1) in zip(groups, spans):
        if not g:
            continue
        cells = [[] for _ in range(len(cols) - 1)]
        for l in g:
            cx = (l["box"][0] + l["box"][2]) / 2
            k = max(0, min(len(cols) - 2, int(np.searchsorted(cols, cx)) - 1))
            cells[k].append(l)
        # внутри ячейки — по строкам текста сверху вниз, в строке слева направо («0» и «— нет» — одна строка)
        row = [join_lines([" ".join(x["text"] for x in sorted(tr[1], key=lambda x: x["box"][0])) for tr in text_rows(c)])
               for c in cells]
        # цветной квадратик левее текста строки — легенда шкалы
        left = min(l["box"][0] for l in g)
        sw = ""
        if left > 20:
            patch = rgb[int(ry0) + (int(ry1) - int(ry0)) // 4: int(ry1) - (int(ry1) - int(ry0)) // 4, 0:left - 5]
            if patch.size:
                sw = swatch(patch)
        rows.append([sw] + row)
    if rows and sum(1 for r in rows if r[0]) < 2:            # цвет только в одной строке — это не легенда
        rows = [[""] + r[1:] for r in rows]
    keep = [k for k in range(len(rows[0]) if rows else 0) if any(r[k] for r in rows)]   # пустые столбцы (промежутки между плашками)
    rows = [[r[k] for k in keep] for r in rows]
    rows = [r for r in rows if any(r)]
    return {"size": list(im.size), "rows": rows, "cols": cols, "seps": hs, "lines": lines, "by": by}


def text(res):
    """Разбор -> (заголовок, текст). Строка, занявшая одну ячейку при нескольких столбцах сверху, — заголовок."""
    rows = res["rows"]
    title = ""
    if rows and sum(1 for c in rows[0] if c) == 1 and len(rows[0]) > 2 and len(rows) > 1:
        title = next(c for c in rows[0] if c)
    body = []
    for r in rows:
        filled = [c for c in r if c]
        if len(filled) == 1 and len(r) > 2:
            body.append(filled[0])                        # строка во всю ширину (подзаголовок)
        else:
            body.append(" | ".join(r).rstrip(" |"))
    return title, "\n".join(body)
