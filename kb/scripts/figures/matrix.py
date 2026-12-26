"""Шкала риска картинкой (SCORE2, SCORE2-OP): сетка цветных кружков с числами -> текст по строкам, без модели.

    parse(img) -> {"size", "blocks": [{"label", "rows": [{"label", "groups": [[числа]]}]}], "groups": [заголовки],
                   "cells": [{"row", "col", "value", "reads", "color", "sure", "doubt"}], "lines": строки OCR вне сетки}

Как читается:
1. Кружки — окружности Хафа на насыщенности цвета (фон шкалы серо-лиловый, кружки яркие). Радиус берётся по первому
   проходу, второй проход ищет только кружки этого размера. Легенда (кружки вне сетки) отбрасывается: у настоящей
   сетки в каждом столбце и строке много кружков.
2. Каждое число читается трижды: кириллическая модель PP-OCRv5 по инвертированному и исходному вырезу и китайско-
   английская модель RapidOCR по исходному. Берётся значение, которое дали хотя бы два чтения.
3. Проверка: в шкале риск растёт слева направо (холестерин) и снизу вверх (давление) внутри группы 4×4. Клетка без
   двух совпавших чтений или нарушающая этот рост получает пометку «проверить».
На АГ стр. 212 (384 кружка): все кружки найдены, 370 чисел верны; без пометки осталась одна ошибка.
4. Подписи: строки — текст слева от сетки, блоки (возраст) — диапазоны «65-69» между группами столбцов, группы —
   заголовки над сеткой («Женщины» над двумя группами, «Не курит» над одной).
"""
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ocr  # noqa: E402

DIGITS = str.maketrans("SsOoIl|зЗбБ", "55001113366")
RANGE = re.compile(r"^\s*[<≥>]?\d{1,3}\s*[-–]\s*\d{1,3}\s*$")


def clean(t):
    """Ответ OCR по одному кружку -> только цифры («п» — это «11» с засечками, «з» — «3»)."""
    t = t.strip()
    for a in "пПтТн":
        t = t.replace(a, "11")
    t = t.replace("ї", "1").replace("і", "1").translate(DIGITS)
    return re.sub(r"\D", "", t)


@__import__("functools").lru_cache(1)
def second_engine():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def circles(rgb):
    import cv2
    sat = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1], (5, 5), 0)
    side = max(rgb.shape[:2])

    def hough(r0, r1, dist):
        c = cv2.HoughCircles(sat, cv2.HOUGH_GRADIENT, dp=1, minDist=dist, param1=80, param2=18, minRadius=r0, maxRadius=r1)
        return [] if c is None else np.round(c[0]).astype(int).tolist()

    # радиус — по отдельным ярким пятнам почти круглой формы (у Хафа в первом проходе слишком много ложных окружностей)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = ((hsv[..., 1] > 90) & (hsv[..., 2] > 60)).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(mask)
    ws = [w for x, y, w, h, a in st[1:] if side / 150 < w < side / 15 and 0.8 < w / max(h, 1) < 1.25 and a > 0.55 * w * h]
    if len(ws) < 12:
        return []
    r = int(round(np.median(ws) / 2))
    found = hough(int(r * 0.8), int(r * 1.2) + 1, int(r * 1.6))
    def ring(c):                                         # насыщенность по кольцу внутри кружка (в центре — белая цифра)
        x, y, rr = c
        pts = [(int(x + 0.75 * rr * np.cos(t)), int(y + 0.75 * rr * np.sin(t))) for t in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
        return np.median([sat[min(max(py, 0), sat.shape[0] - 1), min(max(px, 0), sat.shape[1] - 1)] for px, py in pts])
    return [c for c in found if ring(c) > 60]


def clusters(vals, gap):
    """Одномерные значения -> центры кластеров (соседние ближе gap)."""
    v = sorted(vals)
    if not v:
        return []
    g = [[v[0]]]
    for a in v[1:]:
        (g[-1].append(a) if a - g[-1][-1] < gap else g.append([a]))
    return [float(np.mean(x)) for x in g]


def color_name(rgb, x, y, r):
    import cv2
    ring = rgb[max(0, y - r):y + r, max(0, x - r):x + r].reshape(-1, 3)
    hsv = cv2.cvtColor(ring.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    hsv = hsv[hsv[:, 1] > 90]
    if not len(hsv):
        return ""
    h = float(np.median(hsv[:, 0]))                     # OpenCV: 0–180
    return "зелёный" if 35 <= h <= 95 else "жёлтый" if 18 <= h < 35 else "оранжевый" if 9 <= h < 18 else "красный"


def read_cell(rgb, x, y, r):
    import cv2
    k = int(r * 0.85)
    crop = rgb[max(0, y - k):y + k, max(0, x - k):x + k]
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    out = []
    for eng, invert in ((ocr.engine(), True), (ocr.engine(), False), (second_engine(), False)):
        a = 255 - g if invert else g
        a = cv2.normalize(cv2.resize(a, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC), None, 0, 255, cv2.NORM_MINMAX)
        a = cv2.copyMakeBorder(a, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=int(np.median(a[:3])))
        res, _ = eng(cv2.cvtColor(a, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False, use_rec=True)
        out.append(clean(res[0][0]) if res else "")
    return out


def split_groups(centers, factor=1.6):
    """Центры столбцов (строк) -> группы по большим промежуткам."""
    if len(centers) < 2:
        return [list(range(len(centers)))]
    gaps = np.diff(centers)
    step = float(np.median(gaps))
    groups, cur = [], [0]
    for i, gp in enumerate(gaps):
        if gp > factor * step:
            groups.append(cur)
            cur = []
        cur.append(i + 1)
    groups.append(cur)
    return groups


def parse(img):
    from PIL import Image
    im = Image.open(img) if isinstance(img, (str, Path)) else img
    rgb = np.array(im.convert("RGB"))
    cs = circles(rgb)
    if not cs:
        return None
    r = int(np.median([c[2] for c in cs]))
    xs, ys = clusters([c[0] for c in cs], r), clusters([c[1] for c in cs], r)
    col = lambda x: int(np.argmin([abs(x - a) for a in xs]))
    row = lambda y: int(np.argmin([abs(y - a) for a in ys]))
    cnt_c, cnt_r = Counter(col(c[0]) for c in cs), Counter(row(c[1]) for c in cs)
    cs = [c for c in cs if cnt_c[col(c[0])] >= 3 and cnt_r[row(c[1])] >= 3]          # без легенды
    if len(cs) < 12:
        return None
    xs, ys = clusters([c[0] for c in cs], r), clusters([c[1] for c in cs], r)
    cgroups = split_groups(xs)

    cells = {}
    for x, y, rr in cs:
        reads = read_cell(rgb, x, y, r)
        votes = Counter(v for v in reads if v)
        value, n = votes.most_common(1)[0] if votes else ("", 0)
        cells[(row(y), col(x))] = {"row": row(y), "col": col(x), "box": [x - r, y - r, x + r, y + r], "value": value,
                                   "reads": reads, "agree": n, "color": color_name(rgb, x, y, r)}

    # строки сетки делятся на блоки по 4 (или по промежуткам), если промежутков нет — по подписям-диапазонам
    gx0, gx1 = min(c[0] for c in cs) - r, max(c[0] for c in cs) + r
    gy0, gy1 = min(c[1] for c in cs) - r, max(c[1] for c in cs) + r
    lines = ocr.lines(im, cls=False)
    on_grid = lambda b: gx0 <= (b[0] + b[2]) / 2 <= gx1 and gy0 <= (b[1] + b[3]) / 2 <= gy1
    covered = lambda b: any(abs((b[0] + b[2]) / 2 - c["box"][0] - r) < r and abs((b[1] + b[3]) / 2 - c["box"][1] - r) < r
                            for c in cells.values())
    block_labels = sorted([l for l in lines if on_grid(l["box"]) and RANGE.match(l["text"]) and not covered(l["box"])],
                          key=lambda l: l["box"][1])
    left = [l for l in lines if l["box"][2] <= gx0 + r and gy0 <= (l["box"][1] + l["box"][3]) / 2 <= gy1]
    above = [l for l in lines if l["box"][3] <= gy0 + r // 2]
    rest = [l for l in lines if l not in block_labels and l not in left and l not in above and not on_grid(l["box"])]

    if len(block_labels) >= 2:
        owner = [int(np.argmin([abs(y - (b["box"][1] + b["box"][3]) / 2) for b in block_labels])) for y in ys]
        blocks = [[i for i, o in enumerate(owner) if o == k] for k in range(len(block_labels))]
        bnames = [ocr_range(b["text"]) for b in block_labels]
    else:
        blocks, bnames = split_groups(ys), [""] * len(split_groups(ys))

    # проверка роста: внутри группы столбцов слева направо и внутри блока снизу вверх
    num = lambda k: int(cells[k]["value"]) if k in cells and cells[k]["value"] else None
    gid = {c: g for g, cols in enumerate(cgroups) for c in cols}
    bid = {rw: b for b, rows in enumerate(blocks) for rw in rows}
    pairs = []
    for (rw, c) in cells:
        if (rw, c + 1) in cells and gid.get(c + 1) == gid.get(c):
            pairs.append(((rw, c), (rw, c + 1)))                       # левая <= правая
        if (rw + 1, c) in cells and bid.get(rw + 1) == bid.get(rw):
            pairs.append(((rw + 1, c), (rw, c)))                       # нижняя <= верхняя
    good = [num(a) <= num(b) for a, b in pairs if num(a) is not None and num(b) is not None]
    monotone = len(good) > 10 and sum(good) >= 0.85 * len(good)       # шкала и правда растущая
    bad = set()
    if monotone:
        for a, b in pairs:
            if num(a) is not None and num(b) is not None and num(a) > num(b):
                bad |= {a, b}
    for k, c in cells.items():
        why = []
        if c["agree"] < 2:
            why.append("чтения числа разошлись: " + ", ".join(v or "—" for v in c["reads"]))
        if k in bad:
            why.append("число не растёт вместе с соседними")
        c["sure"], c["doubt"] = not why, "; ".join(why)

    # заголовки групп — ярусами над сеткой: ярус с несколькими надписями делится между группами по ближайшему центру
    # («Женщины» — двум левым группам, «Не курит» — одной); одиночная надпись («ХС неЛВП») — общая, в шапку
    centers = [(xs[cols[0]] + xs[cols[-1]]) / 2 for cols in cgroups]
    words = [l for l in above if re.search(r"[А-Яа-яA-Za-z]{3}", l["text"]) and not RANGE.match(l["text"])]
    tiers = []
    for l in sorted(words, key=lambda l: (l["box"][1] + l["box"][3]) / 2):
        cy = (l["box"][1] + l["box"][3]) / 2
        if tiers and abs(tiers[-1][0] - cy) < 0.6 * (l["box"][3] - l["box"][1]):
            tiers[-1][1].append(l)
        else:
            tiers.append([cy, [l]])
    names = [[] for _ in cgroups]
    spacing = float(np.median(np.diff(centers))) if len(centers) > 1 else gx1 - gx0
    lx = lambda l: (l["box"][0] + l["box"][2]) / 2
    for _, tier in tiers:
        tier = [l for l in tier if gx0 - spacing / 2 <= lx(l) <= gx1 + spacing / 2]   # плашка может выступать за сетку
        if len(tier) < 2:
            continue
        best = [min(tier, key=lambda l: abs(lx(l) - cx)) for cx in centers]
        # ярус годится, если у каждой группы своя надпись рядом и каждая надпись кому-то досталась
        near = lambda b, cx: b["box"][0] - spacing / 2 <= cx <= b["box"][2] + spacing / 2   # над группой или рядом
        if all(near(b, cx) for b, cx in zip(best, centers)) and {id(b) for b in best} == {id(l) for l in tier}:
            for g, b in enumerate(best):
                names[g].append(b)
    used_ids = {id(l) for ns in names for l in ns}
    for l in above:
        l["group"] = id(l) in used_ids

    def label_for(cols):
        return ", ".join(l["text"] for l in names[cgroups.index(cols)])

    groups = [label_for(cols) for cols in cgroups]
    out_blocks = []
    for b, rows in enumerate(blocks):
        rws = []
        for rw in rows:
            lab = [l["text"] for l in left if abs((l["box"][1] + l["box"][3]) / 2 - ys[rw]) < r]
            rws.append({"label": ocr_range(lab[0]) if lab else "",
                        "groups": [[cells[(rw, c)] for c in cols if (rw, c) in cells] for cols in cgroups]})
        out_blocks.append({"label": bnames[b], "rows": rws})
    return {"size": list(im.size), "blocks": out_blocks, "groups": groups, "cells": list(cells.values()),
            "above": above, "rest": rest, "monotone": monotone}


def ocr_range(t):
    """«611-001» — это «100-119», прочитанное вверх ногами; «I00-II9» -> «100-119»."""
    t = t.replace("I", "1").replace("l", "1").replace("O", "0").replace("О", "0").replace("З", "3").replace(" ", "")
    return t


def text(res):
    """Разбор -> (заголовок, текст): заголовки, затем по блокам «группа: строка / строка / …» сверху вниз."""
    above = sorted(res["above"], key=lambda l: (l["box"][1] // 30, l["box"][0]))
    head = []
    for l in above:                                      # шапка: надписи со словами (подписи осей под углом OCR не читает)
        if not l.get("group") and re.search(r"[А-Яа-яA-Za-z]{2}", l["text"]) and l["text"] not in head:
            head.append(l["text"])
    title = next((t for t in head + [l["text"] for l in res["rest"]] if re.search(r"SCORE", t, re.I)), "")
    out = []
    if head:
        out.append(" ".join(head))
    # числа над сеткой и сбоку, похожие на подписи (проценты легенды, «150 200 250»), — отдельной строкой; цифры
    # повёрнутых подписей OCR читает мусором («0.39», «5059»), их не берём
    extra = []
    for l in sorted(res["above"] + res["rest"], key=lambda l: (l["box"][1] // 30, l["box"][0])):
        t = l["text"]
        if not l.get("group") and t not in head and t not in extra and (
                re.search(r"%", t) or re.fullmatch(r"\d{2,3}( \d{2,3}){2,}", t) or re.fullmatch(r"[<≥>]?\d+(\.\d)?\s*-\s*<?\d+(\.\d)?%?", t)):
            extra.append(t)
    if extra:
        out.append("Подписи: " + "; ".join(extra))
    row_labels = [rw["label"] for rw in res["blocks"][0]["rows"]] if res["blocks"] else []
    if any(row_labels):
        out.append("Строки сверху вниз: " + ", ".join(row_labels))
    mark = lambda c: c["value"] + ("[?]" if not c["sure"] else "") if c["value"] else "?"
    for b in res["blocks"]:
        out.append("")
        if b["label"]:
            out.append(f"{b['label']}:")
        for g, name in enumerate(res["groups"]):
            vals = " / ".join(" ".join(mark(c) for c in rw["groups"][g]) for rw in b["rows"] if g < len(rw["groups"]))
            out.append(f"{name or 'Группа ' + str(g + 1)}: {vals}")
    return title, "\n".join(out).strip()
