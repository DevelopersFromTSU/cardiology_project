"""Блок-схема картинкой -> узлы и связи без модели: текст из OCR, рамки и линии из OpenCV.

1. Узлы: замкнутые контуры (рамки, ромбы) и залитые цветом плашки, внутри которых есть текст OCR; строки текста вне рамок
   склеиваются в свободные надписи (подписи стрелок «Да», «Нет», «При неэффективности» или плашки без рамки).
2. Линии: тёмные пиксели без текста и без рамок узлов; каждая связная линия соединяет узлы, которых касается.
3. Направление: у конца со стрелкой пикселей больше (наконечник); если по наконечнику не понять — сверху вниз, слева направо.
   Надпись, которой касается линия и которая не в рамке, — подпись связи.

    parse(img) -> {"nodes": [{"id", "box", "text", "kind": box|free}], "edges": [{"src", "dst", "label", "sure"}]}
"""
import sys
from pathlib import Path

import re

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ocr  # noqa: E402

DARK = 150          # тёмнее — текст и чёрные рамки
WIRE = 215          # линии бывают серыми: для линий порог мягче (внутренности рамок и текст к этому времени убраны)
FILL = 238          # светлее белого фона нет: плашка залита цветом, если пиксель темнее FILL и не тёмный
SAT = 40            # цветной пиксель (цветная рамка или заливка)
VIVID = 110         # насыщенный цвет — цветная линия (красные стрелки)
FAR = 40            # линия не дошла до рамки (наконечник с зазором): узел ищется дальше, но только по ходу линии
THICK = 10          # линия тоньше; толще — пятно заливки
CROWD = 8           # линия-шина касается не больше стольких узлов
TOUCH_FREE = 22     # у надписи без рамки линия обычно останавливается дальше
TOUCH = 12          # линия касается узла, если подходит к рамке ближе, пикселей
BAND = 18           # полоса у рамки, где ищется наконечник
HEAD = 2.0          # наконечник шире линии во столько раз (и не уже 6 пикселей)


def inside(b, x, y, pad=0):
    return b[0] - pad <= x <= b[2] + pad and b[1] - pad <= y <= b[3] + pad


def holds(b, t, part=0.8):
    """Строка t лежит в рамке b (по площади не меньше part): текст в ромбе бывает чуть шире его внутренности."""
    iw = min(b[2], t[2]) - max(b[0], t[0])
    ih = min(b[3], t[3]) - max(b[1], t[1])
    return iw > 0 and ih > 0 and iw * ih >= part * (t[2] - t[0]) * (t[3] - t[1])


def overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def shapes(gray, sat, lines):
    """Рамки и плашки, в которых есть текст -> [box]. Самая маленькая рамка вокруг строки выигрывает (рамка внутри рамки)."""
    h, w = gray.shape
    cands = []
    edge = ((gray < FILL) | (sat > SAT)).astype(np.uint8)       # рамка любого цвета
    cnts, hier = cv2.findContours(edge, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for k, c in enumerate(cnts):
        if hier[0][k][3] < 0:                       # внешний контур; нужны дыры — внутренность рамки
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bw * bh > 0.6 * w * h or bw < 20 or bh < 12:
            continue
        ap = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if not cv2.isContourConvex(ap) or cv2.contourArea(c) < 0.4 * bw * bh:
            continue                                # рамка, ромб, шестиугольник, овал выпуклы; область между стрелками — нет
        cands.append([x, y, x + bw, y + bh])
    fill = ((gray < FILL) & (gray >= DARK) | (sat > SAT)).astype(np.uint8)
    fill = cv2.morphologyEx(fill, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    fill = cv2.morphologyEx(fill, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))   # линии, рамки и наконечники стрелок отрезаются от плашек
    n, lab, st, _ = cv2.connectedComponentsWithStats(fill)
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if a > 0.5 * bw * bh and bw >= 20 and bh >= 12 and bw * bh < 0.6 * w * h:
            b = [x, y, x + bw, y + bh]
            has = [ln["box"] for ln in lines if holds(b, ln["box"])]
            if has and min(min(t[0] for t in has) - b[0], b[2] - max(t[2] for t in has), min(t[1] for t in has) - b[1], b[3] - max(t[3] for t in has)) >= 3:
                cands.append(b)                     # плашка: вокруг текста есть поле (иначе это сглаженные края самих букв)
    boxes = []
    for b in sorted(cands, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])):
        has = [ln for ln in lines if holds(b, ln["box"])]
        if not has:
            continue
        if any(inside(o, *center(b)) and all(holds(o, ln["box"]) for ln in has) for o in boxes):
            continue                                # тот же текст уже в рамке поменьше
        boxes.append(b)
    return boxes


def head_width(xs, ys, b, BAND=BAND):
    """Ширина линии поперёк направления подхода в полосе BAND у рамки: у наконечника она в разы больше толщины линии.
    Точка-кружок в начале линии тоже широкая, но сужается постепенно; треугольник за основанием обрывается сразу -> у точки 0."""
    x0, y0, x1, y1 = b
    best = 0
    for side, sel, sign in (("v", (ys > y1) & (ys <= y1 + BAND) & (xs >= x0 - 4) & (xs <= x1 + 4), 1),
                            ("v", (ys < y0) & (ys >= y0 - BAND) & (xs >= x0 - 4) & (xs <= x1 + 4), -1),
                            ("h", (xs > x1) & (xs <= x1 + BAND) & (ys >= y0 - 4) & (ys <= y1 + 4), 1),
                            ("h", (xs < x0) & (xs >= x0 - BAND) & (ys >= y0 - 4) & (ys <= y1 + 4), -1)):
        if sel.sum() < 3:
            continue
        a, o = (xs[sel], ys[sel]) if side == "v" else (ys[sel], xs[sel])
        prof = []                                   # ширина по мере удаления от рамки
        for v in sorted(np.unique(o), key=lambda v: v * sign):
            row = a[o == v]
            prof.append(len(row) if len(row) == row.max() - row.min() + 1 else 0)   # сплошной отрезок, не две линии
        if not prof:
            continue
        k = int(np.argmax(prof))
        m = prof[k]
        after, before = prof[k + 1:k + 6], prof[max(0, k - 5):k]
        wide = lambda part: len([w for w in part if w >= 0.6 * m])
        if m >= 6 and wide(after) >= 3 and wide(before) >= 3 and abs(wide(after) - wide(before)) <= 1:
            m = 0                                   # сужается плавно: кружок-точка в начале линии, не наконечник
        best = max(best, m)
    return best


def enclosure(dark, t, sx=0.6, sy=2.5):
    """Фигура вокруг надписи по лучам из центра строки: линия близко со всех четырёх сторон -> рамка [x0, y0, x1, y1].
    Нужна для ромбов, где буквы касаются сторон и режут внутренность фигуры на куски."""
    h, w = dark.shape
    x0, y0, x1, y1 = t
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    th, tw = y1 - y0, x1 - x0
    lim_x, lim_y = int(sx * tw) + 40, int(sy * th) + 10

    def ray(pos, step, fixed, axis, lim):
        for d in range(1, lim):
            p = pos + step * d
            if not (0 <= p < (w if axis == "x" else h)):
                return None
            if (dark[fixed, p] if axis == "x" else dark[p, fixed]):
                return p
        return None
    left, right = ray(x0 - 1, -1, cy, "x", lim_x), ray(x1 + 1, 1, cy, "x", lim_x)
    up = ray(y0 - 1, -1, cx, "y", lim_y)
    down = ray(y1 + 1, 1, cx, "y", lim_y)
    if None in (left, right, up, down):
        return None

    def through(p, step, fixed, axis):              # сквозь линию рамки: вершины ромба лежат на этих лучах
        while 0 <= p + step < (w if axis == "x" else h) and (dark[fixed, p + step] if axis == "x" else dark[p + step, fixed]):
            p += step
        return p
    return [through(left, -1, cy, "x"), through(up, -1, cx, "y"), through(right, 1, cy, "x"), through(down, 1, cx, "y")]


def grow(ink, b, most=14, part=0.6):
    """Внутренность рамки -> рамка с толщиной линии: каждая сторона сдвигается наружу, пока вдоль неё сплошная краска."""
    h, w = ink.shape
    x0, y0, x1, y1 = b
    for _ in range(most):
        moved = False
        if y0 > 0 and ink[y0 - 1, x0:x1 + 1].mean() > part:
            y0 -= 1; moved = True
        if y1 < h - 1 and ink[y1 + 1, x0:x1 + 1].mean() > part:
            y1 += 1; moved = True
        if x0 > 0 and ink[y0:y1 + 1, x0 - 1].mean() > part:
            x0 -= 1; moved = True
        if x1 < w - 1 and ink[y0:y1 + 1, x1 + 1].mean() > part:
            x1 += 1; moved = True
        if not moved:
            break
    return [x0, y0, x1, y1]


def merge_stacked(nodes, gap=8, part=0.8):
    """Рамки вплотную друг к другу (строки таблицы внутри схемы, пункты в плашке) -> один узел: общая граница — не стрелка."""
    boxes = [n for n in nodes if n["kind"] == "box"]
    changed = True
    while changed:
        changed = False
        for a in boxes:
            for b in boxes:
                if a is b:
                    continue
                A, B = a["box"], b["box"]
                ox = min(A[2], B[2]) - max(A[0], B[0])
                oy = min(A[3], B[3]) - max(A[1], B[1])
                vgap = max(A[1], B[1]) - min(A[3], B[3])
                hgap = max(A[0], B[0]) - min(A[2], B[2])
                stacked = -gap <= vgap <= gap and ox >= part * min(A[2] - A[0], B[2] - B[0])
                side = -gap <= hgap <= gap and oy >= part * min(A[3] - A[1], B[3] - B[1])
                if stacked or side:
                    a["box"] = [min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3])]
                    a["lines"] = a["lines"] + b["lines"]
                    a.pop("shape", None)
                    boxes.remove(b)
                    nodes.remove(b)
                    changed = True
                    break
            if changed:
                break
    return nodes


def group_free(lines, boxes=(), gap=0.9):
    """Строки вне рамок -> надписи: строки друг под другом с перекрытием по ширине и малым зазором склеиваются,
    если склеенная надпись не накрывает рамку узла."""
    groups = []
    for ln in sorted(lines, key=lambda l: (l["box"][1], l["box"][0])):
        b = ln["box"]
        hgt = b[3] - b[1]
        for g in groups:
            gb = g["box"]
            nb = [min(gb[0], b[0]), gb[1], max(gb[2], b[2]), b[3]]
            if 0 <= b[1] - gb[3] <= gap * hgt and min(b[2], gb[2]) - max(b[0], gb[0]) > 0.3 * min(b[2] - b[0], gb[2] - gb[0]) \
                    and not any(overlap(nb, x) for x in boxes):
                g["lines"].append(ln)
                g["box"] = [min(gb[0], b[0]), gb[1], max(gb[2], b[2]), b[3]]
                break
        else:
            groups.append({"box": list(b), "lines": [ln]})
    return groups


def whiten(rgb):
    """Цветной фон всей картинки (голубой, серый) -> белый: каналы делятся на цвет фона (самый частый цвет по краям)."""
    edge = np.concatenate([rgb[:4].reshape(-1, 3), rgb[-4:].reshape(-1, 3), rgb[:, :4].reshape(-1, 3), rgb[:, -4:].reshape(-1, 3)])
    vals, cnt = np.unique(edge // 8, axis=0, return_counts=True)
    bg = vals[cnt.argmax()] * 8 + 4
    if bg.min() >= 240 or bg.min() < 150:            # фон и так белый (или край тёмный — рамка рисунка)
        return rgb
    return np.clip(rgb.astype(np.float32) * (255.0 / bg), 0, 255).astype(np.uint8)


def parse(img):
    from PIL import Image
    im = (Image.open(img) if isinstance(img, (str, Path)) else img).convert("RGB")
    rgb = whiten(np.array(im))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    lines = [ln for ln in ocr.lines(im) if ln["text"]]
    nodes = []
    used = set()
    for b in shapes(gray, sat, lines):
        mine = [i for i, ln in enumerate(lines) if i not in used and holds(b, ln["box"])]
        if not mine:
            continue
        used |= set(mine)
        nodes.append({"box": b, "lines": [lines[i] for i in mine], "kind": "box"})
    dark = gray < DARK
    for i, ln in enumerate(lines):                   # строка внутри ромба (буквы касаются сторон): фигура по лучам
        if i in used:
            continue
        e = enclosure(dark, ln["box"])
        if e and not any(overlap(e, n["box"]) for n in nodes):
            mine = [j for j, l2 in enumerate(lines) if j not in used and holds(e, l2["box"])]
            used |= set(mine) | {i}
            nodes.append({"box": e, "lines": [lines[j] for j in sorted(set(mine) | {i})], "kind": "box", "shape": "rays"})
    for g in group_free([ln for i, ln in enumerate(lines) if i not in used], [n["box"] for n in nodes]):
        e = enclosure(dark, g["box"])
        if e and not any(overlap(e, n["box"]) for n in nodes):
            nodes.append({**g, "box": e, "kind": "box", "shape": "rays"})
        else:
            nodes.append({**g, "kind": "free"})
    nodes = merge_stacked(nodes)
    for k, n in enumerate(sorted(nodes, key=lambda n: (n["box"][1] // 20, n["box"][0]))):
        n["id"] = k + 1
        n["text"] = "\n".join(ln["text"] for ln in sorted(n["lines"], key=lambda l: (l["box"][1] // 8, l["box"][0])))
    nodes.sort(key=lambda n: n["id"])

    # линии: тёмное без текста и без рамок узлов
    h, w = gray.shape
    val = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 2]
    ink = ((gray < WIRE) | ((sat > VIVID) & (val < 245))).astype(np.uint8)
    for n in nodes:
        n["outer"] = grow(ink, n["box"]) if n["kind"] == "box" and n.get("shape") != "rays" else n["box"]
    keep = np.ones_like(ink)
    for ln in lines:
        x0, y0, x1, y1 = ln["box"]
        keep[max(0, y0 - 2):y1 + 3, max(0, x0 - 2):x1 + 3] = 0
    for n in nodes:
        if n["kind"] == "box":
            x0, y0, x1, y1 = n["outer"]
            keep[max(0, y0 - 2):y1 + 3, max(0, x0 - 2):x1 + 3] = 0           # вместе с рамкой любой толщины
    wire = ink * keep
    wire = cv2.morphologyEx(wire, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnt, lab, st, _ = cv2.connectedComponentsWithStats(wire, connectivity=8)
    edges = []
    for i in range(1, cnt):
        x, y, bw, bh, a = st[i]
        if a < 15 or max(bw, bh) < 12:
            continue
        if a / (bw + bh) > THICK and a > 0.01 * w * h:   # толстое и большое пятно — заливка или градиент; стрелка-блок меньше
            continue
        ys, xs = np.nonzero(lab[y:y + bh, x:x + bw] == i)
        xs, ys = xs + x, ys + y
        touch = []
        for n in nodes:
            x0, y0, x1, y1 = n["outer"]
            r = TOUCH if n["kind"] == "box" else TOUCH_FREE
            near = (xs >= x0 - r) & (xs <= x1 + r) & (ys >= y0 - r) & (ys <= y1 + r)
            if near.any():
                touch.append((n, head_width(xs, ys, n["outer"])))
        if len(touch) < 2:                           # конец линии с зазором до рамки
            vert = bh >= bw
            for n in nodes:
                if any(n is t for t, _ in touch):
                    continue
                x0, y0, x1, y1 = n["outer"]
                if vert:                             # вертикальная линия: узел выше или ниже, по x напротив её конца
                    top, bot = xs[ys <= ys.min() + 3], xs[ys >= ys.max() - 3]
                    hit = (0 <= ys.min() - y1 < FAR and ((top >= x0) & (top <= x1)).any()) or \
                          (0 <= y0 - ys.max() < FAR and ((bot >= x0) & (bot <= x1)).any())
                else:                                # горизонтальная: узел левее или правее, по y напротив конца
                    lft, rgt = ys[xs <= xs.min() + 3], ys[xs >= xs.max() - 3]
                    hit = (0 <= xs.min() - x1 < FAR and ((lft >= y0) & (lft <= y1)).any()) or \
                          (0 <= x0 - xs.max() < FAR and ((rgt >= y0) & (rgt <= y1)).any())
                if hit:
                    touch.append((n, head_width(xs, ys, n["outer"], FAR)))
        if len(touch) > CROWD:                       # касается чуть ли не всего рисунка: фон или рамка всего рисунка
            continue
        boxes_t = [(n, c) for n, c in touch if n["kind"] == "box"]
        short = [(n, c) for n, c in touch if n["kind"] != "box"]
        if len(boxes_t) >= 2:                        # линия между рамками: надписи у неё — подписи
            labels = [n for n, _ in short]
        else:                                        # линия от рамки к надписи (текст в ромбе, плашка без рамки) — надпись узел
            boxes_t, labels = boxes_t + short, []
            if len(boxes_t) < 2:
                continue
        lo = min(c for _, c in boxes_t)
        heads = [n for n, c in boxes_t if c >= max(6, HEAD * max(lo, 2))]
        sure = bool(heads) and len(heads) < len(boxes_t)
        if not sure:                                 # наконечник не виден: вдоль линии — слева направо или сверху вниз
            axis = 0 if bw > bh else 1
            order = sorted(boxes_t, key=lambda t: (center(t[0]["box"])[axis], center(t[0]["box"])[1 - axis]))
            heads = [n for n, _ in order[1:]]
        tails = [n for n, _ in boxes_t if n not in heads]
        label = " ".join(n["text"].replace("\n", " ") for n in labels)
        for s in tails:
            for d in heads:
                edges.append({"src": s["id"], "dst": d["id"], "label": label, "sure": sure})
    nodes, edges = through_labels(nodes, edges)
    stray_labels(nodes, edges)
    for e in edges:                                  # пометка «проверить»: направление не подтверждено наконечником
        e["doubt"] = "" if e["sure"] else "наконечника не видно, направление по расположению"
    labelled = {(e["src"], e["dst"]) for e in edges}
    return {"size": [w, h], "nodes": [{k: n[k] for k in ("id", "box", "text", "kind")} for n in nodes],
            "edges": [e for k, e in enumerate(edges) if (e["src"], e["dst"]) not in {(x["src"], x["dst"]) for x in edges[:k]}],
            "lines": len(labelled)}


COND = re.compile(r"^(да|нет|при |если|в течение|через|после|до |≥|≤|<|>|\d)", re.I)


def through_labels(nodes, edges):
    """Надпись-условие на линии режет её надвое: a — «Нет» — b. Такая надпись (свободная, похожа на условие или совсем
    короткая) становится подписью связи a -> b. Направление: куда от надписи виден наконечник — выход, остальные — вход;
    если наконечников нет — сверху вниз, слева направо."""
    by = {n["id"]: n for n in nodes}
    for n in nodes:
        if n["kind"] != "free" or not (COND.match(n["text"]) or len(n["text"]) <= 5):
            continue
        mine = [e for e in edges if n["id"] in (e["src"], e["dst"])]
        other = lambda e: e["dst"] if e["src"] == n["id"] else e["src"]
        outs = [other(e) for e in mine if e["src"] == n["id"] and e["sure"]]
        ins = [other(e) for e in mine if e["dst"] == n["id"] and e["sure"]]
        rest = [other(e) for e in mine if not e["sure"]]
        if not outs:
            if len(rest) + len(ins) < 2:
                continue
            if not ins:                              # ни одного наконечника: выше-левее — вход, остальные — выход
                rest.sort(key=lambda i: (center(by[i]["box"])[1], center(by[i]["box"])[0]))
                ins, rest = rest[:1], rest[1:]
            outs, rest = rest, []
        ins = ins + rest
        if len(ins) != 1:
            continue
        sure = all(e["sure"] for e in mine)
        for o in outs:
            edges.append({"src": ins[0], "dst": o, "label": n["text"].replace("\n", " "), "sure": sure})
        edges[:] = [e for e in edges if all(e is not m for m in mine)]
        n["kind"] = "label"
    return nodes, edges


def seg_dist(p, a, b):
    ax, ay = a; bx, by = b; px, py = p
    dx, dy = bx - ax, by - ay
    t = 0 if dx == dy == 0 else max(0, min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return ((ax + t * dx - px) ** 2 + (ay + t * dy - py) ** 2) ** 0.5


def stray_labels(nodes, edges, near=70):
    """Условие («Да», «Нет») стоит у стрелки, но линии не касается -> подпись ближайшей связи без подписи (в пределах near)."""
    by = {n["id"]: n for n in nodes}
    used = {i for e in edges for i in (e["src"], e["dst"])}
    for n in nodes:
        if n["kind"] != "free" or n["id"] in used or not COND.match(n["text"]) or len(n["text"]) > 25:
            continue
        c = center(n["box"])
        best = None
        for e in edges:
            if e["label"]:
                continue
            A, B = by[e["src"]]["box"], by[e["dst"]]["box"]
            if B[1] > A[3]:                          # стрелка вниз: подпись между низом начала и верхом конца
                if not (A[3] - 15 <= c[1] <= B[1] + 15):
                    continue
                d = seg_dist(c, ((A[0] + A[2]) / 2, A[3]), ((B[0] + B[2]) / 2, B[1]))
            elif B[0] > A[2] or A[0] > B[2]:         # стрелка вбок: подпись между боками
                lo, hi = (A[2], B[0]) if B[0] > A[2] else (B[2], A[0])
                if not (lo - 15 <= c[0] <= hi + 15):
                    continue
                d = seg_dist(c, center(A), center(B))
            else:
                continue
            if d < near and (best is None or d < best[0]):
                best = (d, e)
        if best:
            best[1]["label"] = n["text"].replace("\n", " ")
            n["kind"] = "label"
    for n in nodes:                                  # надписи, ставшие подписями связей при поиске линий
        if n["kind"] == "free" and n["id"] not in used and any(e["label"] and n["text"].replace("\n", " ") in e["label"] for e in edges):
            n["kind"] = "label"


def draw(img, res, path):
    """Наложение для проверки глазами: рамки узлов (синие — рамка, зелёные — надпись), связи красным, неуверенные — оранжевым."""
    from PIL import Image, ImageDraw
    im = (Image.open(img) if isinstance(img, (str, Path)) else img).convert("RGB")
    dr = ImageDraw.Draw(im)
    by = {n["id"]: n for n in res["nodes"]}
    for n in res["nodes"]:
        dr.rectangle(n["box"], outline=(0, 0, 255) if n["kind"] == "box" else (0, 160, 0), width=2)
        dr.text((n["box"][0] + 2, n["box"][1] + 1), str(n["id"]), fill=(0, 0, 255))
    for e in res["edges"]:
        a, b = center(by[e["src"]]["box"]), center(by[e["dst"]]["box"])
        col = (230, 0, 0) if e["sure"] else (255, 140, 0)
        dr.line([a, b], fill=col, width=3)
        dr.ellipse([b[0] - 6, b[1] - 6, b[0] + 6, b[1] + 6], fill=col)
    im.save(path)


if __name__ == "__main__":
    import json
    r = parse(sys.argv[1])
    if len(sys.argv) > 2:
        draw(sys.argv[1], r, sys.argv[2])
    print(json.dumps(r, ensure_ascii=False, indent=1))
