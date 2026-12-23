"""Доводка рамок детектора после predict_tiled: общая для всех типов картинок.

1) merge_duplicates: рамки, сильно перекрывающиеся друг с другом (одна и та же область, разный класс или
   двойное срабатывание) - оставляем одну, с большей уверенностью. Класс не учитывается.
2) pad_boxes: каждую сторону рамки расширяем на PCT от длины стороны, но не меньше MIN_PX и не больше MAX_PX.
   Сторона не расширяется в соседнюю рамку: до чужой рамки, лежащей с этой стороны, остаётся запас GAP,
   а свободное расстояние делится пополам (иначе две соседние рамки съедят друг друга и наложатся).
   Рамки внутри другой рамки (вложенные) расширению не мешают. Картинка - граница.

refine(det, size) -> объект с теми же полями xyxy, class_id, confidence, что и у predict_tiled."""
from types import SimpleNamespace
import numpy as np

PCT, MIN_PX, MAX_PX, GAP = 0.05, 2.0, 8.0, 1.0
DUP_IOU = 0.6


def _iou_min(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-9, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def merge_duplicates(boxes, cls, conf, thr=DUP_IOU):
    """-> индексы оставленных рамок (по убыванию уверенности)."""
    order = sorted(range(len(boxes)), key=lambda i: -conf[i])
    keep = []
    for i in order:
        if any(_iou_min(boxes[i], boxes[j]) > thr for j in keep):
            continue
        keep.append(i)
    return keep


def pad_boxes(boxes, size, pct=PCT, min_px=MIN_PX, max_px=MAX_PX, gap=GAP):
    W, H = size
    B = [[float(v) for v in b] for b in boxes]
    A = []
    for i, b in enumerate(B):
        w, h = b[2] - b[0], b[3] - b[1]
        dx = min(max(pct * w, min_px), max_px)
        dy = min(max(pct * h, min_px), max_px)
        a = {"l": dx, "r": dx, "t": dy, "b": dy}
        for j, o in enumerate(B):
            if j == i:
                continue
            vov = min(b[3], o[3]) - max(b[1], o[1])   # перекрытие по вертикали
            hov = min(b[2], o[2]) - max(b[0], o[0])   # по горизонтали
            if vov > 1 and o[2] > b[2]:               # сосед справа (его правый край дальше нашего)
                a["r"] = min(a["r"], max(0.0, (max(0.0, o[0] - b[2]) - gap) / 2))
            if vov > 1 and o[0] < b[0]:               # слева
                a["l"] = min(a["l"], max(0.0, (max(0.0, b[0] - o[2]) - gap) / 2))
            if hov > 1 and o[3] > b[3]:               # снизу
                a["b"] = min(a["b"], max(0.0, (max(0.0, o[1] - b[3]) - gap) / 2))
            if hov > 1 and o[1] < b[1]:               # сверху
                a["t"] = min(a["t"], max(0.0, (max(0.0, b[1] - o[3]) - gap) / 2))
        A.append(a)
    # диагональные соседи: расширение по двум осям сразу может свести углы. Если появилось НОВОЕ пересечение,
    # уменьшаем расширение обеих рамок вдвое и повторяем (в крайнем случае рамки остаются как есть)
    def grow(i, k):
        b, a = B[i], A[i]
        return [max(0.0, b[0] - a["l"] * k), max(0.0, b[1] - a["t"] * k), min(float(W), b[2] + a["r"] * k), min(float(H), b[3] + a["b"] * k)]

    def ov(p, q):
        return min(p[2], q[2]) - max(p[0], q[0]) > 0 and min(p[3], q[3]) - max(p[1], q[1]) > 0
    n = len(B)
    k = [1.0] * n
    for _ in range(12):
        E = [grow(i, k[i]) for i in range(n)]
        bad = [(i, j) for i in range(n) for j in range(i + 1, n) if ov(E[i], E[j]) and not ov(B[i], B[j])]
        if not bad:
            break
        for i, j in bad:
            k[i] *= 0.5; k[j] *= 0.5
    else:
        E = [list(b) for b in B]
    out = E
    return out


def drop_weak_overlaps(boxes, conf, weak=0.4, min_overlap=0.2, ratio=2.0):
    """Слабая рамка (уверенность < weak), заметно перекрытая более уверенной (в ratio раз и выше), - обычно
    дубль на стыке соседних подписей: убираем. Перекрытие = площадь пересечения / площадь меньшей рамки.
    Сильные рамки (уверенность >= weak) и рамки, не перекрытые соседями, не трогаем.
    -> индексы оставленных рамок."""
    keep = []
    for i in range(len(boxes)):
        if conf[i] < weak and any(j != i and conf[j] >= ratio * conf[i] and _iou_min(boxes[i], boxes[j]) >= min_overlap
                                  for j in range(len(boxes))):
            continue
        keep.append(i)
    return keep


def merge_side_overlaps(boxes, row=0.7, gap=0.3, min_overlap=0.1):
    """Склейка рамок, налезающих друг на друга СБОКУ: в вырез каждой попадают куски соседней (наклонные подписи,
    разрезанная на части строка). Связываем рамки из одного ряда (общая высота >= row), стоящие вплотную
    (зазор < gap*ширины). Группу склеиваем, только если в ней хотя бы две рамки действительно налезают друг
    на друга: одна близость не считается. Наложение сверху вниз (соседние ячейки таблицы) не склеивается.
    -> список групп индексов; одиночные рамки - группы из одного элемента."""
    def sizes(a, b):
        ix = min(a[2], b[2]) - max(a[0], b[0]); iy = min(a[3], b[3]) - max(a[1], b[1])
        return ix, iy, a[2] - a[0], b[2] - b[0], a[3] - a[1], b[3] - b[1]

    def linked(a, b):
        ix, iy, wa, wb, ha, hb = sizes(a, b)
        return ix > -gap * min(wa, wb) and iy > row * max(ha, hb)

    def overlapped(a, b):
        ix, iy, wa, wb, ha, hb = sizes(a, b)
        return ix > min_overlap * min(wa, wb) and iy > row * max(ha, hb)

    parent = list(range(len(boxes)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if linked(boxes[i], boxes[j]):
                parent[root(i)] = root(j)
    groups = {}
    for i in range(len(boxes)):
        groups.setdefault(root(i), []).append(i)
    out = []
    for g in groups.values():
        if any(overlapped(boxes[i], boxes[j]) for k, i in enumerate(g) for j in g[k + 1:]):
            out.append(g)
        else:
            out += [[i] for i in g]
    return out


def refine(det, size, dedup=True, pad=True, weak_overlap=True, **kw):
    boxes = [list(map(float, b)) for b in det.xyxy]
    cls = [int(c) for c in det.class_id]
    conf = [float(s) for s in det.confidence]
    idx = merge_duplicates(boxes, cls, conf) if dedup else list(range(len(boxes)))
    if weak_overlap:
        sub = drop_weak_overlaps([boxes[i] for i in idx], [conf[i] for i in idx])
        idx = [idx[k] for k in sub]
    boxes = [boxes[i] for i in idx]; cls = [cls[i] for i in idx]; conf = [conf[i] for i in idx]
    if pad and boxes:
        boxes = pad_boxes(boxes, size, **kw)
    return SimpleNamespace(xyxy=np.array(boxes).reshape(-1, 4), class_id=np.array(cls, dtype=int),
                           confidence=np.array(conf, dtype=float))


if __name__ == "__main__":   # самопроверка
    W, H = 400, 300
    # 1) одиночная рамка: расширяется на max(5%, 2 px) с каждой стороны, не выходя за картинку
    r = pad_boxes([[100, 100, 200, 120]], (W, H)); assert r[0] == [95.0, 98.0, 205.0, 122.0], r
    # 2) соседи на расстоянии 4 px: каждому по (4-1)/2 = 1.5 px, рамки не пересекаются
    r = pad_boxes([[0, 100, 100, 120], [104, 100, 200, 120]], (W, H))
    assert r[0][2] == 101.5 and r[1][0] == 102.5, r
    # 3) вплотную (зазор 0): расширения в эту сторону нет
    r = pad_boxes([[10, 10, 100, 40], [100, 10, 200, 40]], (W, H)); assert r[0][2] == 100 and r[1][0] == 100, r
    # 4) сосед не пересекается по вертикали - не мешает
    r = pad_boxes([[10, 10, 100, 40], [102, 200, 200, 220]], (W, H)); assert r[0][2] > 100, r
    # 5) дубли: одна область, разный класс -> остаётся с большей уверенностью
    d = SimpleNamespace(xyxy=np.array([[10, 10, 100, 30], [11, 10, 100, 31]]), class_id=np.array([0, 1]), confidence=np.array([0.5, 0.9]))
    o = refine(d, (W, H), pad=False); assert len(o.xyxy) == 1 and o.class_id[0] == 1
    # 6) край картинки
    r = pad_boxes([[0, 0, 50, 20]], (W, H)); assert r[0][0] == 0 and r[0][1] == 0
    # 7) слабая рамка на стыке двух сильных (перекрытие 25%) убирается, сильные остаются
    bx = [[184, 113, 207, 127], [201, 114, 221, 130], [213, 115, 230, 128]]
    assert drop_weak_overlaps(bx, [0.81, 0.2, 0.9]) == [0, 2]
    # 8) слабая рамка без перекрытия соседей остаётся; сильная рамка с перекрытием остаётся
    assert drop_weak_overlaps([[0, 0, 10, 10], [50, 50, 60, 60]], [0.9, 0.2]) == [0, 1]
    assert drop_weak_overlaps(bx, [0.81, 0.45, 0.9]) == [0, 1, 2]
    # 9) две налезающие сбоку + третья вплотную -> одна группа; без наложения не клеим
    sl = [[660, 369, 748, 442], [710, 374, 789, 445], [795, 375, 862, 450]]
    assert sorted(map(len, merge_side_overlaps(sl))) == [3]
    assert sorted(map(len, merge_side_overlaps([[0, 0, 100, 100], [110, 0, 210, 100]]))) == [1, 1]
    # 10) наложение сверху вниз (ячейки таблицы) не склеиваем; разрезанную строку склеиваем
    assert sorted(map(len, merge_side_overlaps([[0, 0, 60, 30], [0, 22, 60, 52]]))) == [1, 1]
    assert sorted(map(len, merge_side_overlaps([[0, 0, 60, 20], [50, 0, 110, 20]]))) == [2]
    print("refine: все проверки пройдены")
