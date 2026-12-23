"""Предсказание детектора с нарезкой больших картинок (как при обучении: split_matrices.py).
Длинная сторона > MIN_SIDE -> 2 половины вдоль длинной стороны с перекрытием OV (по 6% от середины).
Рамки половин переводятся в координаты целой картинки; рамки, упёршиеся в линию разреза
(там текст обрезан), отбрасываются, если вне перекрытия есть целая копия; дубли из перекрытия убираются.
Возвращает объект с полями xyxy, class_id, confidence (как у model.predict)."""
from types import SimpleNamespace
import numpy as np

MIN_SIDE, OV, EDGE = 2200, 0.06, 4


def _iou_min(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-9, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def predict_tiled(model, img, threshold=0.4, min_side=MIN_SIDE, force=False):
    """force=True - резать всегда (матрицы риска: так они нарезаны и при обучении)."""
    W, H = img.size
    if max(W, H) <= min_side and not force:
        return model.predict(img, threshold=threshold)
    ax = 0 if W >= H else 1; L = (W, H)[ax]; c = L // 2
    parts = ((0, min(L, c + int(L * OV))), (max(0, c - int(L * OV)), L))
    cand = []  # (box, cls, conf, упёрлась_в_разрез)
    for k, (a0, a1) in enumerate(parts):
        crop = img.crop((a0, 0, a1, H) if ax == 0 else (0, a0, W, a1))
        det = model.predict(crop, threshold=threshold)
        for b, cl, s in zip(det.xyxy, det.class_id, det.confidence):
            b = [float(v) for v in b]
            if ax == 0: b[0] += a0; b[2] += a0
            else: b[1] += a0; b[3] += a0
            lo, hi = (b[0], b[2]) if ax == 0 else (b[1], b[3])
            cut = (k == 0 and hi >= a1 - EDGE) or (k == 1 and lo <= a0 + EDGE)
            cand.append((b, int(cl), float(s), cut))
    # блок на линии разреза, обрезанный в обеих половинах: склеить пары частей в одну рамку
    full = [x for x in cand if not x[3]]
    cut = [x for x in cand if x[3]]
    used = set()
    for i, (b, cl, s, _) in enumerate(cut):
        if i in used: continue
        for j, (b2, cl2, s2, _) in enumerate(cut):
            if j <= i or j in used: continue
            # перекрытие по поперечной оси > 50% меньшей, а вдоль оси разреза они смыкаются/перекрываются
            p0, p1, q0, q1 = (1, 3, 0, 2) if ax == 0 else (0, 2, 1, 3)
            cross = max(0, min(b[p1], b2[p1]) - max(b[p0], b2[p0])) / max(1e-9, min(b[p1] - b[p0], b2[p1] - b2[p0]))
            along = min(b[q1], b2[q1]) - max(b[q0], b2[q0])
            if cross > 0.5 and along > -EDGE:
                u = [min(b[0], b2[0]), min(b[1], b2[1]), max(b[2], b2[2]), max(b[3], b2[3])]
                full.append((u, cl, max(s, s2), False)); used |= {i, j}; break
    cand = full + [x for i, x in enumerate(cut) if i not in used]
    # сначала целые рамки, потом уверенность; рамка, сильно перекрытая уже принятой, - дубль
    cand.sort(key=lambda x: (x[3], -x[2]))
    keep = []
    for b, cl, s, cut_ in cand:
        if any(_iou_min(b, k[0]) > 0.6 for k in keep):
            continue
        keep.append((b, cl, s, cut_))
    return SimpleNamespace(xyxy=np.array([k[0] for k in keep]).reshape(-1, 4),
                           class_id=np.array([k[1] for k in keep], dtype=int),
                           confidence=np.array([k[2] for k in keep], dtype=float))
