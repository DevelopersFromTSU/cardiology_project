"""Привязка групп клеток матрицы (4 строки) к подписям слева.

Детектор находит группы 4x4 грубо (сдвиг на строку, слитые колонки). Но подписи слева ("160-179", "140-159", ...)
он находит почти идеально: стопка узких рамок с равным шагом. Поэтому:
  1) находим стопку подписей (>= 8 рамок с одним левым краем и равным шагом PITCH);
  2) каждые 4 подряд подписи = одна полоса; фазу (с какой подписи начинается полоса) выбираем так, чтобы границы
     полос лучше всего совпали с краями уже найденных групп;
  3) колонки берём из найденных групп (медиана левого и правого края); слитые/странные рамки в расчёт не идут;
  4) на месте каждой (колонка x полоса) ставим рамку, а найденные группы, которые она перекрывает, убираем.
Защита по площади: новая рамка принимается, только если её площадь отличается от площади найденной рамки на этом
месте не более чем в 2 раза (иначе остаётся рамка детектора). Если стопки подписей нет или колонок < 2 - ничего
не меняем. Вызов: snap_groups(boxes) -> (новые_рамки, сведения)."""
import numpy as np

AREA_RATIO = 2.0


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def find_label_stack(boxes):
    """Стопка подписей: (индексы рамок, шаг, y-центр первой). None, если не найдена."""
    best = None
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][0])
    used = set()
    for i in order:
        if i in used:
            continue
        tol = max(6.0, 0.25 * (boxes[i][2] - boxes[i][0]))
        cl = [j for j in order if abs(boxes[j][0] - boxes[i][0]) <= tol]
        used.update(cl)
        if len(cl) < 8:
            continue
        cl.sort(key=lambda j: boxes[j][1] + boxes[j][3])
        cy = np.array([(boxes[j][1] + boxes[j][3]) / 2 for j in cl])
        d = np.diff(cy)
        pitch = float(np.median(d))
        if pitch < 6:
            continue
        reg = np.mean((d > 0.7 * pitch) & (d < 1.3 * pitch))
        hmed = float(np.median([boxes[j][3] - boxes[j][1] for j in cl]))
        if reg < 0.7 or hmed > 1.6 * pitch:
            continue
        if best is None or len(cl) > len(best[0]):
            best = (cl, pitch, float(cy[0]))
    return best


def snap_groups(boxes):
    boxes = [list(map(float, b)) for b in boxes]
    st = find_label_stack(boxes)
    info = {"snapped": 0, "kept_old": 0, "added": 0, "removed": 0}
    if st is None:
        return boxes, dict(info, reason="нет стопки подписей")
    lab, pitch, cy0 = st
    labset = set(lab)
    lx1 = max(boxes[j][2] for j in lab)
    cy = [(boxes[j][1] + boxes[j][3]) / 2 for j in lab]
    # кандидаты в группы: высокие рамки правее подписей
    cand = [i for i, b in enumerate(boxes)
            if i not in labset and b[0] > lx1 and 2.5 * pitch <= b[3] - b[1] <= 6.5 * pitch and b[2] - b[0] >= 1.5 * pitch]
    if len(cand) < 3:
        return boxes, dict(info, reason="мало найденных групп")
    wmed = float(np.median([boxes[i][2] - boxes[i][0] for i in cand]))
    good = [i for i in cand if 0.65 * wmed <= boxes[i][2] - boxes[i][0] <= 1.5 * wmed]
    cols = []
    for i in sorted(good, key=lambda i: boxes[i][0] + boxes[i][2]):
        cx = (boxes[i][0] + boxes[i][2]) / 2
        if cols and abs(cx - cols[-1]["cx"]) < 0.4 * wmed:
            cols[-1]["m"].append(i); cols[-1]["cx"] = float(np.mean([(boxes[k][0] + boxes[k][2]) / 2 for k in cols[-1]["m"]]))
        else:
            cols.append({"cx": cx, "m": [i]})
    cols = [c for c in cols if len(c["m"]) >= 2]
    if len(cols) < 2:
        return boxes, dict(info, reason="меньше двух колонок")
    for c in cols:
        c["x0"] = float(np.median([boxes[k][0] for k in c["m"]])); c["x1"] = float(np.median([boxes[k][2] for k in c["m"]]))
    # стопка может состоять из нескольких секций с разрывом между ними: считаем полосы по каждому непрерывному участку
    cys = sorted(cy)
    runs, cur = [], [cys[0]]
    for v in cys[1:]:
        if 0.75 * pitch <= v - cur[-1] <= 1.25 * pitch:
            cur.append(v)
        else:
            runs.append(cur); cur = [v]
    runs.append(cur)
    new, replaced = [], set()
    info["runs"] = [len(r) for r in runs]
    for run in runs:
        if len(run) < 4:
            continue
        rc0 = run[0]; rimax = len(run) - 1
        near = [i for i in good if run[0] - pitch <= (boxes[i][1] + boxes[i][3]) / 2 <= run[-1] + pitch]
        edges_det = [v for i in near for v in (boxes[i][1], boxes[i][3])]
        best_s = 0
        if edges_det:
            sc = []
            for s_ in range(4):
                e = np.array([rc0 + (4 * k + s_ - 0.5) * pitch for k in range(-2, rimax // 4 + 3)])
                sc.append(np.mean([np.min(np.abs(e - v)) for v in edges_det]))
            best_s = int(np.argmin(sc))
        info.setdefault("phase", []).append(best_s)
        for k in range(-2, rimax // 4 + 3):
            i0 = 4 * k + best_s
            if i0 < 0 or i0 + 3 > rimax:
                continue  # неполная полоса у края - не трогаем
            y0 = rc0 + (i0 - 0.5) * pitch; y1 = y0 + 4 * pitch
            for c in cols:
                nb = [c["x0"], y0, c["x1"], y1]
                ov = [i for i in cand if _inter(boxes[i], nb) > 0.3 * min(_area(boxes[i]), _area(nb))]
                if ov:
                    old = max(ov, key=lambda i: _inter(boxes[i], nb))
                    ratio = _area(nb) / max(1.0, _area(boxes[old]))
                    if ratio > AREA_RATIO or ratio < 1 / AREA_RATIO:
                        info["kept_old"] += 1
                        continue
                new.append(nb); replaced.update(ov)
                info["snapped" if ov else "added"] += 1
    # рамки, которые накрыла новая, но не были привязаны (слитые колонки)
    # и любые другие найденные рамки (не подписи), которые новая группа накрывает больше чем наполовину: обрезки, тонкие полоски
    for i, b in enumerate(boxes):
        if i in replaced or i in labset or b[0] <= lx1:
            continue
        if any(_inter(b, nb) > 0.5 * _area(b) for nb in new):
            replaced.add(i)
    info["removed"] = len(replaced)
    out = [b for i, b in enumerate(boxes) if i not in replaced] + new
    return out, info
