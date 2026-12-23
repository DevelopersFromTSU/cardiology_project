"""Автоматическая нарезка поля клеток матрицы риска на группы (по умолчанию 4 строки x 4 колонки).

Клетки (цветные кружки) находит OpenCV, группы строит по геометрии:
  колонки делятся по большим промежуткам (между группами «пол/курение»),
  строки сначала делятся по вертикальным промежуткам (между SCORE2-OP и SCORE2), затем по 4 подряд.
Размер группы по строкам задаёт --rows (период САД: 160-179, 140-159, 120-139, 100-119).
Запуск: python scripts/data/auto_cell_groups.py [--rows 4] [--out work/cell_groups]
Ничего в data/dataset не меняет: пишет JSON с рамками групп и картинки-проверки.
"""
import argparse, glob, json
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def find_cells(img):
    """Цветные кружки: пятно заливаем (цифра внутри даёт дырку), по расстоянию до края находим центры, касающиеся кружки разделяются."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 1] > 110) & (hsv[..., 2] > 70)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, cnts, -1, 255, -1)
    dt = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
    if dt.max() < 4:
        return []
    r = float(np.percentile(dt[filled > 0], 99))                       # типичный радиус кружка
    cores = (dt > 0.7 * r).astype(np.uint8)
    n, _, st, cen = cv2.connectedComponentsWithStats(cores, 8)
    cells = []
    for i in range(1, n):
        cx, cy = cen[i]
        rr = float(dt[int(round(cy)), int(round(cx))])
        if 0.8 * r <= rr <= 1.3 * r:
            cells.append([int(cx - rr), int(cy - rr), int(cx + rr), int(cy + rr)])
    return cells, 2 * r


def split_by_gaps(values, gap):
    order = np.argsort(values)
    groups, cur = [], [order[0]]
    for a, b in zip(order, order[1:]):
        if values[b] - values[a] > gap:
            groups.append(cur); cur = []
        cur.append(b)
    groups.append(cur)
    return groups


def make_groups(cells, med, rows_per_group):
    c = np.array(cells)
    cx, cy = (c[:, 0] + c[:, 2]) / 2, (c[:, 1] + c[:, 3]) / 2
    out = []
    for col in split_by_gaps(cx, 1.7 * med):                          # колонки между группами: шаг между центрами больше 1,7 диаметра
        idx = np.array(col)
        if len(idx) < 4:
            continue
        for sec in split_by_gaps(cy[idx], 1.6 * med):                  # секции по вертикали (SCORE2-OP / SCORE2)
            sidx = idx[np.array(sec)]
            ys = sorted(set(round(v / (0.5 * med)) for v in cy[sidx]))   # строки: y с допуском в полрадиуса
            rows = []
            for y in ys:
                if not rows or y - rows[-1][-1] > 1:
                    rows.append([y])
                else:
                    rows[-1].append(y)
            centers = [np.mean(r) * 0.5 * med for r in rows]
            for k in range(0, len(centers), rows_per_group):
                lo, hi = centers[k] - 0.6 * med, centers[min(k + rows_per_group, len(centers)) - 1] + 0.6 * med
                sel = [i for i in sidx if lo <= cy[i] <= hi]
                if len(sel) >= 4:
                    b = c[sel]
                    out.append([int(b[:, 0].min()), int(b[:, 1].min()), int(b[:, 2].max()), int(b[:, 3].max()), len(sel)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "work/cell_groups"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for f in sorted(glob.glob(str(ROOT / "data/dataset/score2/*.png"))):
        img = read(f)
        r = find_cells(img)
        name = Path(f).stem
        if not r:
            summary[name] = {"cells": 0, "groups": []}; continue
        cells, med = r
        groups = make_groups(cells, med, a.rows) if cells else []
        summary[name] = {"cells": len(cells), "diameter": float(med), "groups": groups}
        vis = img.copy()
        for x1, y1, x2, y2, n in groups:
            cv2.rectangle(vis, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 140, 255), 4)
            cv2.putText(vis, str(n), (x1 + 4, y1 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.imencode(".png", vis)[1].tofile(str(out / f"{name}.png"))
        print(f"{name[:55]:55s} клеток {len(cells):4d}  групп {len(groups):3d}  по клеток в группе: {sorted(set(g[4] for g in groups))}")
    (out / "groups.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
