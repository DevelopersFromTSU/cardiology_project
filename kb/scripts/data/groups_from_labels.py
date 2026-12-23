"""Группы клеток матрицы риска по подписям, а не по цвету клеток.

Что берём из разметки .blocks.json в data/dataset/score2:
  - ignore-рамки поля (высокие рамки одной колонки-группы «пол/курение») -> границы колонок по x и общий диапазон по y;
  - подписи САД слева (повторяющиеся рамки 160-179, 140-159, 120-139, 100-119) -> строки; каждые 4 подряд = одна возрастная полоса.
Группа = колонка-группа x четыре строки САД (по умолчанию 4x4 клетки). Цвет и число клеток не используются.
Для проверки считаем клетки внутри группы (auto_cell_groups.find_cells): у ESC должно быть 16.
Запуск: python scripts/data/groups_from_labels.py [--rows 4] [--out work/cell_groups_labels]
Ничего в data/dataset не меняет.
"""
import argparse, glob, json, statistics as st, sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from auto_cell_groups import find_cells, read


def left_labels(blocks, fields):
    x_min = min(f[0] for f in fields)
    y_lo, y_hi = min(f[1] for f in fields) - 5, max(f[3] for f in fields) + 5
    cand = [b for b in blocks if b["cls"] == "block" and b["box"][2] <= x_min + 5 and y_lo <= (b["box"][1] + b["box"][3]) / 2 <= y_hi]
    if len(cand) < 4:
        return []
    w = st.median(b["box"][2] - b["box"][0] for b in cand)
    h = st.median(b["box"][3] - b["box"][1] for b in cand)
    cand = [b for b in cand if 0.6 * w <= b["box"][2] - b["box"][0] <= 1.5 * w and 0.6 * h <= b["box"][3] - b["box"][1] <= 1.6 * h]
    return sorted((b["box"] for b in cand), key=lambda b: b[1])


def row_chunks(labels, per):
    if len(labels) < 2:
        return []
    cy = [(b[1] + b[3]) / 2 for b in labels]
    pitch = st.median(b - a for a, b in zip(cy, cy[1:]))
    sections, cur = [], [labels[0]]
    for prev, b, a, c in zip(labels, labels[1:], cy, cy[1:]):
        if c - a > 1.7 * pitch:
            sections.append(cur); cur = []
        cur.append(b)
    sections.append(cur)
    out = []
    for sec in sections:
        for k in range(0, len(sec), per):
            part = sec[k:k + per]
            out.append((part[0][1] - 2, part[-1][3] + 2, len(part)))
    return out


def bands_by_white_gaps(gray, field):
    """Полосы поля, разделённые белыми горизонтальными промежутками (KR2020: каждая возрастная полоса отдельным блоком).
    Берём только если полосы крупные (медиана >= 100 px) и одинаковые по высоте; иначе None (тогда строки берутся по подписям)."""
    x1, y1, x2, y2 = field
    white = (gray[:, x1:x2] > 240).mean(axis=1) > 0.95
    runs, s = [], None
    for y in range(y1, y2 + 1):
        w = white[min(y, len(white) - 1)]
        if not w and s is None:
            s = y
        if (w or y == y2) and s is not None:
            runs.append((s, y)); s = None
    if len(runs) < 2:
        return None
    hs = [b - a for a, b in runs]
    full = max(hs)
    if st.median(hs) < 100 or sum(1 for h in hs if abs(h - full) <= 0.08 * full) < 2:
        return None
    return [(a, b) for a, b in runs if b - a >= 0.6 * full]


def groups_for(js, per, gray=None):
    blocks = js["blocks"]
    fields = [b["box"] for b in blocks if b["cls"] == "ignore" and b["box"][3] - b["box"][1] > 150 and b["box"][2] - b["box"][0] > 100]
    if not fields:
        return [], [], []
    labels = left_labels(blocks, fields)
    chunks = row_chunks(labels, per)
    groups = []
    gap_bands = [bands_by_white_gaps(gray, f) for f in fields] if gray is not None else []
    use_gaps = bool(gap_bands) and all(gap_bands) and len({tuple((a // 12, b // 12) for a, b in x) for x in gap_bands}) == 1   # одинаковые полосы у всех колонок
    for k, (fx1, fy1, fx2, fy2) in enumerate(fields):
        own = gap_bands[k] if use_gaps else None
        for ly1, ly2, n in ([(a, b, per) for a, b in own] if own else chunks):
            y1, y2 = max(ly1, fy1), min(ly2, fy2)
            if y2 - y1 >= 12 and (y2 - y1) >= 0.4 * (ly2 - ly1):          # узкие обрезки у края разрезанной картинки не берём
                groups.append([fx1, y1, fx2, y2, n])
    return groups, fields, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "work/cell_groups_labels"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for f in sorted(glob.glob(str(ROOT / "data/dataset/score2/*.png"))):
        name = Path(f).stem
        js = json.loads(Path(f).with_suffix(".blocks.json").read_text(encoding="utf-8"))
        img = read(f)
        groups, fields, labels = groups_for(js, a.rows, img.mean(axis=2))
        r = find_cells(img)
        cells = r[0] if r else []
        vis = img.copy()
        counts = []
        for x1, y1, x2, y2, n in groups:
            k = sum(1 for c in cells if x1 - 5 <= (c[0] + c[2]) / 2 <= x2 + 5 and y1 - 5 <= (c[1] + c[3]) / 2 <= y2 + 5)
            counts.append(k)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 140, 255), 4)
            cv2.putText(vis, f"{n}r:{k}", (x1 + 4, y1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.imencode(".png", vis)[1].tofile(str(out / f"{name}.png"))
        summary[name] = {"fields": len(fields), "left_labels": len(labels), "groups": groups, "cells_in_group": counts}
        print(f"{name[:52]:52s} полей {len(fields)}  подписей САД {len(labels):2d}  групп {len(groups):3d}  клеток в группе (мин/макс): {min(counts, default=0)}/{max(counts, default=0)}")
    (out / "groups.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
