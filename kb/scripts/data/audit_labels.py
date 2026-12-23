"""Аудит разметки data/dataset: геометрия + положение края рамки относительно чернил.
Запуск: python scripts/data/audit_labels.py   -> work/audit.csv (по рамкам-подозреваемым) и сводка.
Проверки на каждую рамку block:
  bounds   - рамка выходит за картинку или вырождена (<4 px по стороне)
  dup      - IoU >= 0.6 с другой рамкой block
  overlap  - пересечение с другой рамкой > 25% меньшей
  cut      - чернила продолжаются сразу за краем рамки (текст обрезан): много тёмных пикселей в полосе 3 px снаружи, примыкающих к чернилам внутри
  loose    - у края рамки нет чернил на 6+ px внутрь (рамка с запасом/лишним пустым местом)
  empty    - внутри рамки почти нет чернил (нет текста)
Чернила = пиксели заметно темнее/светлее локального фона (разница от медианного фона рамки > 60)."""
import csv, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import DATASET, WORK

def ink_mask(a, box):
    x1, y1, x2, y2 = [int(round(v)) for v in box]; pad = 12
    X1, Y1, X2, Y2 = max(0, x1 - pad), max(0, y1 - pad), min(a.shape[1], x2 + pad), min(a.shape[0], y2 + pad)
    g = a[Y1:Y2, X1:X2].astype(np.int16)
    bg = np.median(g.reshape(-1, 3), axis=0)           # фон = медианный цвет окрестности
    d = np.abs(g - bg).sum(axis=2)
    return d > 120, (X1, Y1)

def iou_min(p, q):
    ix = max(0, min(p[2], q[2]) - max(p[0], q[0])); iy = max(0, min(p[3], q[3]) - max(p[1], q[1]))
    i = ix * iy; ap = (p[2] - p[0]) * (p[3] - p[1]); aq = (q[2] - q[0]) * (q[3] - q[1])
    return i / max(1, min(ap, aq)), i / max(1, ap + aq - i)

rows = []; per_img = {}
for jf in sorted(DATASET.glob("*/*.blocks.json")):
    d = json.load(open(jf, encoding="utf-8")); img = jf.parent / d["image"]
    a = np.asarray(Image.open(img).convert("RGB")); H, W = a.shape[:2]
    bx = [(i, b) for i, b in enumerate(d["blocks"]) if b["cls"] == "block"]
    for k, (i, b) in enumerate(bx):
        x1, y1, x2, y2 = [int(round(v)) for v in b["box"]]; flags = []
        if x1 < 0 or y1 < 0 or x2 > W or y2 > H or x2 - x1 < 4 or y2 - y1 < 4: flags.append("bounds")
        for k2, (i2, b2) in enumerate(bx):
            if k2 <= k: continue
            om, iu = iou_min(b["box"], b2["box"])
            if iu >= 0.6: flags.append(f"dup#{i2}")
            elif om > 0.25: flags.append(f"overlap#{i2}")
        if "bounds" not in flags:
            m, (ox, oy) = ink_mask(a, (x1, y1, x2, y2))
            bx1, by1, bx2, by2 = x1 - ox, y1 - oy, x2 - ox, y2 - oy
            inner = m[by1:by2, bx1:bx2]
            if inner.mean() < 0.01: flags.append("empty")
            else:
                # снаружи: полоса 3 px с каждой стороны
                def out_band(side):
                    if side == "L": s = m[by1:by2, max(0, bx1 - 3):bx1]; e = m[by1:by2, bx1:bx1 + 1]
                    if side == "R": s = m[by1:by2, bx2:bx2 + 3]; e = m[by1:by2, bx2 - 1:bx2]
                    if side == "T": s = m[max(0, by1 - 3):by1, bx1:bx2]; e = m[by1:by1 + 1, bx1:bx2]
                    if side == "B": s = m[by2:by2 + 3, bx1:bx2]; e = m[by2 - 1:by2, bx1:bx2]
                    return (s.mean() if s.size else 0.0), (e.mean() if e.size else 0.0)
                cut = [sd for sd in "LRTB" if (lambda t: t[0] > 0.04 and t[1] > 0.04)(out_band(sd))]
                if cut: flags.append("cut:" + "".join(cut))
                # запас: на каждой стороне есть ли чернила в первых 6 px внутрь
                loose = []
                for sd, sl in (("L", inner[:, :6]), ("R", inner[:, -6:]), ("T", inner[:6, :]), ("B", inner[-6:, :])):
                    if sl.size and sl.mean() < 0.003: loose.append(sd)
                if len(loose) >= 2 or ("L" in loose and "R" in loose) or ("T" in loose and "B" in loose): flags.append("loose:" + "".join(loose))
        if flags:
            rows.append([str(jf.relative_to(DATASET)), i, b["cls"], *b["box"], ";".join(flags)])
    per_img[str(jf.relative_to(DATASET))] = len(bx)
with open(WORK / "audit.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh, delimiter=";"); w.writerow(["file", "idx", "cls", "x1", "y1", "x2", "y2", "flags"]); w.writerows(rows)
import collections
c = collections.Counter(f.split(":")[0].split("#")[0] for r in rows for f in r[-1].split(";"))
imgs = collections.Counter(r[0] for r in rows)
print("картинок", len(per_img), "рамок", sum(per_img.values()), "| подозрительных рамок", len(rows), "в картинках", len(imgs))
print(dict(c))
t = collections.Counter(Path(f).parts[0] for f in imgs); print("картинок с флагами по типам:", dict(t))
