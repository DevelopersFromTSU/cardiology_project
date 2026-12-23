"""Отступы рамок от чернил: для каждой block считает расстояние (px) от каждой стороны рамки до ближайшего чернильного пикселя внутри
и признак «чернила упираются в край» (отступ 0). Пишет work/margins.csv. Эталон - синтетика (рамка точно по чернилам, pad 2)."""
import csv, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import DATASET, WORK
import collections
idx = {r["file"][:-4]: r for r in csv.DictReader(open(DATASET / "index.csv", encoding="utf-8-sig"), delimiter=";")}
out = []
for jf in sorted(DATASET.glob("*/*.blocks.json")):
    key = f"{jf.parent.name}/{jf.name[:-12]}"; r = idx[key]
    d = json.load(open(jf, encoding="utf-8")); a = np.asarray(Image.open(jf.parent / d["image"]).convert("RGB")).astype(np.int16)
    H, W = a.shape[:2]
    for i, b in enumerate(d["blocks"]):
        if b["cls"] != "block": continue
        x1, y1, x2, y2 = [int(round(v)) for v in b["box"]]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if x2 - x1 < 3 or y2 - y1 < 3: out.append([key, i, b["cls"], r["source"], r["type"], x1, y1, x2, y2, -1, -1, -1, -1]); continue
        g = a[y1:y2, x1:x2]
        # фон = медиана полосы 2 px по периметру рамки снаружи/на краю (не по центру: там текст)
        ring = np.concatenate([g[:2].reshape(-1, 3), g[-2:].reshape(-1, 3), g[:, :2].reshape(-1, 3), g[:, -2:].reshape(-1, 3)])
        bg = np.median(ring, axis=0)
        m = np.abs(g - bg).sum(axis=2) > 140
        ys, xs = np.where(m)
        if len(xs) < 5: out.append([key, i, b["cls"], r["source"], r["type"], x1, y1, x2, y2, 99, 99, 99, 99]); continue
        out.append([key, i, b["cls"], r["source"], r["type"], x1, y1, x2, y2, int(xs.min()), int(y2 - y1 - 1 - ys.max()), int(x2 - x1 - 1 - xs.max()), int(ys.min())])
        # порядок отступов: L, B, R, T -> перепишем явно ниже
        out[-1][9:13] = [int(xs.min()), int(ys.min()), int(x2 - x1 - 1 - xs.max()), int(y2 - y1 - 1 - ys.max())]  # L,T,R,B
with open(WORK / "margins.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh, delimiter=";"); w.writerow(["file", "idx", "cls", "source", "type", "x1", "y1", "x2", "y2", "mL", "mT", "mR", "mB"]); w.writerows(out)
for s in ("synth", "book", "external"):
    rows = [r for r in out if r[3] == s and r[9] >= 0 and r[9] < 99]
    for n, c in zip("LTRB", range(9, 13)):
        v = np.array([r[c] for r in rows]); print(f"{s:9s} {n}: n={len(v)} медиана {np.median(v):.0f}  p90 {np.percentile(v,90):.0f}  p99 {np.percentile(v,99):.0f}  =0: {np.mean(v==0)*100:.0f}%  >=8: {np.mean(v>=8)*100:.0f}%")
