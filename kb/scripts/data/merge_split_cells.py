"""Склейка построчно разбитых ячеек таблиц (правило: ячейка таблицы = ОДИН блок).
Объединяет block-рамки, лежащие друг под другом в одной ячейке: горизонтальное перекрытие >= 50% меньшей ширины,
зазор <= 0.5 высоты строки, схожая высота строки, между ними нет линии сетки. Только таблицы (type=table), в которых
линии сетки есть (иначе не отличить строки одной ячейки от разных строк таблицы). Рамка = объединение (запас уже в исходных).
  python scripts/data/merge_split_cells.py           # пробный прогон: отчёт + work/merge_preview.png, ничего не пишет
  python scripts/data/merge_split_cells.py --apply   # записать (резервная копия: work/backup_labels_08dec уже есть, плюс .premerge рядом не создаётся)"""
import csv, json, sys, random
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import DATASET, WORK

def has_rule(a, p, q):
    x1, x2 = int(max(p[0], q[0])), int(min(p[2], q[2])); wd = max(1, x2 - x1)
    hh = min(p[3] - p[1], q[3] - q[1])
    y1, y2 = int(p[3] - 0.4 * hh), int(q[1] + 0.4 * hh)          # полоса от нижней части верхней строки до верхней части нижней: линия может лежать под рамкой
    X1, X2 = max(0, int(x1 - 0.4 * wd)), min(a.shape[1], int(x2 + 0.4 * wd))
    seg = a[max(0, y1):max(y1 + 1, y2), X1:X2]
    if not seg.size: return False
    bg = 255
    for row in (np.abs(seg - bg) > 70):
        best = cur = 0
        for v in row:
            cur = cur + 1 if v else 0
            if cur > best: best = cur
        if best >= 0.85 * wd: return True
    return False

def main():
    apply = "--apply" in sys.argv
    changed = []; tot_before = tot_after = 0
    for jf in sorted((DATASET / "table").glob("*.blocks.json")):
        d = json.load(open(jf, encoding="utf-8")); a = np.asarray(Image.open(jf.parent / d["image"]).convert("L")).astype(int)
        if (a > 235).mean() < 0.6: continue              # цветная/тёмная таблица (заливка строк): линии не видны, пропускаем
        G = [(i, b) for i, b in enumerate(d["blocks"]) if b["cls"] == "block" and not b.get("rot")]
        par = {i: i for i, _ in G}
        def f(x):
            while par[x] != x: par[x] = par[par[x]]; x = par[x]
            return x
        ruled = 0; links = 0
        for n, (i, A) in enumerate(G):
            for j, B in G[n + 1:]:
                p, q = sorted((A["box"], B["box"]), key=lambda b: b[1])
                w = min(p[2] - p[0], q[2] - q[0]); ov = min(p[2], q[2]) - max(p[0], q[0])
                if ov < 0.5 * w: continue
                h = min(p[3] - p[1], q[3] - q[1]); H = max(p[3] - p[1], q[3] - q[1]); gap = q[1] - p[3]
                if H > 1.6 * h or gap < -2 or gap > 0.9 * h: continue
                if not (abs(p[0] - q[0]) <= 12 or abs((p[0] + p[2]) / 2 - (q[0] + q[2]) / 2) <= 12): continue   # выравнивание: левый край или центр
                if has_rule(a, p, q): ruled += 1; continue
                if gap <= 0.25 * h: par[f(i)] = f(j); links += 1
        if ruled < 1 or not links: continue          # сетки нет -> не трогаем
        groups = {}
        for i, _ in G: groups.setdefault(f(i), []).append(i)
        groups = [g for g in groups.values() if len(g) > 1]
        if not groups: continue
        drop = {i for g in groups for i in g}
        new = [b for i, b in enumerate(d["blocks"]) if i not in drop]
        for g in groups:
            bs = [d["blocks"][i]["box"] for i in g]
            new.append({"rot": 0, "added": 0, "cls": "block", "box": [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)], "merged_from": len(g)})
        changed.append((jf, d, groups, new))
        tot_before += sum(len(g) for g in groups); tot_after += len(groups)
    print(f"таблиц с правками: {len(changed)}; рамок было {tot_before} -> стало {tot_after} (в группах по 2+ строки)")
    sizes = {}
    for _, _, groups, _ in changed:
        for g in groups: sizes[len(g)] = sizes.get(len(g), 0) + 1
    print("размеры групп:", dict(sorted(sizes.items())))
    # превью: 18 случайных групп; зелёные = было, красная = станет
    rnd = random.Random(2); cand = [(jf, d, g) for jf, d, groups, _ in changed for g in groups]; rnd.shuffle(cand); tiles = []
    for jf, d, g in cand[:18]:
        im = Image.open(jf.parent / d["image"]).convert("RGB"); W, H = im.size
        bs = [d["blocks"][i]["box"] for i in g]; u = [min(b[0] for b in bs) - 30, min(b[1] for b in bs) - 30, max(b[2] for b in bs) + 30, max(b[3] for b in bs) + 30]
        u = [max(0, u[0]), max(0, u[1]), min(W, u[2]), min(H, u[3])]; t = im.crop(u); dr = ImageDraw.Draw(t)
        for b in bs: dr.rectangle((b[0] - u[0], b[1] - u[1], b[2] - u[0], b[3] - u[1]), outline=(0, 160, 0))
        dr.rectangle((min(b[0] for b in bs) - u[0], min(b[1] for b in bs) - u[1], max(b[2] for b in bs) - u[0], max(b[3] for b in bs) - u[1]), outline=(230, 0, 0), width=3)
        s = min(2.5, 420 / t.width, 190 / t.height); t = t.resize((max(1, int(t.width * s)), max(1, int(t.height * s))))
        cv = Image.new("RGB", (430, 215), "white"); cv.paste(t, (2, 22)); ImageDraw.Draw(cv).text((2, 2), f"{len(g)} строк | {jf.name[:48]}", fill=(0, 0, 0)); tiles.append(cv)
    if tiles:
        S = Image.new("RGB", (430 * 3, 215 * ((len(tiles) + 2) // 3)), "white")
        for i, t in enumerate(tiles): S.paste(t, ((i % 3) * 430, (i // 3) * 215))
        S.save(WORK / "merge_preview.png")
    if apply:
        for jf, d, groups, new in changed:
            d["blocks"] = new; json.dump(d, open(jf, "w", encoding="utf-8"), ensure_ascii=False)
        print("записано в", len(changed), "файлов")
main()
