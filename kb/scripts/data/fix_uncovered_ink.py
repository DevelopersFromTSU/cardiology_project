"""Дотягивает разметку до идеала там, где тёмный текст остался вне рамок.
  python scripts/data/fix_uncovered_ink.py score2          - только показать (сухой прогон)
  python scripts/data/fix_uncovered_ink.py score2 --apply  - записать в data/dataset/<тип>/*.blocks.json
Правила: 1) пятно текста вплотную (<=6 px) к рамке block -> рамка растёт на него, если площадь не больше x1.5
         (хвосты наклонных подписей, оторванный символ легенды);
         2) пятно у края картинки (<=12 px) -> зона ignore (обрезанная строка, её не учим и не штрафуем);
         3) остальное только печатается для ручного разбора. Длинные тонкие линии (оси) за текст не считаем."""
import glob, json, sys, os
import numpy as np, cv2
sys.stdout.reconfigure(encoding="utf-8")
typ = sys.argv[1]; APPLY = "--apply" in sys.argv
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
tot = {"grow": 0, "ignore": 0, "left": 0}
for jf in sorted(glob.glob(os.path.join(ROOT, "data", "dataset", typ, "*.blocks.json"))):
    js = json.load(open(jf, encoding="utf-8")); img = cv2.imdecode(np.fromfile(jf.replace(".blocks.json", ".png"), dtype=np.uint8), 1)
    H, W = img.shape[:2]; hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    ink = ((hsv[..., 2] < 110) & (hsv[..., 1] < 90)).astype(np.uint8)
    cov = np.zeros((H, W), np.uint8)
    for b in js["blocks"]:
        x0, y0, x1, y1 = [int(v) for v in b["box"]]; cov[max(0, y0):y1, max(0, x0):x1] = 1
    unc = cv2.morphologyEx(ink & (1 - cov), cv2.MORPH_CLOSE, np.ones((3, 9), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(unc)
    comps = [tuple(int(v) for v in st[i][:4]) for i in range(1, n) if st[i][4] >= 25 and st[i][2] >= 4 and st[i][3] >= 6
             and not (st[i][3] <= 8 and st[i][2] > 100)]
    log = []; edge = []
    for x, y, w, h in comps:
        best = None
        for b in js["blocks"]:
            if b["cls"] != "block": continue
            a = b["box"]; gx = max(a[0] - (x + w), x - a[2], 0); gy = max(a[1] - (y + h), y - a[3], 0)
            if gx <= 6 and gy <= 6:
                nb = [min(a[0], x), min(a[1], y), max(a[2], x + w), max(a[3], y + h)]
                if (nb[2] - nb[0]) * (nb[3] - nb[1]) <= 1.5 * (a[2] - a[0]) * (a[3] - a[1]) and (best is None or gx + gy < best[0]):
                    best = (gx + gy, b, nb)
        if best:
            best[1]["box"] = best[2]; best[1]["fixed"] = 1; log.append(("grow", (x, y, w, h))); tot["grow"] += 1
        elif x <= 12 or y <= 12 or x + w >= W - 12 or y + h >= H - 12:
            edge.append((x, y, w, h))
        else:
            log.append(("left", (x, y, w, h))); tot["left"] += 1
    edge.sort(); cl = []
    for c in edge:                                           # соседние пятна у края -> одна зона
        if cl and c[0] - (cl[-1][2]) <= 60 and abs(c[1] - cl[-1][1]) <= 30: cl[-1] = [min(cl[-1][0], c[0]), min(cl[-1][1], c[1]), max(cl[-1][2], c[0] + c[2]), max(cl[-1][3], c[1] + c[3])]
        else: cl.append([c[0], c[1], c[0] + c[2], c[1] + c[3]])
    for a in cl:
        box = [max(0, a[0] - 3), max(0, a[1] - 3), min(W, a[2] + 3), min(H, a[3] + 3)]
        if a[1] > H - 40: box[3] = H
        js["blocks"].append({"rot": 0, "added": 1, "fixed": 1, "cls": "ignore", "box": box}); log.append(("ignore", tuple(box))); tot["ignore"] += 1
    if log: print(os.path.basename(jf)[:-12][-22:], {k: sum(1 for t, _ in log if t == k) for k in ("grow", "ignore", "left")}, [c for t, c in log if t == "left"][:4])
    if APPLY and log: json.dump(js, open(jf, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(("ЗАПИСАНО " if APPLY else "сухой прогон "), tot)
