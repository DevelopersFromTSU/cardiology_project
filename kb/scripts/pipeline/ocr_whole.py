"""Вся картинка через OCR (RapidOCR): весь текст и цифры с координатами в файл.
    python scripts/pipeline/ocr_whole.py <картинка.png> [--gt] [--scale 1.0]
Результат в work/try_figure/: <имя>__ocr.json (каждая находка: рамка, текст, уверенность), <имя>__ocr.txt (строки по порядку чтения),
<имя>__ocr.png (картинка с рамками). --gt: рамки групп берутся из разметки <имя>.blocks.json (блоки >= 90x120 px), числа внутри каждой
группы раскладываются в строки 4x4 и проверяются (16 чисел, значения не убывают вправо и вниз)."""
import json, re, sys, time
from pathlib import Path
import numpy as np, cv2
from rapidocr_onnxruntime import RapidOCR

ROOT = Path(__file__).resolve().parents[2]
png = Path(sys.argv[1]); scale = float(sys.argv[sys.argv.index("--scale") + 1]) if "--scale" in sys.argv else 1.0
img = cv2.imdecode(np.fromfile(str(png), dtype=np.uint8), cv2.IMREAD_COLOR)
src = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1.0 else img
t0 = time.time()
res, _ = RapidOCR()(src)
sec = time.time() - t0
items = []
for box, txt, sc in (res or []):
    xs = [p[0] / scale for p in box]; ys = [p[1] / scale for p in box]
    items.append({"box": [round(min(xs)), round(min(ys)), round(max(xs)), round(max(ys))], "text": txt.strip(), "conf": round(float(sc), 3)})
# строки по порядку чтения: кластеры по вертикали, внутри слева направо
items.sort(key=lambda it: (it["box"][1] + it["box"][3]) / 2)
rows = []
for it in items:
    cy = (it["box"][1] + it["box"][3]) / 2; h = it["box"][3] - it["box"][1]
    if rows and abs(cy - rows[-1]["cy"]) <= 0.6 * max(h, rows[-1]["h"]):
        rows[-1]["items"].append(it); rows[-1]["cy"] = (rows[-1]["cy"] + cy) / 2
    else:
        rows.append({"cy": cy, "h": h, "items": [it]})
lines = ["  ".join(i["text"] for i in sorted(r["items"], key=lambda i: i["box"][0])) for r in rows]
out = ROOT / "work/try_figure"; out.mkdir(parents=True, exist_ok=True)
stem = png.stem
report = [f"{stem}: найдено фрагментов {len(items)} за {sec:.1f} с (scale {scale}); строк {len(lines)}"]
low = [i for i in items if i["conf"] < 0.8]
report.append(f"с уверенностью < 0.8: {len(low)}")
groups = []
if "--gt" in sys.argv:
    js = json.loads(png.with_suffix(".blocks.json").read_text(encoding="utf-8"))
    G = sorted([b["box"] for b in js["blocks"] if b.get("cls", "block") == "block" and b["box"][3] - b["box"][1] > 120 and b["box"][2] - b["box"][0] > 90],
               key=lambda b: (round(b[1] / 100), b[0]))
    good = 0
    for g in G:
        nums = []
        for it in items:
            cx = (it["box"][0] + it["box"][2]) / 2; cy = (it["box"][1] + it["box"][3]) / 2
            if g[0] <= cx <= g[2] and g[1] <= cy <= g[3]:
                for tok in re.findall(r"\d+", it["text"]):
                    nums.append((cx, cy, int(tok)))
        nums.sort(key=lambda n: n[1])
        k = max(1, round(len(nums) / 4)) if nums else 0
        # строки по вертикальной близости
        rws = []
        for n in nums:
            if rws and abs(n[1] - rws[-1][0]) < 22:
                rws[-1][1].append(n); rws[-1][0] = (rws[-1][0] + n[1]) / 2
            else:
                rws.append([n[1], [n]])
        mat = [[n[2] for n in sorted(r[1], key=lambda n: n[0])] for r in rws]
        full = len(mat) in (3, 4) and all(len(r) == 4 for r in mat)
        mono = full and all(r[i] <= r[i + 1] for r in mat for i in range(3)) and all(mat[j][c] >= mat[j + 1][c] for j in range(len(mat) - 1) for c in range(4))
        good += bool(mono)
        groups.append({"box": g, "rows": mat, "full": full, "monotonic": bool(mono)})
    report.append(f"групп по разметке {len(G)}: полных 4 числа в строке {sum(x['full'] for x in groups)}, и значения согласованы {good}")
    bad = [x for x in groups if not x["monotonic"]]
    for x in bad[:10]:
        report.append(f"   проверить группу {x['box']}: {x['rows']}")
(out / f"{stem}__ocr.json").write_text(json.dumps({"items": items, "groups": groups}, ensure_ascii=False, indent=1), encoding="utf-8")
txt = report + ["", "=== ТЕКСТ ПО СТРОКАМ (слева направо, сверху вниз) ==="] + lines
if groups:
    txt += ["", "=== ГРУППЫ ЧИСЕЛ (по разметке) ==="] + [f"{g['box']}: " + " / ".join(" ".join(map(str, r)) for r in g["rows"]) for g in groups]
(out / f"{stem}__ocr.txt").write_text("\n".join(txt) + "\n", encoding="utf-8-sig")
vis = img.copy()
for it in items:
    x0, y0, x1, y1 = it["box"]; cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 0, 255) if it["conf"] < 0.8 else (0, 160, 0), 1)
cv2.imencode(".png", vis)[1].tofile(str(out / f"{stem}__ocr.png"))
print("\n".join(report))
