"""Качество детектора на val отдельно по типам картинок.
Запуск из корня проекта:  python scripts/eval/eval_by_type.py [тег] [--thr 0.4] [--size small --res 512]
  по умолчанию models/v6; val берётся из work/coco (сначала scripts/data/export_coco.py)
Для каждого типа: точность (precision), полнота (recall), F1 при IoU>=0.5 (класс не учитывается),
средний IoU найденных пар. Картинки с ошибками -> work/eval_pred/<тег>/<тип>_<имя>.png
(зелёный = совпало, красный = лишняя рамка модели, синий = пропущенный блок разметки)."""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import COCO, WORK, DEFAULT_MODEL, ckpt, num_classes
from rfdetr import RFDETRNano, RFDETRSmall

H = Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default=DEFAULT_MODEL, help="тег модели в models/ или путь к .pth")
ap.add_argument("--thr", type=float, default=0.4)
ap.add_argument("--size", choices=["nano", "small", "yolo"], default="nano", help="nano (v6, v7), small, yolo (DocLayout-YOLO: models/<тег>/weights/best.pt)")
ap.add_argument("--res", type=int, default=512)
a = ap.parse_args()
v = json.load(open(COCO / "val.json", encoding="utf-8"))
gt = defaultdict(list)
for an in v["annotations"]:
    x, y, w, h = an["bbox"]; gt[an["image_id"]].append([x, y, x + w, y + h])
if a.size == "yolo":
    import os; os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    from types import SimpleNamespace
    from common.paths import MODELS
    from doclayout_yolo import YOLOv10
    import doclayout_yolo.nn.tasks as _tasks
    _tasks.BaseModel.fuse = lambda self, verbose=True: self   # слияние conv+bn ломает слой G2L_CRM
    _y = YOLOv10(str(MODELS / a.out / "weights" / "best.pt"))
    class _M:   # тот же интерфейс, что у RF-DETR: predict(img, threshold) -> .xyxy
        def predict(self, img, threshold=0.4):
            r = _y.predict(img, imgsz=a.res, conf=threshold, device=0, verbose=False)[0]
            return SimpleNamespace(xyxy=r.boxes.xyxy.cpu().numpy())
    model = _M()
else:
    model = {'nano': RFDETRNano, 'small': RFDETRSmall}[a.size](pretrain_weights=str(ckpt(a.out)), resolution=a.res, num_classes=num_classes(ckpt(a.out)))
import shutil
EP = WORK / "eval_pred" / Path(a.out).stem
shutil.rmtree(EP, ignore_errors=True); EP.mkdir(parents=True, exist_ok=True)  # без картинок прошлых прогонов


def iou(p, q):
    ix = max(0, min(p[2], q[2]) - max(p[0], q[0])); iy = max(0, min(p[3], q[3]) - max(p[1], q[1]))
    i = ix * iy; return i / ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - i + 1e-9)


S = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "iou": [], "n": 0})
for im in v["images"]:
    t = im.get("type", "flowchart"); s = S[t]; s["n"] += 1
    img = Image.open(COCO / "images" / im["file_name"]).convert("RGB")
    det = model.predict(img, threshold=a.thr)
    P = [list(map(float, b)) for b in det.xyxy]
    G = gt[im["id"]]
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(P) for j, g in enumerate(G)), reverse=True)
    up, ug, match = set(), set(), []
    for o, i, j in pairs:
        if o < 0.5: break
        if i in up or j in ug: continue
        up.add(i); ug.add(j); match.append((i, j, o))
    # находка без пары, лежащая в зоне ignore (обрезок на краю половины, цифры SCORE2), - не ошибка
    ign = im.get("ignore", [])
    def in_ign(b):
        a = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
        return any(max(0, min(b[2], g[2]) - max(b[0], g[0])) * max(0, min(b[3], g[3]) - max(b[1], g[1])) > 0.5 * a for g in ign)
    skip = {i for i, p in enumerate(P) if i not in up and in_ign(p)}
    s["tp"] += len(match); s["fp"] += len(P) - len(match) - len(skip); s["fn"] += len(G) - len(match)
    s["iou"] += [o for _, _, o in match]
    if len(P) - len(skip) != len(match) or len(G) != len(match):
        dr = ImageDraw.Draw(img); w = max(2, img.width // 600)
        for i, p in enumerate(P):
            if i in skip: continue
            dr.rectangle(p, outline=(0, 170, 0) if i in up else (230, 0, 0), width=w)
        for j, g in enumerate(G):
            if j not in ug: dr.rectangle(g, outline=(0, 90, 255), width=w)
        img.save(EP / f"{t}_{im['source'][:60]}.png")
print(f"порог {a.thr}, модель {a.out}")
print(f"{'тип':12} {'карт':>4} {'точн':>6} {'полн':>6} {'F1':>6} {'IoU':>5}")
for t, s in sorted(S.items()):
    p = s["tp"] / max(1, s["tp"] + s["fp"]); r = s["tp"] / max(1, s["tp"] + s["fn"]); f = 2 * p * r / max(1e-9, p + r)
    print(f"{t:12} {s['n']:>4} {p:6.2f} {r:6.2f} {f:6.2f} {np.mean(s['iou']) if s['iou'] else 0:5.2f}")
print("картинки с ошибками ->", EP)
