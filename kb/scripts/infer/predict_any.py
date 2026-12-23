"""Прогон обученного детектора на любых картинках, без разметки.
Берёт все .png/.jpg из папок, переданных аргументами (папку указать обязательно),
и картинки валидации (книга НЖТ, модель их не видела при обучении).
Результат: папка work/pred/<тег модели>/ — рамки поверх картинки (зелёные),
у каждой рамки уверенность. Порог: --thr (по умолчанию 0.15).

Запуск из корня проекта:
         python scripts/infer/predict_any.py data/test_images/flowchart
         python scripts/infer/predict_any.py data/test_images/flowchart --model v5 --thr 0.3
         python scripts/infer/predict_any.py --val 5        (5 картинок из валидации work/coco)"""
import argparse, json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import COCO, WORK, DEFAULT_MODEL, ckpt, num_classes
from common.tiling import predict_tiled
from common.refine import refine
from rfdetr import RFDETRNano

HERE = Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="*", default=[])
ap.add_argument("--model", default=DEFAULT_MODEL, help="тег модели в models/ (v5, v6) или путь к .pth")
ap.add_argument("--raw", action="store_true", help="показать рамки модели как есть, без слияния дублей и запаса (refine.py)")
ap.add_argument("--thr", type=float, default=0.15)
ap.add_argument("--val", type=int, default=4, help="сколько картинок взять из валидации (0 = не брать)")
ap.add_argument("--split", action="store_true", help="резать картинку на 2 части всегда (матрицы риска); иначе только длиннее 2200 px")
a = ap.parse_args()

imgs = []
for d in a.dirs:
    p = Path(d)
    if p.is_dir():
        imgs += [f for f in sorted(p.iterdir())
                 if f.suffix.lower() in (".png", ".jpg", ".jpeg") and "_preview" not in f.name]
if a.val:
    v = json.load(open(COCO / "val.json", encoding="utf-8"))
    step = max(1, len(v["images"]) // a.val)
    imgs += [COCO / "images" / im["file_name"] for im in v["images"][::step][:a.val]]
if not imgs:
    raise SystemExit("Нет картинок: укажите папку с картинками, например python predict_any.py my_images")

model = RFDETRNano(pretrain_weights=str(ckpt(a.model)),
                   resolution=512, num_classes=num_classes(ckpt(a.model)))
out = WORK / "pred" / Path(a.model).stem.replace("checkpoint_best_total", "custom"); out.mkdir(parents=True, exist_ok=True)
COL = (0, 170, 0)
try:
    font = ImageFont.truetype("arial.ttf", 16)
except OSError:
    font = ImageFont.load_default()

for f in imgs:
    img = Image.open(f).convert("RGB")
    det = predict_tiled(model, img, threshold=a.thr, force=a.split)
    if not a.raw:
        det = refine(det, img.size)
    dr = ImageDraw.Draw(img)
    w = max(2, img.width // 600)
    for (x1, y1, x2, y2), s in zip(det.xyxy, det.confidence):
        dr.rectangle([x1, y1, x2, y2], outline=COL, width=w)
        dr.text((x1 + 2, max(0, y1 - 18)), f"{s:.2f}", fill=COL, font=font)
    name = f"{f.parent.name}_{f.stem}.png"
    img.save(out / name)
    low = int(sum(1 for s in det.confidence if s < 0.6))
    print(f"{f.parent.name}/{f.name}: блоков {len(det.xyxy)}, неуверенных (<0.6) {low}")
print("готово ->", out)
