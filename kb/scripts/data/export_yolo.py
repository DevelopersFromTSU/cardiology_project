"""Набор для DocLayout-YOLO из work/coco (сначала scripts/data/export_coco.py).
Запуск из корня проекта:  python scripts/data/export_yolo.py
Результат: work/yolo_ds/{images,labels}/{train,val}/ + work/yolo_ds/data.yaml. Один класс block (0).
Зоны ignore в разметку не идут (как и в RF-DETR: они лишь не размечены; eval их учитывает отдельно)."""
import json, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import COCO, YOLO_DS

shutil.rmtree(YOLO_DS, ignore_errors=True)
for split in ("train", "val"):
    (YOLO_DS / "images" / split).mkdir(parents=True, exist_ok=True)
    (YOLO_DS / "labels" / split).mkdir(parents=True, exist_ok=True)
    js = json.load(open(COCO / f"{split}.json", encoding="utf-8"))
    ann = {}
    for a in js["annotations"]:
        ann.setdefault(a["image_id"], []).append(a["bbox"])
    nb = 0
    for im in js["images"]:
        W, H = im["width"], im["height"]
        shutil.copy2(COCO / "images" / im["file_name"], YOLO_DS / "images" / split / im["file_name"])
        lines = []
        for x, y, w, h in ann.get(im["id"], []):
            x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue
            lines.append(f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
        (YOLO_DS / "labels" / split / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
        nb += len(lines)
    print(f"{split}: {len(js['images'])} img, {nb} рамок")
(YOLO_DS / "data.yaml").write_text(f"path: {YOLO_DS.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: block\n", encoding="utf-8")
print("готово:", YOLO_DS)
