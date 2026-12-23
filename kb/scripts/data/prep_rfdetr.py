"""work/coco -> work/rfdetr_ds/train и valid (картинки + _annotations.coco.json) в формате RF-DETR.
Запуск: python scripts/data/prep_rfdetr.py"""
import json, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import COCO, RFDETR_DS

shutil.rmtree(RFDETR_DS, ignore_errors=True)
for split, out in (("train", "train"), ("val", "valid")):
    d = json.load(open(COCO / f"{split}.json", encoding="utf-8"))
    (RFDETR_DS / out).mkdir(parents=True, exist_ok=True)
    for im in d["images"]:
        shutil.copy(COCO / "images" / im["file_name"], RFDETR_DS / out / im["file_name"])
    json.dump(d, open(RFDETR_DS / out / "_annotations.coco.json", "w", encoding="utf-8"), ensure_ascii=True)
    print(out, len(d["images"]))
