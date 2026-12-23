"""Экспорт data/dataset -> work/coco (train.json, val.json, images/).
Сплит и тип берутся из data/dataset/index.csv (колонки split, type, source).
Класс ignore в аннотации не идёт, а пишется в поле images[].ignore (eval его учитывает).
Запуск: python scripts/data/export_coco.py [--no-synth]"""
import csv, json, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import DATASET, COCO

CATS = [{"id": 1, "name": "block"}]

def main():
    shutil.rmtree(COCO, ignore_errors=True); (COCO / "images").mkdir(parents=True, exist_ok=True)
    sets = {s: {"images": [], "annotations": [], "categories": CATS} for s in ("train", "val")}
    rows = list(csv.DictReader(open(DATASET / "index.csv", encoding="utf-8-sig"), delimiter=";"))
    aid = iid = 1; miss = 0
    for r in rows:
        if r["source"] == "synth" and "--no-synth" in sys.argv: continue
        img = DATASET / r["file"]
        if not img.is_file(): miss += 1; continue          # картинок ESC в репозитории нет (авторские права)
        d = json.load(open(img.parent / (img.stem + ".blocks.json"), encoding="utf-8"))
        W, H = d["size"]; fn = f"{iid:04d}{img.suffix}"
        shutil.copy(img, COCO / "images" / fn)
        sets[r["split"]]["images"].append({"id": iid, "file_name": fn, "width": W, "height": H, "source": img.stem,
            "type": r["type"], "ignore": [b["box"] for b in d["blocks"] if b["cls"] == "ignore"]})
        for b in d["blocks"]:
            if b["cls"] == "ignore": continue
            x1, y1, x2, y2 = b["box"]
            sets[r["split"]]["annotations"].append({"id": aid, "image_id": iid, "category_id": 1,
                "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0,
                "rot": b.get("rot", 0), "added": int(bool(b.get("added")))})
            aid += 1
        iid += 1
    for k, v in sets.items():
        json.dump(v, open(COCO / f"{k}.json", "w", encoding="utf-8"), ensure_ascii=True)
        print(k, len(v["images"]), "img", len(v["annotations"]), "ann")
    if miss: print("нет файлов, пропущено:", miss)

if __name__ == "__main__":
    main()
