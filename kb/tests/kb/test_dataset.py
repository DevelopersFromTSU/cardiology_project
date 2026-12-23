"""Набор детектора: проверочная часть неизменна, новые картинки только в обучение, удаление — в корзину.
    python tests/kb/test_dataset.py"""
import io, json, shutil, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from base import I, ROOT, TMP, cleanup, store
SRC = ROOT / "data/dataset"; DST = TMP / "dataset"
import csv
rows = [r for r in csv.DictReader(open(SRC / "index.csv", encoding="utf-8-sig"), delimiter=";") if (SRC / r["file"]).is_file()]
pick = [r for r in rows if r["split"] == "train"][:2] + [r for r in rows if r["split"] == "val"][:2]
for r in pick:
    (DST / r["type"]).mkdir(parents=True, exist_ok=True); f = SRC / r["file"]
    shutil.copy(f, DST / r["file"]); shutil.copy(f.parent / (f.stem + ".blocks.json"), DST / r["type"])
with open(DST / "index.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys(), delimiter=";", lineterminator="\n"); w.writeheader(); w.writerows(pick)
import dataset
from PIL import Image

tearDownModule = cleanup


class Dataset(unittest.TestCase):
    def test_all(self):
        L = dataset.listing()["items"]; tr, val = [next(x for x in L if x["split"] == s) for s in ("train", "val")]
        it = dataset.item(tr["id"]); n = len(it["blocks"])
        r = dataset.save(tr["id"], it["blocks"] + [{"box": [50, 60, 10, 5], "cls": "block"}, {"box": [1, 1, 2, 2]}], "Тест", it["version"])
        self.assertEqual(len(r["blocks"]), n + 1, "перевёрнутая рамка выправлена, точечная отброшена"); self.assertEqual(r["blocks"][-1]["box"], [10, 5, 50, 60])
        with self.assertRaises(store.Bad):
            dataset.save(tr["id"], it["blocks"], "Второй", it["version"])
        for f in (lambda: dataset.save(val["id"], [], "Тест"), lambda: dataset.delete(val["id"], "Тест")):
            with self.assertRaises(store.Bad):
                f()
        b = io.BytesIO(); Image.new("RGB", (300, 200), "white").save(b, "PNG")
        a = dataset.add(b.getvalue(), "../../моя схема.png", "flowchart", "Тест", [{"box": [10, 10, 90, 40]}])
        self.assertEqual(a["split"], "train"); self.assertTrue(dataset.image(a["id"]).resolve().is_relative_to(DST.resolve()))
        with self.assertRaises(store.Bad):
            dataset.add(b.getvalue(), "копия.png", "flowchart", "Тест", [])
        with self.assertRaises(store.Bad):
            dataset.add(Path(dataset.image(val["id"])).read_bytes(), "val.png", "flowchart", "Тест", [])
        with self.assertRaises(store.Bad):
            dataset.add(b"not an image", "x.png", "flowchart", "Тест", [])
        dataset.delete(a["id"], "Тест"); self.assertEqual(len(dataset.listing()["items"]), len(L)); self.assertTrue(list((TMP / "kb/dataset_trash/flowchart").glob("*.png")))
        self.assertEqual([h["action"] for h in dataset.history()], ["убрана из набора", "добавлена картинка", "правка рамок"])


class Figures(unittest.TestCase):
    def test_hand_drawn_figure(self):
        """Картинка, обведённая вручную: сохранённых блоков нет, их ищет детектор (здесь — подставной)."""
        o = store.add_object(I, "Тест", "figure", 40, [80, 100, 500, 400])["object"]; old = dataset.detect
        dataset.detect = lambda im, tag=None: [[5, 6, 50, 20]]
        try:
            r = dataset.figure_blocks(I, o["id"])
        finally:
            dataset.detect = old
        self.assertEqual([b["box"] for b in r["blocks"]], [[5, 6, 50, 20]]); self.assertFalse(r["inDataset"])


if __name__ == "__main__":
    unittest.main()
