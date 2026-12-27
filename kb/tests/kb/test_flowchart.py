"""Блок-схема без модели (scripts/figures/flowchart.py) на нарисованной схеме. Нужна модель OCR models/ocr/eslav/ — без неё тест пропускается."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/figures"))

try:
    import flowchart  # noqa: E402
    import ocr  # noqa: E402
    HAVE = (ocr.MODEL / "inference.onnx").exists()
except ImportError:
    HAVE = False


def font(size):
    from PIL import ImageFont
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return None


def scheme():
    """Рамка -> ромб -> (Да) рамка справа, (Нет) рамка снизу."""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (900, 760), "white")
    d = ImageDraw.Draw(im)
    f = font(26)
    if f is None:
        return None

    def box(x0, y0, x1, y1, text):
        d.rectangle([x0, y0, x1, y1], outline="black", width=3)
        d.text(((x0 + x1) / 2, (y0 + y1) / 2), text, fill="black", font=f, anchor="mm")

    def arrow(x0, y0, x1, y1):
        d.line([x0, y0, x1, y1], fill="black", width=3)
        if x0 == x1:
            s = 1 if y1 > y0 else -1
            d.polygon([(x1 - 10, y1 - 18 * s), (x1 + 10, y1 - 18 * s), (x1, y1)], fill="black")
        else:
            s = 1 if x1 > x0 else -1
            d.polygon([(x1 - 18 * s, y1 - 10), (x1 - 18 * s, y1 + 10), (x1, y1)], fill="black")

    box(250, 30, 650, 120, "Пациент с ФП")
    arrow(450, 120, 450, 200)
    d.polygon([(450, 200), (650, 300), (450, 400), (250, 300)], outline="black", width=3)
    d.text((450, 300), "Кровотечение?", fill="black", font=f, anchor="mm")
    arrow(650, 300, 700, 300)
    d.text((675, 270), "Да", fill="black", font=font(22), anchor="mm")
    box(700, 250, 890, 350, "Отменить")
    arrow(450, 400, 450, 560)
    d.text((490, 480), "Нет", fill="black", font=font(22), anchor="mm")
    box(250, 560, 650, 660, "Продолжить")
    return im


@unittest.skipUnless(HAVE, "нет модели OCR models/ocr/eslav/inference.onnx")
class Flowchart(unittest.TestCase):
    def test_simple_scheme(self):
        im = scheme()
        if im is None:
            self.skipTest("нет шрифта с кириллицей")
        r = flowchart.parse(im)
        name = {n["id"]: n["text"].replace("\n", " ") for n in r["nodes"]}
        edges = {(name[e["src"]], name[e["dst"]], e["label"]) for e in r["edges"]}
        self.assertIn(("Пациент с ФП", "Кровотечение?", ""), edges)
        self.assertIn(("Кровотечение?", "Отменить", "Да"), edges)
        self.assertIn(("Кровотечение?", "Продолжить", "Нет"), edges)
        self.assertEqual(len(edges), 3)
        self.assertTrue(all(e["sure"] and not e["doubt"] for e in r["edges"]))   # наконечники нарисованы — пометок нет

    def test_vlm_verdict(self):
        import vlm
        self.assertEqual(vlm.verdict("3>5", 3, 5), "src_dst")
        self.assertEqual(vlm.verdict("5 -> 3", 3, 5), "dst_src")
        self.assertEqual(vlm.verdict("нет", 3, 5), "none")
        self.assertEqual(vlm.verdict("4>5", 3, 5), "?")

    def test_twins(self):
        self.assertEqual(ocr.fix_twins("HeT"), "Нет")
        self.assertEqual(ocr.fix_twins("Het"), "Нет")
        self.assertEqual(ocr.fix_twins("EOKIB"), "ЕОК I B")
        self.assertEqual(ocr.fix_twins("EOK Ila C"), "ЕОК IIa C")
        self.assertEqual(ocr.fix_twins("ЕОК llaC"), "ЕОК IIa C")
        self.assertEqual(ocr.fix_twins("ЕОК IB"), "ЕОК I B")
        self.assertEqual(ocr.fix_twins("QRS-комплексами"), "QRS-комплексами")
        self.assertEqual(ocr.fix_twins("suргаvеntriсulаr tасhусаrdiа"), "supraventricular tachycardia")

    def test_signs(self):
        self.assertEqual(ocr.fix_signs("Ад 2140/90 мм рт.ст"), "Ад ≥140/90 мм рт.ст")      # «≥» прочитан как «2»
        self.assertEqual(ocr.fix_signs("рСКФ 230"), "рСКФ ≥30")
        self.assertEqual(ocr.fix_signs("≤ 50 х109/л"), "≤ 50 ×10⁹/л")
        self.assertEqual(ocr.fix_signs("АД 120-130"), "АД 120-130")
        self.assertEqual(ocr.fix_signs("12140/90"), "12140/90")


if __name__ == "__main__":
    unittest.main()
