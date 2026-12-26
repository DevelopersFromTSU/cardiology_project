"""Шкала из кружков (scripts/figures/matrix.py) и таблица картинкой (table_image.py) на нарисованных картинках.
Нужна модель OCR models/ocr/eslav/ — без неё тесты пропускаются."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/figures"))

try:
    import matrix  # noqa: E402
    import ocr  # noqa: E402
    import table_image  # noqa: E402
    HAVE = (ocr.MODEL / "inference.onnx").exists()
except ImportError:
    HAVE = False


def font(size, bold=False):
    from PIL import ImageFont
    names = ("DejaVuSans-Bold.ttf", "arialbd.ttf") if bold else ("DejaVuSans.ttf", "arial.ttf")
    for d in ("/usr/share/fonts/truetype/dejavu/", "C:/Windows/Fonts/"):
        for n in names:
            if Path(d + n).exists():
                return ImageFont.truetype(d + n, size)
    return None


# значения растут слева направо и снизу вверх, как в SCORE2
VALUES = {
    ("65-69", 0): [[27, 28, 30, 31], [22, 23, 24, 26], [18, 19, 20, 21], [15, 16, 16, 17]],
    ("65-69", 1): [[41, 42, 44, 46], [34, 36, 37, 39], [28, 30, 31, 33], [23, 24, 26, 27]],
    ("60-64", 0): [[20, 21, 22, 24], [16, 17, 18, 19], [12, 13, 14, 15], [10, 11, 11, 12]],
    ("60-64", 1): [[33, 35, 37, 39], [27, 29, 30, 32], [22, 23, 25, 26], [17, 18, 20, 21]],
}
SBP = ["160-179", "140-159", "120-139", "100-119"]


def score_chart(break_one=False):
    from PIL import Image, ImageDraw
    f, fb, fh = font(22), font(20, bold=True), font(28)
    if f is None:
        return None
    im = Image.new("RGB", (900, 760), (245, 245, 250))
    d = ImageDraw.Draw(im)
    d.text((330, 30), "Не курит", fill="black", font=fh, anchor="mm")
    d.text((630, 30), "Курит", fill="black", font=fh, anchor="mm")
    y = 110
    for age in ("65-69", "60-64"):
        for ri in range(4):
            d.text((90, y), SBP[ri], fill="black", font=f, anchor="mm")
            for g, x0 in ((0, 250), (1, 550)):
                for ci in range(4):
                    v = VALUES[(age, g)][ri][ci]
                    if break_one and (age, g, ri, ci) == ("60-64", 0, 0, 0):
                        v = 99                                    # нарушает рост — должна быть пометка
                    cx = x0 + ci * 52
                    d.ellipse([cx - 20, y - 20, cx + 20, y + 20], fill=(160, 30, 40))
                    d.text((cx, y), str(v), fill="white", font=fb, anchor="mm")
            if ri == 1:
                d.text((480, y + 26), age, fill="black", font=f, anchor="mm")
            y += 50
        y += 30
    return im


@unittest.skipUnless(HAVE, "нет модели OCR models/ocr/eslav/inference.onnx")
class Matrix(unittest.TestCase):
    def test_reads_grid(self):
        im = score_chart()
        if im is None:
            self.skipTest("нет шрифта с кириллицей")
        r = matrix.parse(im)
        self.assertEqual(len(r["cells"]), 64)
        self.assertEqual([b["label"] for b in r["blocks"]], ["65-69", "60-64"])
        self.assertEqual(r["groups"], ["Не курит", "Курит"])
        got = {(b["label"], g): [[int(c["value"]) for c in rw["groups"][g]] for rw in b["rows"]]
               for b in r["blocks"] for g in range(2)}
        right = sum(a == b for k in VALUES for ra, rb in zip(got[k], VALUES[k]) for a, b in zip(ra, rb))
        self.assertGreaterEqual(right, 60)
        for c in r["cells"]:                       # без пометки — только верные числа
            if c["sure"]:
                b = next(b for b in r["blocks"] if any(c in rw["groups"][g] for rw in b["rows"] for g in range(2)))
                ri, g, ci = next((i, g, rw["groups"][g].index(c)) for i, rw in enumerate(b["rows"]) for g in range(2)
                                 if c in rw["groups"][g])
                self.assertEqual(int(c["value"]), VALUES[(b["label"], g)][ri][ci])
        title, text = matrix.text(r)
        self.assertIn("Строки сверху вниз: 160-179, 140-159, 120-139, 100-119", text)
        self.assertIn("65-69:", text)

    def test_flags_broken_growth(self):
        im = score_chart(break_one=True)
        if im is None:
            self.skipTest("нет шрифта с кириллицей")
        r = matrix.parse(im)
        c = next(c for c in r["cells"] if c["value"] == "99")
        self.assertFalse(c["sure"])
        self.assertIn("не растёт", c["doubt"])

    def test_clean(self):
        self.assertEqual(matrix.clean("п"), "11")
        self.assertEqual(matrix.clean("1з"), "13")
        self.assertEqual(matrix.clean("(5"), "5")
        self.assertEqual(matrix.clean("S"), "5")


def lined_table():
    from PIL import Image, ImageDraw
    f = font(24)
    if f is None:
        return None
    im = Image.new("RGB", (900, 330), "white")
    d = ImageDraw.Draw(im)
    rows = [["Показатель", "Характеристика"], ["Состояние", "Коронарный атеросклероз"],
            ["Форма", "Компьютерная программа"], ["Оценка", "ЧКВ до 22 баллов"]]
    for i, (a, b) in enumerate(rows):
        y = 20 + i * 70
        d.text((40, y + 22), a, fill="black", font=f)
        d.text((300, y + 22), b, fill="black", font=f)
    for i in range(5):
        d.line([20, 20 + i * 70, 880, 20 + i * 70], fill="black", width=2)
    for x in (20, 280, 880):
        d.line([x, 20, x, 300], fill="black", width=2)
    return im


def legend():
    from PIL import Image, ImageDraw
    f = font(24)
    if f is None:
        return None
    im = Image.new("RGB", (800, 260), "white")
    d = ImageDraw.Draw(im)
    for x, t in ((260, "<50 лет"), (450, "50-69 лет"), (640, "≥70 лет")):
        d.text((x, 30), t, fill="black", font=f, anchor="mm")
    data = [((90, 190, 90), ["<2.5%", "<5%", "<7.5%"]), ((240, 180, 40), ["2.5-7.5%", "5-10%", "7.5-15%"]),
            ((200, 30, 30), ["≥7.5%", "≥10%", "≥15%"])]
    for i, (col, vals) in enumerate(data):
        y = 90 + i * 60
        d.rectangle([60, y - 20, 110, y + 20], fill=col)
        for x, t in zip((260, 450, 640), vals):
            d.text((x, y), t, fill="black", font=f, anchor="mm")
    return im


@unittest.skipUnless(HAVE, "нет модели OCR models/ocr/eslav/inference.onnx")
class TableImage(unittest.TestCase):
    def test_lined(self):
        im = lined_table()
        if im is None:
            self.skipTest("нет шрифта с кириллицей")
        r = table_image.parse(im)
        self.assertEqual(r["by"], "линии")
        self.assertEqual(r["rows"][0], ["Показатель", "Характеристика"])
        self.assertEqual(r["rows"][2], ["Форма", "Компьютерная программа"])
        self.assertEqual(len(r["rows"]), 4)

    def test_legend_without_lines(self):
        im = legend()
        if im is None:
            self.skipTest("нет шрифта с кириллицей")
        r = table_image.parse(im)
        self.assertEqual(r["by"], "промежутки")
        self.assertEqual([row[0] for row in r["rows"][1:]], ["зелёный", "жёлтый", "красный"])
        self.assertEqual(r["rows"][1][1:], ["<2.5%", "<5%", "<7.5%"])
        self.assertEqual(len(r["rows"][0]), 4)

    def test_join_lines(self):
        self.assertEqual(table_image.join_lines(["восприни-", "маемая (ые)"]), "воспринимаемая (ые)")
        self.assertEqual(table_image.join_lines(["АВ-", "Блокада"]), "АВ- Блокада")


if __name__ == "__main__":
    unittest.main()
