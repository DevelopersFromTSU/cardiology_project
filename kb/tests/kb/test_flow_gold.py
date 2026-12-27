"""Ручной эталон связей блок-схем (scripts/figures/flow_gold.py): разбор файла эталона, дерева «->» и сопоставление
узлов кода с узлами эталона."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/figures"))
import flow_gold  # noqa: E402

try:
    import flowchart  # noqa: E402
except ImportError:
    flowchart = None


class Gold(unittest.TestCase):
    def test_read_gold(self):
        text = ("# Эталон связей: книга, p001.png\n\n[узлы]\n"
                "# подписи «да/нет» — не узлы\n"
                "1 | 10,10,100,50 | Начало\n"
                "21 | 10,60,100,90 | #Верапамил** (Класс I)\n"
                "+1 | | узел, которого код не нашёл\n\n"
                "[связи]\n1 -> 21 | Да   # комментарий\n21 -> +1\n# 1 -> +1   # закомментирована\n")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.txt"
            p.write_text(text, encoding="utf-8")
            nodes, edges = flow_gold.read_gold(p)
        self.assertEqual(nodes["21"]["text"], "#Верапамил** (Класс I)")
        self.assertEqual(nodes["1"]["box"], [10, 10, 100, 50])
        self.assertIsNone(nodes["+1"]["box"])
        self.assertEqual(edges, [("1", "21", "Да"), ("21", "+1", "")])

    def test_description_edges_nested(self):
        text = ("Диагноз подтвержден?\n"
                "  -> (Нет) Продолжение поиска\n"
                "  -> (Да) Терапия эффективна?\n"
                "    -> (Да) Реабилитация\n"
                "    -> (Нет) (см. «Продолжение»)\n")
        e = flow_gold.description_edges(text)
        self.assertIn(("Диагноз подтвержден?", "Продолжение поиска", "Нет"), e)
        self.assertIn(("Терапия эффективна?", "Реабилитация", "Да"), e)
        self.assertIn(("Терапия эффективна?", "Продолжение поиска", "Нет"), e)    # «см.» -> узел с этим началом
        self.assertEqual(len(e), 4)

    def test_flat_ambiguous(self):
        flat = "А\n-> Б\n-> В\n-> Г\n-> Д\n"
        self.assertTrue(flow_gold.flat_ambiguous(flat))
        self.assertFalse(flow_gold.flat_ambiguous("А\n  -> Б\n    -> В\n  -> Г\n  -> Д\n"))

    def test_inside_part(self):
        self.assertAlmostEqual(flow_gold.inside_part([0, 0, 10, 10], [0, 0, 100, 100]), 1.0)
        self.assertAlmostEqual(flow_gold.inside_part([0, 0, 10, 10], [5, 0, 100, 100]), 0.5)



@unittest.skipIf(flowchart is None, "нет OpenCV")
class Labels(unittest.TestCase):
    """Подписи «да/нет» на линиях: кружок с «да» — не узел; в «нет» сходятся несколько линий."""

    def node(self, i, box, text, kind="box"):
        return {"id": i, "box": box, "text": text, "kind": kind}

    def test_circle_is_label(self):
        nodes = [self.node(1, [100, 0, 400, 60], "Риск анестезии"), self.node(2, [230, 100, 270, 140], "да"),
                 self.node(3, [100, 200, 400, 260], "Прокаинамид")]
        edges = [{"src": 1, "dst": 2, "label": "", "sure": False}, {"src": 2, "dst": 3, "label": "", "sure": False}]
        nodes, edges = flowchart.through_labels(nodes, edges)
        self.assertEqual([(e["src"], e["dst"], e["label"]) for e in edges], [(1, 3, "да")])
        self.assertEqual(nodes[1]["kind"], "label")

    def test_big_box_is_not_label(self):
        self.assertFalse(flowchart.is_label(self.node(1, [0, 0, 400, 60], "Да")))
        self.assertTrue(flowchart.is_label(self.node(1, [0, 0, 40, 30], "HET")))    # латиница у OCR

    def test_many_lines_into_one_label(self):
        nodes = [self.node(1, [0, 0, 200, 60], "Первичные"), self.node(2, [300, 0, 500, 60], "Промежуточные"),
                 self.node(3, [100, 200, 140, 230], "нет", "free"), self.node(4, [0, 300, 200, 360], "Продолжить СЛР")]
        edges = [{"src": 1, "dst": 3, "label": "", "sure": True}, {"src": 2, "dst": 3, "label": "", "sure": True},
                 {"src": 3, "dst": 4, "label": "", "sure": True}]
        nodes, edges = flowchart.through_labels(nodes, edges)
        self.assertEqual(sorted((e["src"], e["dst"]) for e in edges), [(1, 4), (2, 4)])
        self.assertTrue(all(e["label"] == "нет" and e["sure"] for e in edges))


    def free(self, box, text, kind="free"):
        return {"box": box, "kind": kind, "lines": [{"box": box, "text": text}]}

    def test_lane_captions(self):
        nodes = [self.free([200, 100, 284, 130], "ПМК"), self.free([150, 300, 285, 330], "ДИАГНОЗ"),
                 self.free([120, 600, 283, 630], "РЕПЕРФУЗИЯ"), self.free([150, 450, 284, 470], "Да"),
                 self.free([600, 300, 800, 330], "Блок справа")]
        flowchart.lanes(nodes, w=1400)
        self.assertEqual([n["kind"] for n in nodes], ["caption", "caption", "caption", "free", "free"])

    def test_diamond_piece_attached(self):
        import numpy as np
        dark = np.zeros((400, 800), bool)
        box = {"box": [300, 100, 500, 160], "kind": "box", "lines": [{"box": [320, 120, 480, 150], "text": "Цель:"}]}
        piece = self.free([310, 155, 490, 180], "ранняя кардиоверсия")
        far = self.free([310, 260, 490, 285], "Другой блок")             # далеко — не часть
        nodes = flowchart.attach_pieces([box, piece, far], dark)
        self.assertEqual(len(nodes), 2)
        self.assertEqual(nodes[0]["box"], [300, 100, 500, 180])



try:
    import figures_local  # noqa: E402
except ImportError:
    figures_local = None


@unittest.skipIf(figures_local is None, "нет зависимостей figures_local")
class ExtraDoubts(unittest.TestCase):
    """Общие пометки картинок (3.6): неуверенный OCR в числах, блок схемы без связей, текст по порядку чтения."""

    def test_ocr_numbers_only(self):
        lines = [{"box": [0, 0, 10, 10], "text": "ЛЖ 35 %", "score": 0.7},
                 {"box": [0, 0, 10, 10], "text": "Кардиоверсия", "score": 0.5},
                 {"box": [0, 0, 10, 10], "text": "≥140/90", "score": 0.98}]
        d = figures_local.extra_doubts("table", lines, None, False)
        self.assertEqual([x["kind"] for x in d], ["ocr"])
        self.assertIn("ЛЖ 35", d[0]["src"])
        self.assertNotIn("Кардиоверсия", d[0]["src"])

    def test_loose_and_reading(self):
        flow = {"size": [1000, 1000], "edges": [{"src": 1, "dst": 2}],
                "nodes": [{"id": 1, "box": [0, 200, 100, 250], "text": "А", "kind": "box", "ocr": []},
                          {"id": 2, "box": [0, 400, 100, 450], "text": "Б", "kind": "box", "ocr": []},
                          {"id": 3, "box": [500, 400, 600, 450], "text": "Брошенный блок", "kind": "box", "ocr": []},
                          {"id": 4, "box": [0, 10, 900, 40], "text": "Заголовок", "kind": "box", "ocr": []}]}
        d = figures_local.extra_doubts("flowchart", [], flow, False)
        self.assertEqual([x["kind"] for x in d], ["loose"])
        self.assertIn("Брошенный блок", d[0]["src"])
        self.assertEqual([x["kind"] for x in figures_local.extra_doubts("infographic", [], None, True)], ["reading"])


if __name__ == "__main__":
    unittest.main()
