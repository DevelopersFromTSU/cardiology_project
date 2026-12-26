"""Ручной эталон связей блок-схем (scripts/figures/flow_gold.py): разбор файла эталона, дерева «->» и сопоставление
узлов кода с узлами эталона."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/figures"))
import flow_gold  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
