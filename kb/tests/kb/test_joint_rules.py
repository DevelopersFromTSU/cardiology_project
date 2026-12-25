"""Правила стыков таблиц (scripts/tables/joint_rules.py): без PDF и Qdrant, на готовых признаках."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/tables"))
from joint_rules import CONT, decide, doubts, edges_match, table_number  # noqa: E402


def feat(**kw):
    f = {"pages": [10, 11], "text_after_a": [], "notes_after_a": [], "text_before_b": [], "caption_a": "", "caption_b": "",
         "marker_b": False, "has_caption_b": False, "width_a": 450.0, "width_b": 450.0, "width_diff": 0.0,
         "cols_a": 4, "cols_b": 4, "row_cells_a": 4, "row_cells_b": 4, "edges_match": 1.0}
    f.update(kw)
    return f


class Rules(unittest.TestCase):
    def test_plain_continuation(self):
        self.assertEqual(decide(feat())[:2], (True, "ok"))

    def test_text_between(self):
        self.assertEqual(decide(feat(text_before_b=["Медикаментозное лечение"]))[1], "text_between")
        self.assertEqual(decide(feat(text_after_a=["Практические аспекты изложены в разделе 3"]))[1], "text_between")

    def test_new_caption_and_numbers(self):
        self.assertEqual(decide(feat(caption_b="Таблица 5. Шкала", has_caption_b=True))[1], "new_caption")
        self.assertEqual(decide(feat(caption_a="Таблица П4/А2. …", caption_b="Продолжение таблицы П5/А2", marker_b=True))[1], "caption_numbers")
        ok = decide(feat(caption_a="Таблица 3. Препараты", caption_b="Продолжение таблицы 3", marker_b=True, has_caption_b=True))
        self.assertTrue(ok[0])

    def test_footnotes(self):
        self.assertEqual(decide(feat(notes_after_a=["Сокращения: АГ — артериальная гипертензия"]))[1], "footnotes")
        self.assertTrue(decide(feat(notes_after_a=["* без поправки"], marker_b=True))[0])          # с маркером допускается одна

    def test_width(self):
        self.assertEqual(decide(feat(width_b=300.0, width_diff=0.5))[1], "width")

    def test_columns_merged_cells(self):
        # продолжение с объединёнными ячейками: колонок меньше, но границы лежат на границах первой части
        self.assertTrue(decide(feat(cols_a=6, cols_b=4, row_cells_a=4, row_cells_b=2, edges_match=1.0))[0])
        self.assertEqual(decide(feat(cols_a=3, cols_b=2, row_cells_a=3, row_cells_b=2, edges_match=0.67))[1], "columns")

    def test_doubts(self):
        self.assertEqual(doubts(feat(), True, "ok"), [])
        self.assertTrue(doubts(feat(width_diff=0.07), True, "ok"))                       # прошло, но ширина почти на пороге
        self.assertTrue(doubts(feat(width_diff=0.2), False, "width"))                    # отсеяно только шириной: похоже на одну
        self.assertEqual(doubts(feat(has_caption_b=True), False, "width"), [])          # у второй своя подпись — точно новая

    def test_edges_match(self):
        self.assertEqual(edges_match([0, 100, 200, 300], [0, 200, 301]), 1.0)
        self.assertLess(edges_match([0, 150, 300], [0, 100, 300]), 0.8)

    def test_markers_and_numbers(self):
        for s in ("Продолжение таблицы 3", "Окончание табл. П2", "Таблица 4 (продолжение)", "Окончание"):
            self.assertTrue(CONT.search(s), s)
        self.assertFalse(CONT.search("продолжение терапии при ХСН"))
        self.assertEqual(table_number("Таблица П4/А3. Скрининг"), "п4/а3")
        self.assertEqual(table_number("Продолжение таблицы 3"), "3")


if __name__ == "__main__":
    unittest.main()
