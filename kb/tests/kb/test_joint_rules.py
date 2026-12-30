"""Правила разрыва таблиц: по одному примеру на правило. Без модели и без книг.
    ../.venv/Scripts/python.exe -m unittest tests.kb.test_joint_rules"""
import sys
import unittest
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/tables"))
from joint_rules import cut_phrase, decide

GRID = [50, 200, 350, 500]


def row(*texts):
    return [{"text": t, "col_from": i, "col_to": i + 1, "rowspan": 1} for i, t in enumerate(texts)]


def ask(a, b, room=0, bottom=700):
    """a, b — последняя строка до разрыва и первая после; room — пустых пунктов под текстом."""
    page = pymupdf.open().new_page()
    for i, c in enumerate(a):
        if c["text"]:
            page.insert_text((GRID[c["col_from"]] + 4, 698 - room), "text", fontsize=10)
    return decide(GRID, {"rows": [a], "bbox": [50, 600, 500, 700]}, {"rows": [b], "bbox": [50, 50, 500, 100]}, page, bottom)


class Rules(unittest.TestCase):
    def check(self, r, answer, rule, check):
        self.assertEqual((r["answer"], r["rule"], r["check"]), (answer, rule, check), r)

    def test_subtitle(self):
        wide = [{"text": "Подзаголовок", "col_from": 0, "col_to": 3, "rowspan": 1}]
        self.check(ask(wide, row("БРА", "Беременность", "Нет")), "new_row", 1, True)

    def test_room_left(self):
        self.check(ask(row("БРА", "Беременность", "Нет"), row("АК", "Отёки", "Нет"), room=40), "new_row", 2, False)

    def test_cut_phrase(self):
        self.check(ask(row("БРА", "Беременность,", "Нет"), row("", "гиперкалиемия", "")), "split", 3, False)

    def test_first_cell_filled(self):
        self.check(ask(row("БРА", "Беременность", "Нет"), row("АК", "Отёки", "Нет")), "new_row", 4, True)

    def test_numbers_in_a_row_are_sure(self):
        self.check(ask(row("3", "Беременность", "Нет"), row("4", "Отёки", "Нет")), "new_row", 4, False)

    def test_first_cell_empty(self):
        self.check(ask(row("БРА", "Беременность", "Нет"), row("", "Гиперкалиемия", "")), "split", 5, False)

    def test_merged_cell(self):
        self.check(ask(row("БРА", "Беременность", "Нет"), row("", "Гиперкалиемия", "Да")), "new_row", 6, True)

    def test_phrase(self):
        self.assertTrue(cut_phrase("снижение риска инсульта и", "Инфаркта"))
        self.assertTrue(cut_phrase("уровень калия (более", "5,5 ммоль/л)"))
        self.assertFalse(cut_phrase("Беременность", "Гиперкалиемия"))


if __name__ == "__main__":
    unittest.main()
