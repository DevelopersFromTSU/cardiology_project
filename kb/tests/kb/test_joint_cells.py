"""Решение по ячейкам на стыке таблицы (scripts/tables/joint_cells.py) и склейка по нему (carry_rule.join_parts)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/tables"))
from carry_rule import join_parts  # noqa: E402
from joint_cells import decide_cells, doubts, repeated_header  # noqa: E402


def cell(c0, c1, text, rowspan=1):
    return {"col_from": c0, "col_to": c1, "width_pct": 0, "rowspan": rowspan, "text": text}


class Decide(unittest.TestCase):
    def test_key_empty_is_split(self):
        a = [[cell(0, 1, "Тикагрелор"), cell(1, 2, "Обычная доза, при ХБП")]]
        b = [cell(0, 1, ""), cell(1, 2, "коррекции дозы не требуется")]
        self.assertEqual(decide_cells(a, b)[:2], ([1, 1], "split"))

    def test_new_row(self):
        a = [[cell(0, 1, "#Дилтиазем"), cell(1, 2, "70–80%"), cell(2, 3, "нет")]]
        b = [cell(0, 1, "Дигоксин**"), cell(1, 2, "20–30%"), cell(2, 3, "нет")]      # «нет» со строчной — значение, не продолжение
        self.assertEqual(decide_cells(a, b)[1], "new_row")

    def test_value_plus_is_not_continuation(self):
        a = [[cell(0, 1, "III"), cell(1, 2, "+++")]]
        b = [cell(0, 1, "IV"), cell(1, 2, "+")]
        self.assertEqual(decide_cells(a, b)[1], "new_row")

    def test_lowercase_majority_is_split(self):
        a = [[cell(0, 1, "Методы"), cell(1, 2, "Нормальное ТВ — дабигатрана"), cell(2, 3, "Нормальные базовые")]]
        b = [cell(0, 1, "ПОАК"), cell(1, 2, "этексилат** не действует"), cell(2, 3, "коагулогические показатели")]
        self.assertEqual(decide_cells(a, b)[1], "split")

    def test_mixed_spanning_cell(self):
        # объединённая сверху ячейка категории продолжается, а в остальных колонках новая строка
        a = [[cell(0, 1, "Антикоагулянты, применяемые при", rowspan=2), cell(1, 2, "Гепарин")], [cell(1, 2, "Эноксапарин")]]
        b = [cell(0, 1, "почечной недостаточности"), cell(1, 2, "Фондапаринукс")]
        cells, ans, _ = decide_cells(a, b)
        self.assertEqual((cells, ans), ([1, 0], "mixed"))


class Header(unittest.TestCase):
    def test_repeated_header(self):
        head = [[cell(0, 1, "Код АТХ"), cell(1, 2, "Наименование лекарственного\nпрепарата")], [cell(0, 1, "C01BC"), cell(1, 2, "Флекаинид")]]
        b = [[cell(0, 1, "Код АТХ"), cell(1, 2, "Наименование лекарственного препарата")], [cell(0, 1, "C01BD"), cell(1, 2, "Амиодарон")]]
        self.assertEqual(repeated_header(head, b), 1)

    def test_no_header_and_header_only_part(self):
        head = [[cell(0, 1, "Код АТХ"), cell(1, 2, "Препарат")]]
        self.assertEqual(repeated_header(head, [[cell(0, 1, "C01BD"), cell(1, 2, "Амиодарон")]]), 0)
        self.assertEqual(repeated_header(head, [[cell(0, 1, "Код АТХ"), cell(1, 2, "Препарат")]]), 0)   # от части не остаётся пусто


class Doubts(unittest.TestCase):
    def test_confident_joints_have_no_doubt(self):
        a = [[cell(0, 1, "Тикагрелор"), cell(1, 2, "Обычная доза, при ХБП")]]
        b = [cell(0, 1, ""), cell(1, 2, "коррекции дозы не требуется")]
        self.assertEqual(doubts(a, b, *decide_cells(a, b)[1:]), [])
        a = [[cell(0, 1, "6."), cell(1, 2, "Выполнена ЭКГ")]]
        b = [cell(0, 1, "7."), cell(1, 2, "Выполнена ЭхоКГ")]                  # нумерация — обычная новая строка
        self.assertEqual(doubts(a, b, *decide_cells(a, b)[1:]), [])

    def test_values_listed_above(self):
        # шкала: в ячейке над первой колонкой перечислены значения («… при поступлении 1»), на новой странице «2-4»
        a = [[cell(0, 1, "Класс сердечной недостаточности по Killip при поступлении 1"), cell(1, 2, "0")]]
        b = [cell(0, 1, "2-4"), cell(1, 2, "17")]
        ans, why = decide_cells(a, b)[1:]
        self.assertEqual(ans, "new_row")
        self.assertEqual(len(doubts(a, b, ans, why)), 1)

    def test_weak_and_mixed(self):
        a = [[cell(0, 1, "• курение,"), cell(1, 2, "")]]
        b = [cell(0, 1, "• Центральное ожирение"), cell(1, 2, "")]
        ans, why = decide_cells(a, b)[1:]
        self.assertEqual((ans, why), ("split", ["unfinished"]))
        self.assertTrue(doubts(a, b, ans, why))
        a = [[cell(0, 1, "Антикоагулянты, применяемые при", rowspan=2), cell(1, 2, "Гепарин")], [cell(1, 2, "Эноксапарин")]]
        b = [cell(0, 1, "почечной недостаточности"), cell(1, 2, "Фондапаринукс")]
        self.assertTrue(doubts(a, b, "mixed", decide_cells(a, b)[2]))


class Join(unittest.TestCase):
    def test_list_split_equals_split(self):
        a = [[cell(0, 1, "Тикагрелор"), cell(1, 2, "Обычная доза,")]]
        b = [[cell(0, 1, ""), cell(1, 2, "при ХБП не меняется")], [cell(0, 1, "Тирофибан"), cell(1, 2, "Нет данных")]]
        self.assertEqual(join_parts(a, b, [1, 1]), join_parts(a, b, "split"))
        self.assertEqual(len(join_parts(a, b, [1, 1])), 2)

    def test_list_new_row_equals_new_row(self):
        a = [[cell(0, 1, "III"), cell(1, 2, "+++")]]
        b = [[cell(0, 1, "IV"), cell(1, 2, "+")]]
        self.assertEqual(join_parts(a, b, [0, 0]), join_parts(a, b, "new_row"))

    def test_mixed(self):
        a = [[cell(0, 1, "Антикоагулянты, применяемые при", rowspan=2), cell(1, 2, "Гепарин")], [cell(1, 2, "Эноксапарин")]]
        b = [[cell(0, 1, "почечной недостаточности"), cell(1, 2, "Фондапаринукс")]]
        rows = join_parts(a, b, [1, 0])
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0][0]["text"], "Антикоагулянты, применяемые при почечной недостаточности")
        self.assertEqual(rows[0][0]["rowspan"], 3)
        self.assertEqual([c["text"] for c in rows[2]], ["Фондапаринукс"])


if __name__ == "__main__":
    unittest.main()
