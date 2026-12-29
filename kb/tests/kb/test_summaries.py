"""Резюме разделов (summaries._write) без модели: проверка чисел, служебные номера объектов, повтор резюме подраздела.
    python tests/kb/test_summaries.py"""
import sys
import unittest
from pathlib import Path

R = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(R / "scripts/kb"), str(R / "scripts/pipeline")]
import summaries  # noqa: E402


def model(*answers):
    """Подменить модель: ответы по очереди, промпты складываются в список."""
    seen, it = [], iter(answers)

    def ask_json(prompt, **kw):
        seen.append(prompt)
        a = next(it)
        if isinstance(a, Exception):
            raise a
        return {"summary": a}
    summaries.llm.ask_json = ask_json
    return seen


TEXT = "Пациентам с ТГ ≥1,7 ммоль/л рекомендованы статины. Таблица T005: Таблица 4. Шкала УДД (стр. 78); полный текст — объект T005"


class Write(unittest.TestCase):
    def setUp(self):
        self.orig = summaries.llm.ask_json

    def tearDown(self):
        summaries.llm.ask_json = self.orig

    def test_ok_first_time(self):
        seen = model("Пороги ТГ 1,7 ммоль/л и шкала УДД (таблица 4).")
        s, dropped = summaries._write("Книга", "3 Лечение", TEXT)
        self.assertEqual((s, dropped), ("Пороги ТГ 1,7 ммоль/л и шкала УДД (таблица 4).", []))
        self.assertEqual(len(seen), 1)

    def test_prompt_has_no_object_ids(self):
        seen = model("Пороги ТГ.")
        summaries._write("Книга", "3 Лечение", TEXT)
        self.assertNotIn("T005", seen[0])
        self.assertIn("Таблица 4. Шкала УДД", seen[0])

    def test_only_sentences_with_foreign_numbers_go(self):
        seen = model("Порог ТГ 1,7 ммоль/л. Доза 40 мг.", "Порог ТГ 1,7 ммоль/л. Доза 80 мг. Шкала УДД.")
        s, dropped = summaries._write("Книга", "3 Лечение", TEXT)
        self.assertEqual(s, "Порог ТГ 1,7 ммоль/л. Шкала УДД.")
        self.assertEqual(dropped, ["80"])
        self.assertIn("40", seen[1])                    # во втором запросе модели названы её чужие числа

    def test_numbers_checked_against_full_text(self):
        model("Целевой ХС ЛНП <1,4 ммоль/л.")           # в показанном тексте (резюме частей) числа нет, в самом разделе есть
        s, dropped = summaries._write("Книга", "3.1", "Части:\n- часть 1: целевые уровни", ref="ХС ЛНП <1,4 ммоль/л")
        self.assertEqual((s, dropped), ("Целевой ХС ЛНП <1,4 ммоль/л.", []))

    def test_object_ids_removed_from_summary(self):
        model("Классы исследований из таблиц T005 и T006. Порядок обновления (T027) описан.")
        s, _ = summaries._write("Книга", "А2", TEXT)
        self.assertEqual(s, "Классы исследований. Порядок обновления описан.")

    def test_copy_of_child_is_asked_again(self):
        kid = "Оценка риска по индексу коронарного кальция и наследственные дислипидемии."
        seen = model(kid, "Оценка риска, наследственные дислипидемии и взаимодействие статинов.")
        s, _ = summaries._write("Книга", "А3.1", "Части:\n- ч.1: " + kid, kids=[kid, "Взаимодействие статинов."])
        self.assertEqual(s, "Оценка риска, наследственные дислипидемии и взаимодействие статинов.")
        self.assertIn("повторило резюме одного подраздела", seen[1])

    def test_not_json_is_asked_again(self):
        seen = model(RuntimeError("модель вернула не JSON"), "Пороги ТГ 1,7 ммоль/л.")
        s, _ = summaries._write("Книга", "3 Лечение", TEXT)
        self.assertEqual(s, "Пороги ТГ 1,7 ммоль/л.")
        self.assertEqual(len(seen), 2)
        self.assertIn("ответ оборвался", seen[1])        # тот же запрос дал бы тот же обрыв

    def test_not_json_three_times_raises(self):
        model(*[RuntimeError("модель вернула не JSON")] * 3)
        with self.assertRaises(RuntimeError):
            summaries._write("Книга", "3 Лечение", TEXT)


if __name__ == "__main__":
    unittest.main()
