"""Чтение вырезов: что исправляется, что только помечается (scripts/pipeline/text_repair.py).
    python -m unittest tests.kb.test_reading"""
import json, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/pipeline"), str(ROOT / "scripts/eval")]
import text_repair as T
from eval_read import norm, nums
GOLD = ROOT / "data/reading/gold.json"


def fix(t, c=0.6):
    return T.repair(t, [c] * len(t))


class Repair(unittest.TestCase):
    def test_letters_of_other_alphabet(self):
        self.assertEqual(fix("Катетерная аблация (Кlacс I)")["text"], "Катетерная аблация (Класс I)")
        self.assertEqual(fix("OKC")["text"], "ОКС")

    def test_misprint(self):
        self.assertEqual(fix("признаки неотложююго состояния")["text"], "признаки неотложного состояния")

    def test_units_only_marked(self):
        for t in ("125 mг/мл", "35mг/мл", "5 Mr/л"):                    # «пг» или «мг» — по буквам не решить
            r = fix(t); self.assertEqual(r["text"], t); self.assertTrue(r["doubts"], t)

    def test_numbers_never_change(self):
        for t in ("<14O/90 мм рт.ст.", "≥70 лет", "2528 32 35", "12-14 сутки", "0,8 + E ≤ 50 cm/c"):
            r = fix(t); self.assertEqual(nums(r["text"]), nums(t)); self.assertTrue(r["doubts"], t)

    @unittest.skipUnless(GOLD.exists(), "проверочные блоки в git не лежат")
    def test_good_text_untouched(self):
        for g in json.loads(GOLD.read_text(encoding="utf-8")):
            r = T.repair(g["text"], [0.99] * len(g["text"])); self.assertEqual(norm(r["text"]), norm(g["text"]), g["n"])

    def test_unknown_but_sure_word_kept(self):
        self.assertEqual(fix("Гемодинамика нестабильна", 0.99), {"text": "Гемодинамика нестабильна", "fixes": [], "doubts": []})

    def test_third_model_settles(self):
        import readers as R
        soft = T.repair("Шаг 2", other="War 2"); hard = T.repair("120-139 мм", other="120-189 мм")
        self.assertTrue(soft["doubts"]); self.assertTrue(R.settle(soft, 0.01)["doubts"]); self.assertFalse(R.settle(soft, 0.9)["doubts"])
        self.assertTrue(R.settle(hard, 0.9)["doubts"])                                      # разные числа третья модель не снимает
        self.assertTrue(R.settle({"doubts": [{"what": "120", "why": "число или знак прочитаны неуверенно"}]}, 0.9)["doubts"])
        self.assertEqual(R.read_checked([]), [])

    def test_mixed_term_kept(self):
        self.assertEqual(T.repair("СУИQT, КПЖТ")["text"], "СУИQT, КПЖТ")           # С русская, хотя в книгах это слово есть и с латинской C

    def test_rare_word_not_replaced(self):
        for t in ("Уровень тропонина повысился", "Есть очевидцем"):                # таких слов в книгах нет, но они верные
            r = T.repair(t, [0.6] * len(t), other=t); self.assertEqual(r["text"], t); self.assertFalse([d for d in r["doubts"] if "похоже" in d["why"]])
        t = "Ривароксабан/здоксабан"; self.assertEqual(T.repair(t, [0.6] * len(t), other="Ривароксабан/эдоксабан")["text"], "Ривароксабан/эдоксабан")

    def test_second_model_and_lost_lines(self):
        self.assertTrue(T.repair("Подстадия 3", [0.99] * 11, other="Подстация 3")["doubts"])
        self.assertFalse(T.repair("В/в верапамил**", [0.99] * 15, other="B/в верапамил**")["doubts"])
        self.assertTrue(T.repair("не показана", [0.99] * 11, lost=20)["doubts"])


class Train(unittest.TestCase):
    def test_gold_not_in_training(self):
        p = ROOT / "work/reading/train/train.jsonl"
        if not p.exists() or not GOLD.exists():
            self.skipTest("обучающие вырезы не созданы")
        gold = {norm(g["text"]).lower() for g in json.loads(GOLD.read_text(encoding="utf-8")) if len(g["text"]) > 12}
        for l in p.read_text(encoding="utf-8").splitlines():
            t = norm(json.loads(l)["text"]).lower(); self.assertFalse(any(g in t for g in gold), t[:80])


if __name__ == "__main__":
    unittest.main()
