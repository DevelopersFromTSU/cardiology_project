"""Проверка самих метрик на придуманных анкетах: python -m unittest eval.test_quality"""
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("BACKEND_FAKE_LLM", "1")
os.environ.setdefault("BACKEND_FAKE_RAG", "1")

from eval import blind, judge, quality, rubric_batch, stats  # noqa: E402
from eval.facts_check import check  # noqa: E402

A = """АНКЕТА ПАЦИЕНТА (заполнена самостоятельно)

ВОПРОС: Пожалуйста, укажите ваше ФИО, возраст (а также рост и вес, если помните):
ОТВЕТ: ФИО: Придуманный П. П.; возраст: 61 год; рост: 176 см; вес: 95 кг

ВОПРОС: Беспокоят ли вас давящие, жгучие или сжимающие боли за грудиной?
ОТВЕТ: Да

ВОПРОС: Опишите боль подробнее: как она ощущается, что ее провоцирует (например, ходьба, стресс), сколько она обычно длится и чем вы ее снимаете?
ОТВЕТ: Давит за грудиной при подъёме на 2 этаж, минут 7, проходит в покое

ВОПРОС: Бывает ли у вас одышка при обычной ходьбе или когда вы ложитесь горизонтально? Отекают ли у вас ноги к вечеру?
ОТВЕТ: Нет

ВОПРОС: Бывают ли приступы внезапного сильного или неритмичного сердцебиения, ощущение «замирания» или «кувыркания» сердца в груди?
ОТВЕТ: Нет

ВОПРОС: Какое у вас обычно артериальное давление (ваше привычное «рабочее» давление)?
ОТВЕТ: 140–159 / 90–99 мм рт. ст. (диапазон)

ВОПРОС: Вы курите?
ОТВЕТ: Да

ВОПРОС: Расскажите подробнее: сколько лет курите (или курили), сколько сигарет в день? Если бросили — как давно?
ОТВЕТ: 30 лет, пачка в день

ВОПРОС: Были ли у ваших кровных родственников (родители, братья, сестры) ранние инфаркты, инсульты или гипертония?
ОТВЕТ: Не знаю

ВОПРОС: Перечислите названия препаратов и их дозировки, если помните (например: Конкор 5 мг утром, Тромбо АСС 100 мг вечером).
ОТВЕТ: Лозартан 50 мг утром, бисопролол 5 мг

ВОПРОС: Отметьте, если у вас когда-либо были официально диагностированы следующие заболевания (можно выбрать несколько):
ОТВЕТ: Гипертония
"""
GOOD = """1. ПАСПОРТНЫЕ ДАННЫЕ: 61 год, пол не указан, рост 176 см, вес 95 кг.
2. ВЕДУЩИЕ ЖАЛОБЫ:
- Давящая боль за грудиной при подъёме на 2 этаж, длительность 7 минут, проходит в покое.
- Отрицает: одышку, отёки, сердцебиение и перебои.
3. ГЕМОДИНАМИКА: рабочее АД 140–159/90–99 мм рт. ст.
4. ФАКТОРЫ РИСКА: курит 30 лет, пачка в день.
5. АЛЛЕРГИИ И ПОСТОЯННЫЕ ЛЕКАРСТВА: лозартан 50 мг утром, бисопролол 5 мг.
6. КАРДИО- И СОМАТИЧЕСКИЙ АНАМНЕЗ: гипертоническая болезнь; инфаркт, инсульт, диабет, ИБС — в списке не отмечены.
7. СЕМЕЙНЫЙ АНАМНЕЗ: ранние ССЗ у родственников — данных нет.
8. ДОПОЛНИТЕЛЬНАЯ ИНФОРМАЦИЯ: нет."""
BAD = GOOD.replace("Отрицает: одышку, отёки, сердцебиение и перебои", "Одышка при ходьбе; сердцебиение отрицает") \
    .replace("курит 30 лет, пачка в день", "не курит").replace("бисопролол 5 мг", "аспирин 75 мг").replace("вес 95 кг", "вес 90 кг")
CH = {"chunkId": "c1", "documentTitle": "КР", "page": "5", "text": "Рекомендуется отказ от курения всем пациентам. ЭКГ в покое рекомендована.", "rank": 1, "score": 1, "cited": True}


def run(bmi="30,7", quote="Рекомендуется отказ от курения всем пациентам", facts=GOOD, extra=()):
    st = [{"id": "1", "section": "3. Анамнез жизни и факторы риска", "kind": "fact", "text": f"ИМТ {bmi} кг/м², стаж 30 пачка-лет", "citations": [], "verification": "pending"},
          {"id": "2", "section": "6. Тактика и план обследования", "kind": "recommendation", "text": "Отказ от курения", "verification": "ok",
           "citations": [{"chunkId": "c1", "documentTitle": "КР", "page": "5", "quote": quote, "score": 1}]},
          *({"id": str(i), "section": "7. Что необходимо уточнить при очном осмотре", "kind": "fact", "text": t, "citations": [], "verification": "pending"} for i, t in enumerate(extra, 9))]
    return {"statements": st, "facts": facts, "chunks": [CH], "calls": [], "usage": {"totalTokens": 100}, "timing": {"retrievalMs": 1, "generationMs": 1, "totalMs": 2000},
            "meta": {"questionnaire": "anketa_90.txt"}}


class Facts(unittest.TestCase):
    def test_good(self):
        r = check(A, GOOD)
        self.assertEqual([f for f in r["fields"] if not f["ok"]], [])
        self.assertEqual((r["negation"], r["extra_numbers"]), ([], []))

    def test_errors_are_caught(self):
        r = check(A, BAD)
        self.assertEqual({f["field"] for f in r["fields"] if not f["ok"]}, {"вес", "одышка", "курение", "препарат: бисопролол"})
        self.assertEqual({f["field"] for f in r["negation"]}, {"одышка", "курение"})
        self.assertEqual(r["extra_numbers"], ["75"])                    # 90 есть в анкете: это давление

    def test_label_format(self):                # так отвечает Gemini: «показатель: значение»
        r = check(A, """2. ВЕДУЩИЕ ЖАЛОБЫ:
- Боль в груди: локализация — за грудиной; иррадиация — не указано; длительность — 7 минут.
- Одышка, ортопноэ, ночные приступы удушья: Отрицает
- Сердцебиение и перебои: Да (замирание)
4. ФАКТОРЫ РИСКА:
- Курение: стаж 30 лет; отказ — не указано
6. КАРДИО- И СОМАТИЧЕСКИЙ АНАМНЕЗ:
- Инфаркт: В списке не отмечено
7. СЕМЕЙНЫЙ АНАМНЕЗ: Не исследовано / данных нет.""")
        got = {f["field"]: (f["got"], f["ok"]) for f in r["fields"]}
        self.assertEqual([got[x] for x in ("боль в груди", "одышка", "сердцебиение", "курение", "диагноз: инфаркт", "семейный анамнез")],
                         [("yes", True), ("no", True), ("yes", False), ("yes", True), ("unmarked", True), ("unknown", True)])

    def test_unmarked_is_not_denied(self):
        r = check(A, GOOD.replace("инфаркт, инсульт, диабет, ИБС — в списке не отмечены", "инфаркт отрицает"))
        self.assertEqual([f["field"] for f in r["negation"]], ["диагноз: инфаркт"])


class Stats(unittest.TestCase):
    def test_clusters(self):
        few, many = {i: (i % 2 * 10, 10) for i in range(6)}, {i: (5, 10) for i in range(6)}
        self.assertEqual(stats.ci(many)["low"], stats.ci(many)["high"])       # все анкеты одинаковы — разброса нет
        self.assertGreater(stats.ci(few)["high"] - stats.ci(few)["low"], 0.5)  # пунктов столько же, но анкеты разные
        self.assertIsNone(stats.ci({1: (3, 4)})["low"])

    def test_paired(self):
        a, b = {i: (8 + i % 2, 10) for i in range(8)}, {i: (5 + i % 2, 10) for i in range(8)}
        x = stats.paired(a, b)
        self.assertTrue(x["proven"])
        self.assertAlmostEqual(x["diff"], 0.3)
        self.assertFalse(stats.paired(a, a)["proven"])


class Quality(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runs, self.ank = self.root / "runs", self.root / "Анкеты"
        (self.ank / "etalon").mkdir(parents=True)
        (self.ank / "anketa_90.txt").write_text(A, encoding="utf-8")
        (self.ank / "etalon/rubric_90.json").write_text(json.dumps({"id": "90", "checks": [
            {"id": "smoke", "desc": "Отказ от курения", "type": "require", "any": ["отказ от курения"], "kind": "anketa"},
            {"id": "ecg", "desc": "Сказано, что нужна ЭКГ", "type": "require", "any": ["электрокардиограф"], "kind": "needs_data", "red_flag": True},
            {"id": "dose", "desc": "Нет назначений", "type": "forbid", "any": ["назначить"], "kind": "doctor"}]}, ensure_ascii=False), encoding="utf-8")
        for m in (quality, rubric_batch, blind):
            for k, v in (("RUNS", self.runs), ("ANKETY", self.ank), ("RUBRICS", self.ank / "etalon")):
                if hasattr(m, k):
                    p = mock.patch.object(m, k, v)
                    p.start()
                    self.addCleanup(p.stop)
        p = mock.patch.object(judge, "CACHE", self.runs / "_judge.json")
        p.start()
        self.addCleanup(p.stop)

    def put(self, label, r):
        (self.runs / label).mkdir(parents=True, exist_ok=True)
        (self.runs / label / "anketa_90.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")

    def test_numbers(self):
        self.assertEqual(quality.numbers(A, run()["statements"])[:2], (0, 2))
        self.assertEqual(quality.numbers(A, run("31,2")["statements"])[:2], (1, 2))

    def test_report_judge_and_manual(self):
        self.put("x", run(quote="Этой фразы нет", extra=["Сделать ЭКГ"]))
        s = quality.summary(quality.load("x", False, ""))
        self.assertEqual((s["quotes"]["n"], s["rubric"]["n"], s["red_flags"]["n"], s["facts_f1"]["value"]), (0, 2, 0, 1.0))

        def fake(prompt, system, temperature=0.2):
            n = len(re.findall(r"(?m)^\d+\. ", prompt.split("ФАКТЫ:\n")[-1].split("ПУНКТЫ:\n")[-1]))
            v = {judge.FACTS: "ok", judge.FAITH: "no", judge.ITEMS: "yes"}[system]
            return {"text": json.dumps({"items": [{"n": i, "v": v, "why": ""} for i in range(1, n + 1)]})}
        with mock.patch.object(judge.llm, "generate", fake):
            cases = quality.load("x", True, "t")
        s = quality.summary(cases)
        self.assertEqual((s["rubric"]["n"], s["red_flags"]["n"], s["faithful"]["n"], s["facts_extra"]["n"]), (3, 1, 0, 0))
        quality.write("x", cases, s, True)
        f = self.runs / "x/spor.csv"                        # регулярка и судья разошлись — решает человек
        f.write_text(f.read_text(encoding="utf-8-sig").rstrip() + "0\n", encoding="utf-8-sig")
        self.assertEqual(quality.summary(quality.load("x", False, ""))["rubric"]["n"], 2)

    def test_stability_and_blind(self):
        for i, e in enumerate((["Нужна электрокардиография"], [], ["Нужна электрокардиография"]), 1):
            self.put(f"s.{i}", run(extra=e))
        quality.stability("s", False, "")
        self.assertIn("33% (1/3)", (self.runs / "s.1/stability.md").read_text(encoding="utf-8"))
        blind.make(["s.1", "s.2"], "t", 1)
        page = (self.runs / "_blind/t/form.html").read_text(encoding="utf-8")
        self.assertNotIn("Придуманный", page)
        self.assertNotIn("s.1", page)
        key = json.loads((self.runs / "_blind/t/key.json").read_text(encoding="utf-8"))
        ans = {"name": "t", "doctor": "Д", "cases": {i: {"statements": {str(n): {"v": "ok"} if n else {"v": "made_up", "sev": "major"} for n in range(k["statements"])},
               "pdqi": {x: "4" for x in blind.PDQI}, "flags": "yes", "use": "edit"} for i, k in key.items()}}
        (self.root / "a.json").write_text(json.dumps(ans), encoding="utf-8")
        blind.summarize("t", [str(self.root / "a.json")])
        res = (self.runs / "_blind/t/result.md").read_text(encoding="utf-8")
        self.assertIn("36.0 из 45", res)
        self.assertIn("серьёзных ошибок на случай: 1.0", res)


if __name__ == "__main__":
    unittest.main()
