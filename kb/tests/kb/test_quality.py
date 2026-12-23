"""Оценка чанков ловит порчу: портим исправный чанк и ждём причину. Дерево и рамки: всё на месте, части режутся по границам абзацев.
    python tests/kb/test_quality.py"""
import copy, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from base import D, I, cleanup, store
import assemble_book, layout, quality, search, metrics, tree

tearDownModule = cleanup


def setUpModule():
    assemble_book.assemble(store.pdf_of(D.name), out=D)


OK = {"found": 1.0}


class Quality(unittest.TestCase):
    def codes(self, text, loc=OK):
        c = {"text": "Раздел\n\n" + text, "section": "S1"}
        return {x["code"] for x in quality.common_reasons(c["text"]) + quality.text_reasons(c, loc, set())}

    def test_text(self):
        good = "Всем пациентам с ИМпST рекомендуется приём статинов в высокой дозе для снижения риска осложнений."
        self.assertEqual(self.codes(good), set())
        self.assertIn("cut_start", self.codes("и далее " + good)); self.assertIn("mixed", self.codes(good + " Cтадии болезни."))
        self.assertIn("glyph", self.codes(good + " \uf0b3 5")); self.assertIn("unread", self.codes(good + " [?].")); self.assertIn("tiny", self.codes("Нет."))
        self.assertIn("not_in_pdf", self.codes(good, {"found": 0.8}))

    def test_table_numbers(self):
        o = {"type": "table", "title": "Таблица 1", "rows": [["Доза", "10 мг"], ["Срок", "28 дней"]], "text": "| Доза | 10 мг |\n| Срок | 28 дней |"}
        self.assertEqual(quality.object_reasons(o, "Доза 10 мг Срок 28 дней"), [])
        self.assertEqual([x["code"] for x in quality.object_reasons(o, "Доза 10 мг Срок 28 дней 75")], ["lost_numbers"])

    def test_figure(self):
        o = {"type": "figure", "title": "Схема", "rows": [], "text": "Измерить ХС ЛНП, при уровне выше 1,8 начать терапию статином.", "blocks": [{"text": "ХС ЛНП"}, {"text": "выше 1,8"}, {"text": "повторить через 12 недель"}]}
        self.assertEqual({x["code"] for x in quality.object_reasons(o, "")}, {"lost_numbers", "blocks_lost", "unchecked"})
        self.assertEqual({x["code"] for x in quality.object_reasons(o | {"checked": True}, "")}, {"lost_numbers", "blocks_lost"})

    def test_figure_checked(self):
        """Сверенная глазами картинка не помечается, пока её описание не изменилось."""
        import json
        o = lambda t: {"F001": {"type": "figure", "file": "figures/a.png", "text": t}}
        p = D / "checked_test.json"; p.write_text(json.dumps({"a.png": quality.text_hash("Да -> ЭФИ")}), encoding="utf-8")
        for t, ok in (("Да -> ЭФИ", True), ("Да  ->\nЭФИ", True), ("Да -> КА", False)):
            x = o(t); assemble_book.mark_checked(x, p); self.assertEqual(x["F001"]["checked"], ok, t)

    def test_layout_detects_foreign_text(self):
        C = copy.deepcopy(store.read(D, "chunks.jsonl")); c = next(c for c in C if c["type"] == "text" and len(c["text"]) > 600)
        import pymupdf
        st = layout.Stream(pymupdf.open(store.pdf_of(D.name))); body = c["text"].partition("\n\n")[2].split("\n")[0]; a = layout.letters(body)
        lo, hi = st.first[c["page"]], st.first[c.get("page_end", c["page"]) + 1]
        self.assertEqual(sum(y - x for x, y in st.find(a, lo, hi, lo)), len(a))
        self.assertLess(sum(y - x for x, y in st.find(layout.letters("Совсем другое предложение, которого в книге никогда не было"), lo, hi, lo)), 25)

    def test_layout_complete(self):
        L = store.read(D, "layout.json"); self.assertEqual(L["lost"], []); self.assertTrue(all(v["boxes"] for v in L["chunks"].values()))

    def test_tree(self):
        T = store.read(D, "tree.json")["nodes"]; by = {n["id"]: n for n in T}; C = {c["id"]: c for c in store.read(D, "chunks.jsonl")}
        self.assertEqual({x for n in T if n["kind"] == "heading" for x in n["chunks"]}, set(C), "каждый чанк прикреплён к разделу")
        for n in T:
            kids = [by[k] for k in n["children"] if by[k]["kind"] == "part"]
            if kids:
                self.assertEqual([x for k in kids for x in k["chunks"]], n["chunks"], "части вместе равны разделу")
                for a, b in zip(kids, kids[1:]):
                    x, y = C[a["chunks"][-1]], C[b["chunks"][0]]
                    self.assertFalse(x.get("object") and x.get("object") == y.get("object") and sum(len(C[i]["text"]) for i in a["chunks"]) < 2 * tree.PART, "таблица не разрезана между частями")
            self.assertTrue(n["parent"] is None or n["id"] in by[n["parent"]]["children"])


class Metrics(unittest.TestCase):
    def test_score(self):
        rel = {"a": 2, "b": 1, "c": 0}
        best = metrics.score(["a", "b", "x"], rel)
        self.assertEqual((best["recall5"], best["mrr"], best["covered"], round(best["ndcg10"], 6)), (1, 1, 1, 1))
        bad = metrics.score(["c", "x", "b"], rel)
        self.assertEqual((bad["recall5"], round(bad["mrr"], 3), bad["covered"]), (0.5, 0.333, 0)); self.assertLess(bad["ndcg10"], 0.2)
        self.assertIsNone(metrics.score(["a"], {"a": 0}))

    def test_bootstrap_by_case(self):
        same = [("анкета 1", {"m": 1.0})] * 50 + [("анкета 2", {"m": 0.0})] * 50
        r = metrics.boot(same, "m"); self.assertEqual((r["mean"], r["low"], r["high"]), (0.5, 0.0, 1.0), "100 вопросов из двух анкет — это две независимые точки")
        self.assertIsNone(metrics.boot(same[:50], "m")["low"], "по одной анкете интервал не считается")


if __name__ == "__main__":
    unittest.main()
