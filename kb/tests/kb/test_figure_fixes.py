"""Ручные правки описаний рисунков (assemble_book.apply_fixes): когда описание считается исправленным человеком.

Исправленное (fixed) описание не получает сомнений разбора в quality.json, поэтому fixed ставится, только если легли все
правки текста. Правка одного названия и правки, написанные для прежнего описания (Gemini), сомнения кода не глушат."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/pipeline"))
from assemble_book import apply_fixes  # noqa: E402
from quality import object_reasons  # noqa: E402


def fig(text, doubts=()):
    return {"id": "F001", "type": "figure", "file": "figures/p089_01.png", "kind": "flowchart", "title": "", "caption": "",
            "text": text, "pages": [89], "by": "cv", "doubts": list(doubts), "blocks": []}


EDGE = {"kind": "edge", "src": "А", "dst": "Б", "text": "наконечника не видно, направление по расположению"}


def run(o, fixes):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "figure_fixes.json"
        p.write_text(json.dumps({"p089_01.png": fixes}, ensure_ascii=False), encoding="utf-8")
        apply_fixes({"F001": o}, p)
    return o


class Fixes(unittest.TestCase):
    def test_title_only_keeps_doubts(self):
        o = run(fig("Диагноз подтверждён?\n  -> Лечение", [EDGE]), [["__title__", "Приложение Б1. Алгоритм"]])
        self.assertEqual(o["title"], "Приложение Б1. Алгоритм")
        self.assertFalse(o.get("fixed"))
        codes = {r["code"] for r in object_reasons(o, "")}
        self.assertIn("edge_doubt", codes)
        self.assertIn("unchecked", codes)

    def test_partial_fixes_keep_doubts(self):
        o = run(fig("Диагноз подтверждён?\n  -> Лечение", [EDGE]), [["__title__", "Алгоритм"], ["Диагноз подтверждён?\n  -> Лечение", "Диагноз подтверждён? -> Лечение"], ["нет такой строки", "x"]])
        self.assertEqual(o["text"], "Диагноз подтверждён? -> Лечение")
        self.assertFalse(o.get("fixed"))
        self.assertIn("edge_doubt", {r["code"] for r in object_reasons(o, "")})

    def test_all_fixes_applied(self):
        o = run(fig("Диагноз подтверждён?\n  -> Лечение", [EDGE]), [["__title__", "Алгоритм"], ["Диагноз подтверждён?\n  -> Лечение", "Диагноз подтверждён? -> Лечение"]])
        self.assertTrue(o["fixed"])
        self.assertEqual({r["code"] for r in object_reasons(o, "")}, set())

    def test_already_applied_counts(self):
        o = run(fig("Диагноз подтверждён? -> Лечение", [EDGE]), [["Диагноз подтверждён?\n  -> Лечение", "Диагноз подтверждён? -> Лечение"]])
        self.assertTrue(o["fixed"])


if __name__ == "__main__":
    unittest.main()
