"""Правки: меняют чанк, полный текст раздела и точку в Qdrant; переживают пересборку; отменяются без следа; защищены от затирания.
    python tests/kb/test_edits.py"""
import json, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from base import D, I, cleanup, points, store, texts, vectors
import edits

tearDownModule = cleanup


def setUpModule():
    global BASE
    store.rebuild(D); BASE = texts()


def chunk(pred):
    return next(c for c in store.read(D, "chunks.jsonl") if pred(c))


class Edits(unittest.TestCase):
    def tearDown(self):
        edits.save(D, edits.EMPTY | {k: {} for k in edits.EMPTY}); store.rebuild(D)
        self.assertEqual(texts(), BASE, "после снятия правок книга должна стать прежней")

    def test_text(self):
        c = chunk(lambda c: c["type"] == "text" and len(c["text"]) > 500 and c["page"] > 20)
        body = c["text"].partition("\n\n")[2]; new = body.replace(body.split()[3], "ПРОВЕРКА17", 1)
        r = store.edit_chunk(I, c["id"], "Тест", text=new, seen=c["text"])
        self.assertTrue(r["synced"], r); self.assertEqual(r["updated"], 1, "в Qdrant меняется одна точка")
        self.assertIn("ПРОВЕРКА17", points()[c["id"]]["text"])
        self.assertTrue(any("ПРОВЕРКА17" in s["text"] for s in store.read(D, "sections.jsonl")), "правка есть и в полном тексте раздела")
        store.rebuild(D); self.assertIn("ПРОВЕРКА17", chunk(lambda x: x["id"] == c["id"])["text"], "правка пережила пересборку")
        with self.assertRaises(store.Bad) as e:
            store.edit_chunk(I, c["id"], "Второй", text="x", seen=c["text"])
        self.assertEqual(e.exception.code, 409)
        h = store.history(I)[0]
        self.assertEqual((h["author"], h["action"]), ("Тест", "правка текста"))
        store.undo(I, h["id"], "Тест"); self.assertEqual(texts(), BASE)
        with self.assertRaises(store.Bad):
            store.undo(I, h["id"], "Тест")
        self.assertNotIn("ПРОВЕРКА17", points()[c["id"]]["text"])

    def test_box_keeps_text(self):
        """Рамка на тексте страницы: слова из-под неё есть в таблице; если рамку растянули после правки ячеек — предупреждение, а не тихая потеря."""
        c = chunk(lambda c: c["type"] == "text" and c["page"] == c.get("page_end", c["page"]) and c["page"] > 25 and len(c["text"]) > 700)
        bs = [b for b in store.page(I, c["page"])["chunks"] if b["id"] == c["id"]][0]["boxes"]
        lay = lambda a: [min(b[0] for b in a) - 1, min(b[1] for b in a) - 1, max(b[2] for b in a) + 1, max(b[3] for b in a) + 1]
        o = store.add_object(I, "Тест", "table", c["page"], lay(bs[:3]))["object"]
        codes = lambda: {x["code"] for q in store.read(D, "quality.json")["chunks"].values() for x in q["reasons"]}
        self.assertNotIn("box_text", codes())
        o = store.edit_object(I, o["id"], "Тест", o["version"], bbox=lay(bs[:5]))["object"]
        self.assertNotIn("box_text", codes(), "ячейки не правили: текст прочитан по новой рамке")
        o = store.edit_object(I, o["id"], "Тест", o["version"], rows=[["Показатель", "Значение"], ["а", "б"]])["object"]
        self.assertIn("box_text", codes(), "слова из-под рамки пропали, система это видит")
        store.edit_object(I, o["id"], "Тест", o["version"], delete=True); self.assertEqual(texts(), BASE)

    def test_edit_while_training(self):
        """Обучение занимает видеокарту на часы: правки не ждут его, а поиск с реранкером отвечает понятной ошибкой."""
        c = chunk(lambda c: c["type"] == "text" and c["page"] > 25)
        with vectors.exclusive("обучение"):
            r = store.edit_chunk(I, c["id"], "Тест", text=c["text"].partition("\n\n")[2] + " ПРАВКА55")
            self.assertTrue(r["synced"], r); self.assertIn("ПРАВКА55", points()[c["id"]]["text"])
            self.assertEqual(vectors._m["emb"][2], "cpu")
            with self.assertRaisesRegex(RuntimeError, "видеокарта занята"):
                vectors.rerank("вопрос", ["текст"])
        self.assertNotIn("emb", vectors._m, "после обучения модель снова загрузится на видеокарту")

    def test_delete(self):
        c = chunk(lambda c: c["type"] == "text" and c["page"] > 30)
        store.edit_chunk(I, c["id"], "Тест", delete=True)
        self.assertNotIn(c["id"], points()); self.assertEqual(len(texts()), len(BASE) - 1)

    def test_author_required(self):
        c = chunk(lambda c: c["type"] == "text")
        with self.assertRaises(store.Bad):
            store.edit_chunk(I, c["id"], "  ", text="что-то")
        self.assertEqual(edits.load(D)["chunks"], {})

    def test_table(self):
        o = store.obj(I, chunk(lambda c: c["type"] == "table" and c["parts"] > 1)["object"])
        rows = [list(r) for r in o["rows"]]; rows[1][0] = "ЯЧЕЙКА42"
        r = store.edit_object(I, o["id"], "Тест", o["version"], rows=rows, title="Новое название")
        self.assertTrue(r["object"]["edited"]); self.assertTrue(any("ЯЧЕЙКА42" in t for t in texts()))
        ts = [p["text"] for p in points().values() if p.get("object") == o["id"]]
        self.assertTrue(all("Новое название" in t for t in ts), "название меняется во всех частях таблицы")

    def test_remove_region_returns_text(self):
        o = store.obj(I, chunk(lambda c: c["type"] == "table" and c["parts"] > 1)["object"])
        store.edit_object(I, o["id"], "Тест", delete=True)
        self.assertFalse(any(c.get("object") == o["id"] for c in store.read(D, "chunks.jsonl")))
        cell = max((x for r in o["rows"] for x in r), key=len).split()[:4]
        self.assertTrue(any(all(w in t for w in cell) for t in texts()), "текст таблицы вернулся обычным текстом")
        store.undo(I, store.history(I)[0]["id"], "Тест"); self.assertEqual(texts(), BASE)

    def test_new_region(self):
        L = store.read(D, "layout.json"); n = next(p for p in range(20, 45) if len([1 for v in L["chunks"].values() for b in v["boxes"] if b[0] == p]) > 20 and not any(b[0] == p for v in L["objects"].values() for b in v))
        bs = sorted((b for v in L["chunks"].values() for b in v["boxes"] if b[0] == n), key=lambda b: b[2])[5:9]
        box = [min(b[1] for b in bs), bs[0][2], max(b[3] for b in bs), bs[-1][4]]
        for typ in ("table", "figure"):
            r = store.add_object(I, "Тест", typ, n, box, "Моя область")
            oid = r["object"]["id"]
            self.assertTrue(any(c.get("object") == oid for c in store.read(D, "chunks.jsonl")))
            store.undo(I, store.history(I)[0]["id"], "Тест"); self.assertEqual(texts(), BASE)
        self.assertTrue(store.history(I)[0]["action"].startswith("отмена"))

    def test_bad_region(self):
        for box in ([0, 0, 3, 3], ["a", 1, 2, 3], [1, 2]):
            with self.assertRaises(store.Bad):
                store.add_object(I, "Тест", "table", 30, box)
        with self.assertRaises(store.Bad):
            store.add_object(I, "Тест", "table", 9999, [0, 0, 100, 100])

    def test_review(self):
        c = chunk(lambda c: c.get("needs_review"))
        self.assertTrue(points()[c["id"]]["needs_review"]); self.assertTrue(points()[c["id"]]["review_reasons"])
        store.review_chunk(I, c["id"], "Тест", "ok")
        self.assertFalse(points()[c["id"]]["needs_review"]); store.rebuild(D)
        self.assertFalse(store.chunk(I, c["id"])["needsReview"], "отметка держится после пересборки")
        store.review_chunk(I, c["id"], "Тест", "bad", "ошибка"); self.assertTrue(points()[c["id"]]["needs_review"])
        self.assertIn(c["id"], points(), "неверный чанк остаётся в поиске")

    def test_failed_build_rolls_back(self):
        c = chunk(lambda c: c["type"] == "text" and c["page"] > 20); real = store.rebuild
        store.rebuild = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("сбой"))
        try:
            with self.assertRaises(RuntimeError):
                store.edit_chunk(I, c["id"], "Тест", text="другой текст")
        finally:
            store.rebuild = real
        self.assertEqual(edits.load(D)["chunks"], {})


if __name__ == "__main__":
    unittest.main()
