"""Проверка нового поиска без моделей и без Qdrant: python -m unittest eval.test_search"""
import os
import threading
import unittest
from unittest import mock

os.environ.setdefault("BACKEND_FAKE_LLM", "1")
os.environ.setdefault("BACKEND_FAKE_RAG", "1")

import httpx  # noqa: E402

from backend import kb_search, llm, providers, rag  # noqa: E402
from backend.intents import Intent  # noqa: E402

NEAR = [{"key": f"b:N{i}", "bookTitle": "Книга", "path": f"Глава {i}", "summary": f"о разделе {i}"} for i in range(1, 61)]


def view(key, text, path="Глава 1 › 1.2 Подглава", score=2.0, review=False):
    return {"key": key, "text": text, "path": path, "page": 7, "score": score, "bookTitle": "Книга", "needsReview": review}


class Service:
    """Подмена сервиса базы знаний: запоминает запросы и отдаёт заготовленные фрагменты."""

    def __init__(self, found):
        self.found, self.calls = found, []

    def __call__(self, path, body):
        self.calls.append((path, body))
        return [NEAR for _ in body["queries"]] if path == "/sections" else [self.found for _ in body["items"]]


class Search(unittest.TestCase):
    def setUp(self):
        kb_search._picks.clear()

    def run_find(self, answers, queries=(("вопрос", 5),), found=(view("b:1", "т"),)):
        """answers: запрос -> ответ модели (строка) или исключение."""
        svc, asked = Service(list(found)), []

        def generate(prompt, system, temperature=0.2):
            asked.append(prompt)
            a = next(v for k, v in answers.items() if k in prompt)
            if isinstance(a, Exception):
                raise a
            return {"text": a}
        with mock.patch.object(kb_search, "_post", svc), mock.patch.object(kb_search, "FAKE_LLM", False), \
                mock.patch.object(kb_search, "RAG_SEARCH", "chapters"), mock.patch.object(llm, "generate", generate), \
                mock.patch.object(llm, "provider_info", lambda: {"model": "m"}):
            out = kb_search.find(list(queries))
        return out, svc, asked

    def sections(self, svc):
        return [i["sections"] for i in svc.calls[-1][1]["items"]]

    def test_model_picks_sections(self):
        out, svc, _ = self.run_find({"вопрос": '```json\n{"sections": [3, "1", 3, 99, 0]}\n```'}, found=[view("b:1", "т", review=True)])
        self.assertEqual(self.sections(svc), [["b:N3", "b:N1"]], "порядок модели, без повторов и несуществующих номеров")
        h = out[0][0]
        self.assertEqual((h["section"], h["page"], h["chunk_id"], h["needs_review"], h["score"]), ("1.2 Подглава", "7", "b:1", True, 88.1))

    def test_no_more_than_six(self):
        _, svc, _ = self.run_find({"вопрос": '{"sections": [1,2,3,4,5,6,7,8]}'})
        self.assertEqual(len(self.sections(svc)[0]), 6)

    def test_failed_choice_searches_everywhere(self):
        for bad in (RuntimeError("429"), "не знаю", '{"sections": []}'):
            kb_search._picks.clear()
            _, svc, _ = self.run_find({"один": bad, "два": '{"sections": [2]}'}, [("один", 5), ("два", 5)])
            self.assertEqual(self.sections(svc), [[], ["b:N2"]], "сбой на одном запросе не мешает другому")
            self.assertEqual(len(kb_search._picks), 1, "неудачный выбор не запоминается")

    def test_same_goal_is_asked_once(self):
        self.run_find({"вопрос": '{"sections": [5]}'})
        _, svc, asked = self.run_find({"вопрос": RuntimeError("не должны спрашивать")})
        self.assertEqual((asked, self.sections(svc)), ([], [["b:N5"]]))

    def test_draft_can_skip_the_choice(self):
        svc = Service([view("b:1", "Глава\n\nт")])
        for chapters, asked in ((False, ["/search/sections"]), (True, ["/sections", "/search/sections"])):
            svc.calls.clear()
            with mock.patch.object(kb_search, "_post", svc), mock.patch.object(rag, "FAKE_RAG", False), mock.patch.object(rag, "RAG_SEARCH", "chapters"), \
                    mock.patch.object(rag, "DRAFT_CHAPTERS", chapters):
                rag.search_intents([Intent("route", "Маршрут", "а")])
            self.assertEqual([p for p, _ in svc.calls], asked)

    def test_service_is_down(self):
        with mock.patch.object(kb_search, "_client", httpx.Client(base_url="http://127.0.0.1:9", timeout=2, trust_env=False)):
            with self.assertRaisesRegex(RuntimeError, "не запущен.*RAG_SEARCH=old"):
                kb_search._post("/sections", {"queries": ["x"]})

    def test_intents_quota_duplicates_and_risk_tables(self):
        same = "Глава › Раздел с одинаковым длинным путём\n\n"
        found = [view("b:1", same + "первый текст"), view("b:2", same + "второй текст"), view("c:9", "Другая книга\n\nпервый текст"),
                 view("b:3", "Приложение\n\nРисунок F015: SCORE2 (стр. 212)\n1 2 3"), view("b:4", "Приложение\n\nТаблица T021: ШКАЛА EUROSCORE II\n1")]
        with mock.patch.object(rag, "FAKE_RAG", False), mock.patch.object(rag, "RAG_SEARCH", "chapters"), mock.patch.object(rag, "CHUNKS_X", 2), \
                mock.patch.object(kb_search, "find", lambda q, chapters=None: [[kb_search._hit(v) for v in found] for _ in q]):
            got = rag.search_intents([Intent("route", "Маршрут", "а", quota=1), Intent("risk", "Риск", "б", quota=3)])
        self.assertEqual([(c["chunkId"], c["intent"], c["rank"]) for c in got], [("b:1", "route", 1), ("b:2", "route", 2), ("b:4", "risk", 3)],
                         "квота удвоена; повтор из другой книги, SCORE и уже взятые фрагменты отброшены; соседи по разделу — нет")

    def test_one_section_does_not_fill_the_goal(self):
        hits = [{"book": "А", "section": s, "n": n} for n, s in enumerate("ххххух")] + [{"book": "Б", "section": "х", "n": 6}]
        self.assertEqual([h["n"] for h in rag._spread(hits)], [0, 1, 4, 6, 2, 3, 5], "по два из раздела, лишние — в конец, не выбрасываются")

    def test_calls_from_threads_reach_caller(self):
        with llm.capture() as calls:
            done = llm.together("sections", [lambda i=i: llm.generate(f"п{i}", "с")["text"] for i in range(3)] + [lambda: 1 / 0])
        self.assertEqual((len(calls), {c["step"] for c in calls}, type(done[3][1])), (3, {"sections"}, ZeroDivisionError))

    def test_model_choice_never_flickers(self):
        """Параллельные вызовы: выбранная на сайте модель не должна даже на миг подменяться моделью из .env — это другой адресат данных."""
        env = {"LLM_PROVIDER": "local"}
        with mock.patch.dict(os.environ, {"LLM_PROVIDER": "yandex"}), mock.patch.object(providers, "FAKE_LLM", False), \
                mock.patch.object(providers, "active", lambda: ({"id": "x"}, "m")), mock.patch.object(providers, "env_for", lambda p, m: dict(env)), \
                mock.patch.object(providers, "_reset_clients", lambda: None):
            providers.apply_active()
            stop, seen = threading.Event(), set()

            def watch():
                while not stop.is_set():
                    seen.add(os.environ.get("LLM_PROVIDER"))
            w = threading.Thread(target=watch)
            w.start()
            for _ in range(3000):
                providers.apply_active()
            stop.set()
            w.join()
        self.assertEqual(seen, {"local"})


if __name__ == "__main__":
    unittest.main()
