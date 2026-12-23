"""Общее для отчёта по пациенту: вопросы анкеты, разбор сценариев (.docx → текст), поиск по чанкам (USER-bge-m3 + реранкер)."""
import json, os, re, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "kb"))
import _env  # noqa: F401,E402  (пути к модулям и .env.kb)
WORKDIR = ROOT / "work" / "report"
WORKDIR.mkdir(parents=True, exist_ok=True)

# вопросы анкеты (кратко, из Cardio/frontend/src/survey/questions.ts)
QUESTIONS = [
    "Паспортные данные: ФИО, возраст, рост, вес",
    "Боли в груди: давящие/жгучие боли за грудиной (да/нет); если да — характер, провокация, длительность, чем снимается",
    "Одышка при ходьбе или лёжа, отёки ног к вечеру (да/нет/иногда); если да — подробнее",
    "Приступы внезапного/неритмичного сердцебиения, «замирание», «кувыркание» сердца (да/нет)",
    "Внезапная слабость, потемнение в глазах, сильное головокружение, потеря сознания (да/нет)",
    "Привычное «рабочее» артериальное давление",
    "Максимальное когда-либо зафиксированное давление",
    "Пульс в покое",
    "Темп ходьбы на улице (медленный/умеренный/быстрый)",
    "Подсаливание еды (да/нет/иногда)",
    "Курение (да/бросил/никогда); стаж, количество сигарет",
    "Алкоголь (да/нет); что, как часто, сколько",
    "Семейный анамнез: ранние инфаркты, инсульты, гипертония у кровных родственников",
    "Аллергия на лекарства или продукты; на что и как проявляется",
    "Постоянный приём лекарств и добавок; названия и дозы",
    "Официально диагностированные заболевания: гипертония, ИБС, инфаркт, инсульт, сахарный диабет",
    "Операции на сердце или сосудах (стенты, кардиостимулятор, шунтирование)",
]
BOOKS = {  # папка в work/pipeline -> короткое имя
    "Артериальная гипертония 2024 РКО": "Артериальная гипертония",
    "Брадиаритмии и нарушения проводимости 2025 РКО": "Брадиаритмии и нарушения проводимости",
    "Желудочковые аритмии РКО 2025": "Желудочковые аритмии",
    "Инфаркт миокарда без подъема сегмента ST РКО 2024": "ИМ без подъёма сегмента ST",
    "Инфаркт миокарда с подъемом сегмента ST РКО 2024": "ИМ с подъёмом сегмента ST",
    "Ишемическая болезнь сердца 2024 РКО": "Ишемическая болезнь сердца",
    "Наджелудочковые тахикардии 2025 РКО": "Наджелудочковые тахикардии",
    "Нарушения липидного обмена 2023 РКО": "Нарушения липидного обмена",
    "Фибрилляция предсердий РКО 2025": "Фибрилляция предсердий",
    "Хроническая сердечная недостаточность 2024 РКО": "Хроническая сердечная недостаточность",
}
MAXLEN = 1024        # токенов на вход эмбеддера и реранкера: самый длинный чанк ~770, при 512 хвосты таблиц и схем не учитывались
HEADS = ["Общая информация", "Жалобы", "Анамнез заболевания", "Анамнез жизни", "Объективное обследование", "Предварительный диагноз",
         "Назначение лабораторных исследований", "Назначение инструментальных исследований", "Назначение лабораторных и инструментальных исследований",
         "Оценка данных лабораторных исследований", "Оценка данных инструментальных исследований", "Оценка данных исследований",
         "Клинический диагноз", "Лечение", "Диспансеризация", "Дополнительная информация"]
BLOCKS = {"Предварительный диагноз": "dx", "Назначение лабораторных исследований": "exam", "Назначение инструментальных исследований": "exam",
          "Назначение лабораторных и инструментальных исследований": "exam", "Клинический диагноз": "final", "Лечение": "treat", "Диспансеризация": "follow"}


import unicodedata as _u
_H = {_u.normalize('NFC', h) for h in HEADS}
_SHORT = {_u.normalize('NFC', k): v for k, v in BOOKS.items()}      # книга, которой нет в BOOKS, называется по своей папке
BLOCKS = {_u.normalize('NFC', k): v for k, v in BLOCKS.items()}


def parse_scenario(path):
    """.docx сценария → {'patient': текст данных пациента (без целей/источника), 'truth': {блок: [верные варианты]}}"""
    x = zipfile.ZipFile(path).read("word/document.xml").decode("utf-8")
    t = re.sub(r"</w:p>", "\n", x); t = re.sub(r"<[^>]+>", "", t)
    t = t.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"')
    import unicodedata
    t = unicodedata.normalize("NFC", t)
    lines = [l.strip() for l in t.split("\n")]
    secs, cur = {}, None
    for l in lines:
        if l in _H:
            cur = l; secs.setdefault(cur, []); continue
        if cur and l and l not in ("Раздел", "Содержание", "⁂"):
            secs[cur].append(l)
    pat = []
    for h in [_u.normalize("NFC", x) for x in ("Общая информация", "Жалобы", "Анамнез заболевания", "Анамнез жизни", "Объективное обследование")]:
        body = [l for l in secs.get(h, []) if not re.match(r"^(Цели?|Источник)\s*:", l)]
        if body: pat.append(f"{h}:\n" + "\n".join(body))
    truth = {}
    for h, k in BLOCKS.items():
        L = secs.get(h, []); out = []; mode = None
        for i, l in enumerate(L):
            if re.match(r"^(Верн|Правильн)[а-яё ]*:?\s*$", l, re.I): mode = "good"; continue
            if re.match(r"^(Неверн|Неправильн)[а-яё ]*:?\s*$", l, re.I): mode = "bad"; continue
            if mode == "good" and re.match(r"^[-•–]\s*", l):
                out.append(re.sub(r"\s*Источник:.*?(Комментарий:|$)", " ", re.sub(r"^[-•–]\s*", "", l)).strip()); continue
            if re.match(r"^\d+\.\s*\(Верно\)", l):
                expl = L[i + 1] if i + 1 < len(L) and not re.match(r"^\d+\.\s*\((Верно|Неверно)\)", L[i + 1]) else ""
                out.append((re.sub(r"^\d+\.\s*\(Верно\)\s*", "", l) + " " + expl).strip())
        truth.setdefault(k, []).extend(out)
    return {"patient": "\n\n".join(pat), "truth": truth, "eval_data": "\n".join([])}


def scenarios():
    d = WORKDIR / "scenarios"       # .docx сценариев; в git не попадают
    if not d.is_dir():
        sys.exit(f"нет папки со сценариями: {d}")
    out = []
    for f in sorted(os.listdir(d)):
        if f.endswith(".docx"):
            import unicodedata
            topic, name = unicodedata.normalize("NFC", f[:-5]).split("__", 1)
            out.append({"topic": topic.strip(), "name": name, "path": str(d / f)})
    return out


class Index:
    """Чанки всех собранных книг; векторы USER-bge-m3 по search_text (кэш по тексту, scripts/kb/vectors.py); реранкер bge-reranker-v2-m3."""
    def __init__(self):
        import numpy as np, vectors
        self.np, self.v, self.chunks = np, vectors, []
        for d in sorted((ROOT / "work" / "pipeline").iterdir()):
            f = d / "final" / "chunks.jsonl"
            if f.exists():
                full = _u.normalize("NFC", d.name)
                self.chunks += [{**json.loads(l), "book": _SHORT.get(full, full)} for l in open(f, encoding="utf-8")]
        self.texts = [c.get("search_text", c["text"]) for c in self.chunks]
        self.M = vectors.Cache.get(self.texts)
        self.book_idx = {}
        for i, c in enumerate(self.chunks):
            self.book_idx.setdefault(c["book"], []).append(i)

    def _enc(self, tx):
        return self.v.encode(tx)

    def search(self, query, books=None, n_dense=30, top=6):
        np = self.np
        cand = [i for b in (books or self.book_idx) for i in self.book_idx[b]]
        top_i = [cand[i] for i in np.argsort(-(self.M[cand] @ self._enc([query])[0]))[:n_dense]]
        return [self.chunks[top_i[i]] for i in np.argsort(-self.v.rerank(query, [self.texts[j] for j in top_i]))[:top]]


TRUTH_PROMPT = """Ниже клинический сценарий с вариантами ответов. В нём отмечено, какие варианты верные (слова «Верно», «Правильные», «Верные» и т.п.), остальные неверные.
Выпиши ТОЛЬКО верные ответы эксперта по блокам, коротко (до 200 знаков каждый, без ссылок на источники и разделы):
dx — предварительный диагноз; exam — назначение лабораторных и инструментальных исследований; final — клинический диагноз (окончательная формулировка);
treat — лечение; follow — диспансеризация / наблюдение.
Верни JSON: {"dx":["…"],"exam":["…"],"final":["…"],"treat":["…"],"follow":["…"]}. Если блока в документе нет — пустой список.

СЦЕНАРИЙ:
"""


def truth_llm(path, cache=WORKDIR / "truth_cache.json"):
    """Эталон сценария (верные ответы по 5 блокам): форматы сценариев разные, поэтому извлекает модель; результат кэшируется."""
    import gemini
    c = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    if path not in c:
        x = zipfile.ZipFile(path).read("word/document.xml").decode("utf-8")
        t = re.sub(r"</w:p>", "\n", x); t = re.sub(r"<[^>]+>", "", t)
        t = t.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
        for _ in range(3):
            try:
                r = gemini.ask(TRUTH_PROMPT + t[:30000], max_tokens=3000, json_mode=True)
                c[path] = r if isinstance(r, dict) else json.loads(r); break
            except Exception:
                import time; time.sleep(3)
        else:
            c[path] = {}
        cache.write_text(json.dumps(c, ensure_ascii=False), encoding="utf-8")
    return c[path]
