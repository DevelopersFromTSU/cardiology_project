"""Варианты поиска по базе — их сравнивают метрики, их же показывает страница «Поиск».

    dense          только векторы (Qdrant)
    dense_rerank   30 ближайших по векторам -> реранкер
    hybrid_rerank  векторы + совпадение слов (BM25) -> реранкер
    tree           выбор разделов по заголовкам и резюме (вектором), затем реранкер только внутри них
    tree_llm       то же, но разделы выбирает модель роли text по оглавлению с резюме"""
import _env  # noqa: F401
import json, math, re, threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import edits, llm, store, vectors

VARIANTS = {"dense": "Только векторы", "dense_rerank": "Векторы + реранкер", "hybrid_rerank": "Векторы + слова + реранкер",
            "tree": "По дереву разделов", "tree_llm": "По дереву, раздел выбирает модель"}
_c = {"sig": None}
_picks = {}                               # выбор разделов моделью: пока книги и модель те же, второй раз не спрашиваем
_lock = threading.RLock()
toks = lambda t: [w[:5] for w in re.findall(r"[а-яa-z0-9]+", t.lower().replace("ё", "е")) if len(w) > 2]      # срез слова до 5 букв вместо склонений


def corpus():
    """Все чанки и узлы дерева собранных книг; пересчитывается, когда меняется хотя бы одна книга."""
    with _lock:
        ds = {i: d for i, d in store._dirs().items() if (d / "final/quality.json").exists()}
        sig = tuple((i, (d / "final/chunks.jsonl").stat().st_mtime_ns, (d / "final/tree.json").stat().st_mtime_ns) for i, d in ds.items())
        if _c["sig"] == sig:
            return _c
        C, nodes = [], []
        for i, d in ds.items():
            name = store.nfc(d.name)
            C += [{**c, "book": i, "bookTitle": name, "key": f"{i}:{c['hash']}", "pid": vectors.point_id(name, c["id"])} for c in store.read(d, "chunks.jsonl")]
            T = store.read(d, "tree.json")["nodes"]; by = {n["id"]: n for n in T}
            for n in T:
                if not n["chunks"] or any(by[k]["kind"] == "part" for k in n["children"]):
                    continue                                                    # раздел с частями представлен своими частями
                p, m = [n["title"]], n
                while m["parent"]:
                    m = by[m["parent"]]; p.insert(0, m["title"])
                nodes.append({"book": i, "bookTitle": name, "id": n["id"], "path": " › ".join(p), "summary": n["summary"] or "", "chunks": n["chunks"]})
        docs = [toks(c.get("search_text", c["text"])) for c in C]; df = {}
        post = {}
        for k, d in enumerate(docs):
            tf = {}
            for w in d:
                tf[w] = tf.get(w, 0) + 1
            for w, x in tf.items():
                post.setdefault(w, []).append((k, x))
        _c.update(sig=sig, chunks=C, nodes=nodes, by_pid={c["pid"]: k for k, c in enumerate(C)}, at={(c["book"], c["id"]): k for k, c in enumerate(C)},
                  len=np.array([len(d) for d in docs] or [1]), post=post, nodeM=None)
        return _c


def _dense(c, q, n, books=None):
    from qdrant_client import models
    flt = None
    if books:
        names = sorted({x["bookTitle"] for x in c["chunks"] if x["book"] in books})
        flt = models.Filter(must=[models.FieldCondition(key="book_title", match=models.MatchAny(any=names))])
    try:
        got = vectors.client().query_points(vectors.COLLECTION, query=vectors.query_vec(q).tolist(), limit=n, query_filter=flt, with_payload=False).points
    except Exception as e:
        raise store.Bad(f"Qdrant не отвечает ({type(e).__name__}): запущен ли контейнер?", 503) from None
    return [(c["by_pid"][str(p.id)], float(p.score)) for p in got if str(p.id) in c["by_pid"]]


def _bm25(c, q, n, books=None, k1=1.4, b=0.75):
    N, avg = len(c["chunks"]), c["len"].mean(); s = np.zeros(N)
    for w in set(toks(q)):
        P = c["post"].get(w)
        if P:
            i = np.array([x for x, _ in P]); tf = np.array([y for _, y in P]); idf = math.log(1 + (N - len(P) + .5) / (len(P) + .5))
            s[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * c["len"][i] / avg))
    if books:
        s[[k for k, x in enumerate(c["chunks"]) if x["book"] not in books]] = 0
    return [int(k) for k in np.argsort(-s)[:n] if s[k] > 0]


def _rerank(c, q, idx, top, wait=False):
    if not idx:
        return []
    sc = vectors.rerank(q, [c["chunks"][k].get("search_text", c["chunks"][k]["text"]) for k in idx], wait=wait)
    return [(idx[k], float(sc[k])) for k in np.argsort(-sc)[:top]]


def _node_text(n):
    return n["path"] + ("\n" + n["summary"] if n["summary"] else "")


PICK = """Вопрос врача: {q}

Ниже оглавление клинических рекомендаций: номер, книга и раздел, коротко о содержании. Выбери до {k} разделов, в которых есть ответ на вопрос. Бери самые узкие подходящие разделы, лучший первым.

{toc}

Ответь только JSON: {{"sections": [номера]}}"""


def _near(c, q, books=None, n=60):
    """n ближайших разделов: всё оглавление десяти книг (около тысячи разделов с резюме) в запрос к модели не помещаем."""
    if c["nodeM"] is None:
        c["nodeM"] = vectors.Cache.get([_node_text(x) for x in c["nodes"]])
    pos = [j for j, x in enumerate(c["nodes"]) if not books or x["book"] in books]
    return [c["nodes"][pos[j]] for j in np.argsort(-(c["nodeM"][pos] @ vectors.query_vec(q)))[:n]]


def _tree(c, q, by_llm, books, k=6):
    if not by_llm:
        return _near(c, q, books, k)
    key = (c["sig"], llm.settings()["text"], tuple(books or ()), q)
    if key in _picks:
        return _picks[key]
    cand = _near(c, q, books)
    toc = "\n".join(f"{j}. [{n['bookTitle']}] {n['path']}" + (f" — {n['summary'][:300]}" if n["summary"] else "") for j, n in enumerate(cand, 1))
    got = llm.ask_json(PICK.format(q=q, k=k, toc=toc), role="text", max_tokens=300).get("sections", [])
    if len(_picks) > 5000:
        _picks.clear()
    _picks[key] = [cand[int(j) - 1] for j in dict.fromkeys(got) if str(j).isdigit() and 1 <= int(j) <= len(cand)][:k]
    return _picks[key]


def prefetch(qs, variants):
    """Метрики: разделы для всех вопросов модель выбирает параллельно, иначе расчёт в основном ждёт её ответов."""
    if "tree_llm" in variants and qs:
        c = corpus(); _tree(c, qs[0], False, None)                # матрицу разделов считаем один раз, до потоков
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(lambda q: _tree(c, q, True, None), qs))


def _inside(c, q, nodes, top, books=None, wait=False):
    """Реранкер по фрагментам выбранных разделов и пяти ближайшим из всей базы — запас на случай неверно выбранного раздела."""
    idx = list(dict.fromkeys(c["at"][n["book"], x] for n in nodes for x in n["chunks"] if (n["book"], x) in c["at"]))[:80]
    near = [k for k, _ in _dense(c, q, 5 if nodes else 30, books)]
    return _rerank(c, q, list(dict.fromkeys(idx + near)), top, wait)


def run(q, variant="dense_rerank", top=10, books=None):
    """-> [(чанк, оценка)], [выбранные разделы]"""
    if variant not in VARIANTS:
        raise store.Bad("неизвестный вариант поиска")
    c = corpus(); picked = []
    if variant == "dense":
        got = _dense(c, q, top, books)
    elif variant == "dense_rerank":
        got = _rerank(c, q, [k for k, _ in _dense(c, q, 30, books)], top)
    elif variant == "hybrid_rerank":
        r = {}
        for lst in ([k for k, _ in _dense(c, q, 30, books)], _bm25(c, q, 30, books)):
            for j, k in enumerate(lst):
                r[k] = r.get(k, 0) + 1 / (60 + j)
        got = _rerank(c, q, sorted(r, key=lambda k: -r[k])[:40], top)
    else:
        picked = _tree(c, q, variant == "tree_llm", books)
        got = _inside(c, q, picked, top, books)
    return [(c["chunks"][k], s) for k, s in got], [{"book": n["book"], "bookTitle": n["bookTitle"], "id": n["id"], "path": n["path"]} for n in picked]


def view(c, score=None):
    return {"key": c["key"], "id": c["id"], "book": c["book"], "bookTitle": c["bookTitle"], "path": c["path"], "page": c["page"], "type": c["type"], "object": c.get("object"), "part": c.get("part"),
            "parts": c.get("parts"), "text": c["text"], "needsReview": bool(c.get("needs_review")), "score": None if score is None else round(score, 3)}


# ---------------------------------------------------------------- для черновиков и чата сайта
# Разделы выбирает модель, включённая на сайте (backend/kb_search.py): данные пациента не уходят в другую модель.
WHOLE = 5000                              # таблица или схема до стольких знаков отдаётся целиком, длиннее — найденной частью
_TAIL = re.compile(r"( — часть \d+ из \d+)?; полный текст — объект \w+$", re.M)


def near_sections(qs, n=60):
    """Для каждого запроса — ближайшие разделы с резюме: из них модель выбирает нужные."""
    c = corpus()
    return [[{"key": f"{x['book']}:{x['id']}", "bookTitle": x["bookTitle"], "path": x["path"], "summary": x["summary"][:300]} for x in _near(c, q, None, n)] for q in qs]


def in_sections(q, keys, top):
    """Фрагменты из выбранных разделов; без выбранных разделов — по всей базе (30 ближайших и реранкер)."""
    c = corpus(); by = {f"{x['book']}:{x['id']}": x for x in c["nodes"]}
    return _for_llm([(c["chunks"][k], s) for k, s in _inside(c, q, [by[k] for k in keys if k in by], top, wait=True)])


def _for_llm(got):
    """Разрезанная таблица возвращается целой и один раз, служебные пометки о частях убираются."""
    out, seen = [], set()
    for c, s in got:
        v = view(c, s); m = _TAIL.search(c["text"])
        if m and (c.get("parts") or 1) > 1:
            if (c["book"], c["object"]) in seen:
                continue
            full = next((o["text"] for o in store.read(store.book_dir(c["book"]), "objects.jsonl") if o["id"] == c["object"]), "")
            if 0 < len(full) <= WHOLE:
                seen.add((c["book"], c["object"])); v["text"] = c["text"][:m.start()] + "\n" + full
            else:
                v["text"] = c["text"][:m.start()] + (m[1] or "") + c["text"][m.end():]
        elif m:
            v["text"] = c["text"][:m.start()] + c["text"][m.end():]
        out.append(v)
    return out
