"""Метрики поиска: recall@5/10, nDCG@10, MRR, покрытие целей. Интервалы — кластерный бутстреп по анкетам, сравнение вариантов — парное.

Золотой набор — work/kb/golden.json:
    queries    [{id, case, goal, query}]            case — анкета (вопросы одной анкеты зависимы, поэтому перевыборка идёт по анкетам)
    judgments  {вопрос: {ключ чанка: {rel: 0|1|2, by: human|llm, author, at, llm, book, page, text}}}
Кандидаты на разметку — top-10 всех вариантов поиска вместе. Оценка модели — только предложение: в метрики идут оценки человека,
а с флагом drafts — и предложения. Золотой набор нигде не попадает в промпты поиска и черновика."""
import _env  # noqa: F401
import json, random, re, threading, uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

import edits, llm, search, store
from _env import KB
from store import Bad

F, RUNS = KB / "golden.json", KB / "metric_runs"
LOCK = threading.RLock()


def load():
    return json.loads(F.read_text(encoding="utf-8")) if F.exists() else {"queries": [], "judgments": {}, "pool": {}}


def _save(G):
    edits.write_json(F, G)


def add(items, author):
    with LOCK:
        G = load(); have = {(q["case"], q["query"]) for q in G["queries"]}; n = 0
        for x in items:
            query = " ".join(str(x.get("query") or "").split())[:1000]; case = " ".join(str(x.get("case") or "").split())[:80] or "без анкеты"
            if len(query) < 5 or (case, query) in have:
                continue
            G["queries"].append({"id": uuid.uuid4().hex[:8], "case": case, "goal": " ".join(str(x.get("goal") or "").split())[:120], "query": query, "author": author, "at": store.now()})
            have.add((case, query)); n += 1
        _save(G)
    return {"added": n}


def remove(qid):
    with LOCK:
        G = load(); G["queries"] = [q for q in G["queries"] if q["id"] != qid]; G["judgments"].pop(qid, None); G["pool"].pop(qid, None); _save(G)
    return {"ok": True}


def _words(t):
    return set(search.toks(t))


def _resolve(judged):
    """Оценки -> ключи нынешних чанков. Чанк исправили или книгу нарезали иначе — ищем в той же книге кусок с тем же текстом."""
    c = search.corpus(); keys = {x["key"]: x for x in c["chunks"]}; out = {}
    for k, j in judged.items():
        if k in keys:
            out[k] = j; continue
        w = _words(j["text"]); best = (0, None)
        for x in c["chunks"]:
            if x["book"] == j["book"] and abs(x["page"] - j["page"]) <= 1:
                v = _words(x["text"]); s = len(w & v) / max(1, len(w | v)); best = max(best, (s, x["key"]))
        if best[0] >= 0.6:
            out.setdefault(best[1], j)
    return out


def listing():
    G = load(); out = []
    for q in G["queries"]:
        J = G["judgments"].get(q["id"], {}); P = G["pool"].get(q["id"], [])
        human = sum(j["by"] == "human" for j in J.values())
        out.append({**q, "pool": len(P), "judged": human, "suggested": sum(j.get("llm") is not None for j in J.values()), "disputed": sum(_disputed(j) for j in J.values()),
                    "relevant": sum(j["by"] == "human" and j["rel"] > 0 for j in J.values())})
    return out


def _disputed(j):
    """Спорные — их врач смотрит первыми: модель поставила 1 либо разошлась с человеком."""
    return j.get("llm") is not None and (j["llm"] == 1 and j["by"] != "human" or j["by"] == "human" and j["llm"] != j["rel"])


def build_pool(ctx, variants):
    with LOCK:
        qs = load()["queries"]
    search.prefetch([q["query"] for q in qs], variants)
    for n, q in enumerate(qs, 1):
        got = {}
        for v in variants:
            for c, _ in search.run(q["query"], v, 10)[0]:
                got[c["key"]] = 1
        with LOCK:
            G = load(); old = G["pool"].get(q["id"], [])
            G["pool"][q["id"]] = list(dict.fromkeys(old + sorted(got))); _save(G)      # порядок по ключу: разметчик не видит, какой вариант нашёл
        ctx.progress(n, len(qs))
    ctx.log(f"вопросов {len(qs)}, вариантов поиска {len(variants)}")
    return {"queries": len(qs)}


def question(qid):
    G = load(); q = next((q for q in G["queries"] if q["id"] == qid), None)
    if not q:
        raise Bad("вопрос не найден", 404)
    keys = {x["key"]: x for x in search.corpus()["chunks"]}; J = _resolve(G["judgments"].get(qid, {})); out = []
    for k in list(dict.fromkeys(G["pool"].get(qid, []) + list(J))):
        if k in keys:
            j = J.get(k)
            out.append({**search.view(keys[k]), "rel": j["rel"] if j and j["by"] == "human" else None, "llm": j.get("llm") if j else None, "why": j.get("why") if j else None,
                        "author": j.get("author") if j else None, "disputed": bool(j and _disputed(j))})
    return {**q, "items": out}


def _put(G, qid, key, **kw):
    x = next((x for x in search.corpus()["chunks"] if x["key"] == key), None)
    if not x:
        raise Bad("фрагмент не найден: книгу могли изменить", 404)
    old = G["judgments"].setdefault(qid, {}).get(key, {})
    G["judgments"][qid][key] = {"rel": 0, "by": "llm", "llm": None, **old, **kw, "at": store.now(), "book": x["book"], "page": x["page"], "text": x["text"][:1500]}


def judge(qid, key, rel, author):
    if rel not in (0, 1, 2, None):
        raise Bad("оценка — 0, 1 или 2")
    if not (author or "").strip():
        raise Bad("укажите имя: оно пишется рядом с оценкой")
    with LOCK:
        G = load()
        if not any(q["id"] == qid for q in G["queries"]):
            raise Bad("вопрос не найден", 404)
        if rel is None:
            j = G["judgments"].get(qid, {}).get(key)
            if j:
                j["by"] = "llm"
                if j.get("llm") is None:
                    del G["judgments"][qid][key]
        else:
            _put(G, qid, key, rel=rel, by="human", author=author.strip()[:60])
        _save(G)
    return {"ok": True}


JUDGE = """Оцени, насколько каждый фрагмент клинических рекомендаций отвечает на запрос.
2 — прямо отвечает: по нему врач может принять решение; 1 — по теме, но ответа нет или он частичный; 0 — не по запросу.
Запрос: {q}

{items}

Ответь только JSON: {{"scores": [{{"n": 1, "score": 0, "why": "до 12 слов"}}, ...]}} — по одному элементу на каждый фрагмент."""


def suggest(ctx):
    with LOCK:
        G = load()
    todo = [(q, [k for k in G["pool"].get(q["id"], []) if G["judgments"].get(q["id"], {}).get(k, {}).get("llm") is None]) for q in G["queries"]]
    keys = {x["key"]: x for x in search.corpus()["chunks"]}
    todo = [(q, ks[a:a + 8]) for q, ks in ((q, [k for k in ks if k in keys]) for q, ks in todo) for a in range(0, len(ks), 8)]
    ctx.log(f"модель {llm.settings()['text']}, вопросов {len({q['id'] for q, _ in todo})}, запросов {len(todo)}")

    def ask(x):
        q, part = x
        return x, llm.ask_json(JUDGE.format(q=q["query"], items="\n\n".join(f"[{i}] {keys[k]['bookTitle']} › {keys[k]['path']}\n{keys[k]['text'][:1800]}" for i, k in enumerate(part, 1))), role="text", max_tokens=1500)
    bad = 0; ex = ThreadPoolExecutor(6)
    try:
        for n, f in enumerate(as_completed([ex.submit(ask, x) for x in todo]), 1):      # каждый ответ сохраняем сразу: остановка не теряет сделанного
            (q, part), r = f.result()
            with LOCK:
                G = load()
                for s in r.get("scores", []):
                    if str(s.get("n", "")).isdigit() and 1 <= int(s["n"]) <= len(part) and s.get("score") in (0, 1, 2):
                        k = part[int(s["n"]) - 1]; old = G["judgments"].get(q["id"], {}).get(k)
                        _put(G, q["id"], k, llm=s["score"], why=str(s.get("why") or "")[:200], **({} if old and old["by"] == "human" else {"rel": s["score"], "by": "llm"}))
                    else:
                        bad += 1
                _save(G)
            ctx.progress(n, len(todo))
    finally:
        ex.shutdown(cancel_futures=True)
    return {"requests": len(todo), "skipped": bad}


# ---------------------------------------------------------------- расчёт
def score(ranked, rel):
    """ranked — ключи в порядке выдачи, rel — {ключ: 0|1|2}. Релевантным считается 1 и 2; покрытие цели — оценка 2 в первой пятёрке."""
    import math
    good = {k for k, v in rel.items() if v > 0}
    if not good:
        return None
    dcg = sum((2 ** rel.get(k, 0) - 1) / math.log2(i + 2) for i, k in enumerate(ranked[:10]))
    best = sum((2 ** v - 1) / math.log2(i + 2) for i, v in enumerate(sorted(rel.values(), reverse=True)[:10]))
    return {"recall5": len(good & set(ranked[:5])) / len(good), "recall10": len(good & set(ranked[:10])) / len(good), "ndcg10": dcg / best,
            "mrr": next((1 / (i + 1) for i, k in enumerate(ranked) if k in good), 0.0), "covered": float(any(rel.get(k) == 2 for k in ranked[:5])),
            "unjudged": sum(k not in rel for k in ranked[:10]) / max(1, len(ranked[:10]))}


NAMES = ("recall5", "recall10", "ndcg10", "mrr", "covered")


def boot(rows, name, B=2000, seed=1):
    """rows: [(анкета, {метрика: значение})] -> среднее и 95% интервал. Перевыбираются анкеты целиком."""
    by = {}
    for case, m in rows:
        by.setdefault(case, []).append(m[name])
    val = [x for v in by.values() for x in v]; mean = sum(val) / len(val)
    if len(by) < 2:
        return {"mean": round(mean, 3), "low": None, "high": None}
    rnd, cs, out = random.Random(seed), list(by.values()), []
    for _ in range(B):
        s = [x for v in rnd.choices(cs, k=len(cs)) for x in v]; out.append(sum(s) / len(s))
    out.sort()
    return {"mean": round(mean, 3), "low": round(out[int(0.025 * B)], 3), "high": round(out[int(0.975 * B) - 1], 3)}


def evaluate(ctx, variants, drafts=False):
    G = load(); per = {v: {} for v in variants}; used = 0
    qs = []
    for q in G["queries"]:
        rel = {k: j["rel"] for k, j in _resolve(G["judgments"].get(q["id"], {})).items() if j["by"] == "human" or drafts}
        if any(rel.values()):
            qs.append((q, rel))
    if not qs:
        raise RuntimeError("нет размеченных вопросов: поставьте оценки хотя бы одному фрагменту")
    search.prefetch([q["query"] for q, _ in qs], variants)
    for n, (q, rel) in enumerate(qs, 1):
        for v in variants:
            per[v][q["id"]] = {**score([c["key"] for c, _ in search.run(q["query"], v, 10)[0]], rel), "case": q["case"]}
        used += 1; ctx.progress(n, len(qs))
    res = {"id": uuid.uuid4().hex[:8], "at": store.now(), "questions": used, "skipped": len(G["queries"]) - used, "cases": len({q["case"] for q, _ in qs}), "drafts": drafts, "variants": {}, "diff": []}
    for v in variants:
        rows = [(m["case"], m) for m in per[v].values()]
        res["variants"][v] = {"title": search.VARIANTS[v], **{k: boot(rows, k) for k in NAMES}, "unjudged": round(sum(m["unjudged"] for _, m in rows) / len(rows), 3)}
    for a in variants[1:]:                                       # парно: те же вопросы, разность с первым вариантом
        rows = [(m["case"], {k: m[k] - per[variants[0]][i][k] for k in NAMES}) for i, m in per[a].items()]
        res["diff"].append({"a": a, "b": variants[0], **{k: boot(rows, k) for k in NAMES}})
    res["worst"] = [{"id": q["id"], "query": q["query"], "ndcg10": round(per[variants[0]][q["id"]]["ndcg10"], 2)} for q, _ in sorted(qs, key=lambda x: per[variants[0]][x[0]["id"]]["ndcg10"])[:10]]
    RUNS.mkdir(exist_ok=True); edits.write_json(RUNS / f"{res['at'].replace(':', '-')[:19]}_{res['id']}.json", res)
    return {"run": res["id"]}


def runs(n=20):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RUNS.glob("*.json"), reverse=True)[:n]] if RUNS.exists() else []
