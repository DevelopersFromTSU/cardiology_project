"""Сравнение двух поисков для отчёта на одном сценарии (одна анкета, один план, одни промпты отчёта):
  old — как в patient_report.py: 5 чанков на блок по выбранным книгам;
  new — модель выбирает подглавы по оглавлению, поиск внутри них (+2 запасных по всей книге), таблицы и схемы целиком,
        у текста соседние чанки, короткая подглава целиком.
Для каждого пункта эталона отмечается, есть ли он во фрагментах (поиск) и в отчёте (написание).

    python scripts/report/compare_search.py --topic "Ишемическая болезнь сердца" --name "1 стабилная стенокардия"

Сценарии вымышленные; анкета и фрагменты уходят в Gemini.
"""
import argparse, json, sys, unicodedata
from collections import defaultdict

import find_table                      # ставит пути к .venv и переменные окружения, даёт glue()
import common
import patient_report as P
from common import BOOKS, QUESTIONS, WORKDIR

SHORT = 6000        # подглава до стольких знаков берётся целиком

PICK = """Ты кардиолог. По анкете и гипотезам выбери подглавы клинических рекомендаций, где искать ответ для каждого блока отчёта.
Блоки: dx — определение и клиническая картина; exam — обследования; final — критерии и формулировка диагноза; treat — лечение
(немедикаментозное, все группы препаратов, реваскуляризация, особые группы пациента); follow — диспансерное наблюдение.
Для каждого блока верни от 2 до 8 номеров подглав из оглавления. Лучше взять лишнюю, чем пропустить нужную (для treat — все подглавы по группам препаратов, которые могут понадобиться).
Верни JSON: {{"dx":["K1:S001"],"exam":[],"final":[],"treat":[],"follow":[]}}

АНКЕТА:
{anketa}

ГИПОТЕЗЫ: {hyp}

ОГЛАВЛЕНИЕ:
{toc}"""

COVER = """Для каждого пункта эталона определи, есть ли он по смыслу в тексте ниже (препарат, обследование, срок, критерий названы прямо).
found = true только если пункт действительно есть; если пункт составной и есть лишь часть — false.
Верни JSON: {{"found":[true,false,…]}} — ровно по одному значению на пункт, в том же порядке.

ПУНКТЫ:
{items}

ТЕКСТ:
{text}"""


def sections_of(folders):
    """-> {(книга, id подглавы): запись}"""
    real = {unicodedata.normalize("NFC", d.name): d for d in (common.ROOT / "work/pipeline").iterdir()}
    out = {}
    for folder, short in folders.items():
        for l in open(real[unicodedata.normalize("NFC", folder)] / "final/sections.jsonl", encoding="utf-8"):
            s = json.loads(l); out[(short, s["id"])] = s
    return out


def search(idx, query, cand, top, n_dense=30):
    """Как Index.search, но по заданному списку номеров чанков."""
    np = idx.np
    if not cand:
        return []
    s = idx.M[cand] @ idx._enc([query])[0]
    near = [cand[i] for i in np.argsort(-s)[:n_dense]]
    return [near[i] for i in np.argsort(-idx.v.rerank(query, [idx.texts[j] for j in near]))[:top]]


def frags_new(idx, plan, books, picked, secs):
    """Найденные чанки -> фрагменты: подглава целиком / объект целиком / текст с соседями."""
    objs = defaultdict(list)
    for c in idx.chunks:
        if c.get("object"):
            objs[(c["book"], c["object"])].append(c)
    hits = []
    for key, _ in P.BLOCKS:
        want = set(picked.get(key, []))
        inside = [i for i, c in enumerate(idx.chunks) if (c["book"], c["section"]) in want]
        q = plan["queries"][key]
        hits += search(idx, q, inside, 6) + search(idx, q, [i for b in books for i in idx.book_idx[b]], 2)
    hits = list(dict.fromkeys(hits))
    whole = {(idx.chunks[i]["book"], idx.chunks[i]["section"]) for i in hits}
    whole = {k for k in whole if len(secs[k]["text"]) <= SHORT}
    frags, done, used = [], set(), set()
    for i in hits:
        c = idx.chunks[i]; sk = (c["book"], c["section"])
        if sk in whole:
            if sk not in done:
                done.add(sk); frags.append({**c, "page": secs[sk]["pages"][0], "text": secs[sk]["text"]})
        elif c.get("object"):
            ok = (c["book"], c["object"])
            if ok not in done:
                done.add(ok); parts = sorted(objs[ok], key=lambda p: p["part"])
                head = parts[0]["text"].split("; полный текст")[0]
                frags.append({**c, "page": parts[0].get("page"), "text": head + "\n" + find_table.glue(parts)})
        elif i not in used:
            near = [j for j in (i - 1, i, i + 1) if 0 <= j < len(idx.chunks) and j not in used and idx.chunks[j]["type"] == "text"
                    and (idx.chunks[j]["book"], idx.chunks[j]["section"]) == sk]
            used.update(near)
            lines = []
            for j in near:
                body = idx.chunks[j]["text"].split("\n\n", 1)[-1].split("\n")
                lines += body[1:] if lines and body[0] == lines[-1] else body      # повтор последнего предложения
            frags.append({**c, "text": "\n".join(lines)})
    return frags


def write_report(anketa, plan, frags):
    ftxt = "\n\n".join(f"[{i+1}] {c['book']}, стр. {c.get('page')}, {c.get('path')}\n{c['text']}" for i, c in enumerate(frags))
    out = P.ask(P.WRITE.format(anketa=anketa, hyp="; ".join(h["name"] for h in plan["hypotheses"]), frags=ftxt), 8000)
    bad = total = 0
    for st in out["statements"]:
        for s in st.get("sources", []):
            total += 1
            try: bad += P.norm(s["quote"]) not in P.norm(frags[s["n"] - 1]["text"])
            except Exception: bad += 1
    body = "\n".join(f"{title}:\n" + "\n".join(f"- {s['text']}" for s in out["statements"] if s["block"] == k) for k, title in P.BLOCKS)
    return ftxt, body, total, bad


def covered(items, text):
    r = P.ask(COVER.format(items="\n".join(f"{i+1}. [{b}] {x}" for i, (b, x) in enumerate(items)), text=text), 4000)["found"]
    if len(r) != len(items):
        raise SystemExit(f"проверка вернула {len(r)} значений вместо {len(items)}")
    return r


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("--topic", required=True); ap.add_argument("--name", required=True); a = ap.parse_args()
    sc = next(s for s in common.scenarios() if s["topic"] == a.topic and s["name"] == a.name)
    out = WORKDIR / "compare"; out.mkdir(exist_ok=True)
    idx = common.Index()
    data = common.parse_scenario(sc["path"]); truth = common.truth_llm(sc["path"])
    items = [(k, x) for k, _ in P.BLOCKS for x in truth.get(k, [])]

    anketa = P.ask(P.EMUL.format(q="\n".join(f"{i+1}. {q}" for i, q in enumerate(QUESTIONS)), case=data["patient"]), 2500, json_mode=False)
    plan = P.ask(P.PLAN.format(books="; ".join(BOOKS.values()), anketa=anketa))
    books = [b for b in plan.get("books", []) if b in BOOKS.values()] or list(BOOKS.values())

    secs = sections_of(BOOKS)
    code = {b: f"K{i+1}" for i, b in enumerate(books)}
    toc = "\n".join(f"{code[b]}:{sid} {b}: " + " › ".join(p[:90] for p in s["path"]) + f" ({len(s['text'])} зн.)" for (b, sid), s in secs.items() if b in code)
    raw = P.ask(PICK.format(anketa=anketa, hyp="; ".join(h["name"] for h in plan["hypotheses"]), toc=toc), 3000)
    back = {v: k for k, v in code.items()}
    picked = {k: [(back[x.split(":")[0]], x.split(":")[1]) for x in v if x.split(":")[0] in back and (back[x.split(":")[0]], x.split(":")[-1]) in secs] for k, v in raw.items()}

    old, seen = [], set()
    for key, _ in P.BLOCKS:
        for c in idx.search(plan["queries"][key], books=books, top=5):
            if (c["book"], c["id"]) not in seen:
                seen.add((c["book"], c["id"])); old.append(c)
    new = frags_new(idx, plan, books, picked, secs)

    res = {}
    for name, frags in (("old", old), ("new", new)):
        ftxt, body, total, bad = write_report(anketa, plan, frags)
        res[name] = {"n": len(frags), "chars": len(ftxt), "quotes": total, "bad": bad, "search": covered(items, ftxt), "report": covered(items, body)}
        (out / f"{name}.md").write_text(f"# {a.topic} — {a.name} ({name})\n\n## Отчёт\n\n{body}\n\n## Фрагменты\n\n{ftxt}\n", encoding="utf-8")

    (out / "result.json").write_text(json.dumps({"books": books, "picked": {k: [" › ".join(secs[x]["path"][-2:]) for x in v] for k, v in picked.items()},
                                                 "items": items, **res}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("книги:", books)
    for k, v in picked.items():
        print(f"  {k}: " + "; ".join(secs[x]["path"][-1][:60] for x in v))
    for name, r in res.items():
        print(f"{name}: фрагментов {r['n']}, знаков {r['chars']}, цитат {r['quotes']} (не найдено {r['bad']}); "
              f"пунктов эталона: во фрагментах {sum(r['search'])}, в отчёте {sum(r['report'])} из {len(items)}")
    print("\nпункт | old поиск/отчёт | new поиск/отчёт")
    yn = lambda b: "+" if b else "-"
    for i, (b, x) in enumerate(items):
        print(f"[{b}] {x} | {yn(res['old']['search'][i])}{yn(res['old']['report'][i])} | {yn(res['new']['search'][i])}{yn(res['new']['report'][i])}")


if __name__ == "__main__":
    main()
