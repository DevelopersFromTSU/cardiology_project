"""Резюме узлов дерева моделью роли text. Снизу вверх: сначала листья и части, потом разделы по резюме своих детей.
Хранятся в work/pipeline/<книга>/summaries.json по хешу содержания: изменился раздел — резюме пишется заново, остальные остаются."""
import _env  # noqa: F401
import json, re
from concurrent.futures import ThreadPoolExecutor, as_completed

import edits, llm, store, tree

PROMPT = """Ты составляешь указатель к клиническим рекомендациям. По резюме другая модель будет решать, открывать ли этот раздел, поэтому нужно сказать, О ЧЁМ раздел, а не пересказывать его целиком.
Напиши 2–4 предложения на русском: какие состояния, препараты, исследования, шкалы и пороги разбираются, для каких пациентов, на какие вопросы врача отвечает раздел. Назови таблицы и схемы, если они есть.
Только то, что есть в тексте. Не добавляй своих знаний, не давай советов, не начинай со слов «В этом разделе».

Книга: {book}
Раздел: {path}

{body}

Ответь только JSON: {{"summary": "..."}}"""
LIMIT = 14000
PARALLEL = 8
NUM = re.compile(r"\d+(?:[.,]\d+)?")


def _write(book, path, body):
    prompt = PROMPT.format(book=book, path=path, body=body)
    for extra in ("", "\n\nВ прошлый раз в резюме попали числа, которых нет в тексте. Пиши только числа из текста."):
        s = " ".join(str(llm.ask_json(prompt + extra, role="text", max_tokens=700).get("summary", "")).split())
        if not s:
            raise RuntimeError("модель вернула пустое резюме")
        if not {x.replace(",", ".") for x in NUM.findall(s)} - {x.replace(",", ".") for x in NUM.findall(body + path)}:
            return s
    return re.sub(r"[^.]*\d[^.]*\.", "", s).strip() or s.split(".")[0] + "."        # предложения с чужими числами выбрасываем


def run(ctx, i):
    d = store.book_dir(i); book = store.nfc(d.name)
    nodes = store.read(d, "tree.json")["nodes"]; by = {n["id"]: n for n in nodes}
    ch = {c["id"]: c for c in store.read(d, "chunks.jsonl")}
    p = d / "summaries.json"
    S = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    todo = [n for n in nodes if n["hash"] not in S]
    ctx.log(f"модель: {llm.provider('text')}; узлов {len(nodes)}, без резюме {len(todo)}")

    def path(n):
        out = [n["title"]]
        while n["parent"]:
            n = by[n["parent"]]; out.insert(0, n["title"])
        return " › ".join(out)

    def body(n):
        kids = [by[k] for k in n["children"]]
        ks = "\n".join(f"- {k['title']}: {(S.get(k['hash']) or {}).get('summary', '')}" for k in kids)
        own = "" if any(k["kind"] == "part" for k in kids) else tree.text_of(n, ch)
        if len(own) > LIMIT:
            own = own[:LIMIT * 2 // 3] + "\n…\n" + own[-LIMIT // 3:]
        return "\n\n".join(x for x in (f"Текст раздела:\n{own}" if own.strip() else "", f"Подразделы:\n{ks}" if ks else "") if x) or "(текста нет, только заголовок)"
    done = 0
    depth = lambda n: 1 + max((depth(by[k]) for k in n["children"]), default=0)
    levels = {}
    for n in todo:
        levels.setdefault(depth(n), []).append(n)
    ctx.progress(0, len(todo))
    for lv in sorted(levels):                       # раздел пишется по резюме своих детей, поэтому уровни идут по очереди
        ex = ThreadPoolExecutor(1 if llm.provider("text").startswith("ollama:") else PARALLEL)   # Ollama на CPU всё равно по одному
        try:
            jobs = {ex.submit(_write, book, path(n), body(n)): n for n in levels[lv]}
            for f in as_completed(jobs):            # сохраняем каждое готовое: остановка или сбой не теряют сделанного
                n = jobs[f]
                S[n["hash"]] = {"summary": f.result(), "by": llm.provider("text"), "at": store.now(), "title": n["title"]}
                with store.LOCK:
                    edits.write_json(p, {**(json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}), n["hash"]: S[n["hash"]]})
                done += 1; ctx.progress(done, len(todo))
        finally:
            ex.shutdown(cancel_futures=True)
    with store.LOCK:
        store.refresh_tree(d)
    return {"written": done}
