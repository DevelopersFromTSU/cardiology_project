"""Резюме узлов дерева моделью роли text. Снизу вверх: сначала листья и части, потом разделы по резюме своих детей.
Хранятся в work/pipeline/<книга>/summaries.json по хешу содержания: изменился раздел — резюме пишется заново, остальные остаются."""
import _env  # noqa: F401
import difflib, json, re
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
OBJ = re.compile(r"\b[TF]\d{3}\b")                    # служебные номера объектов сборки (T005, F012), читателю не нужны
SENT = re.compile(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z«(])")
PARTS = ("Раздел разбит на части, ниже резюме каждой части. Напиши резюме всего раздела по всем частям сразу, "
         "а не пересказ одной из них.")


def _nums(t):
    return {x.replace(",", ".") for x in NUM.findall(t)}


def _clean(t):
    """Текст для модели без служебных номеров: «Таблица T005: Таблица 4. …» → «Таблица 4. …»."""
    t = re.sub(r";?\s*полный текст — объект [TF]\d{3}", "", t)
    t = re.sub(r"\b(Таблица|Рисунок) [TF]\d{3}: (?=\1 )", "", t)
    t = re.sub(r"\b(Таблица|Рисунок) [TF]\d{3}: ", r"\1: ", t)
    return OBJ.sub("", t)


def _tidy(s):
    """Служебные номера, если модель их всё же написала: «(T005)», «из таблиц T005 и T006», «объект T027»."""
    s = re.sub(r"\s*\([^()]*\b[TF]\d{3}\b[^()]*\)", "", s)
    s = re.sub(r"\s+(?:из |в |на )?(?:таблиц\w*|рисун\w*|объект\w*)\s+[TF]\d{3}(?:\s*(?:,|и)\s*[TF]\d{3})*", "", s, flags=re.I)
    return " ".join(OBJ.sub("", s).split()).replace(" .", ".").replace(" ,", ",")


SHORT = ("\n\nВ прошлый раз ответ оборвался: резюме вышло слишком длинным. Не больше 4 коротких предложений: "
         "перечисли темы раздела, не пересказывай каждый подраздел.")


def _ask(prompt, tries=3):
    """Резюме от модели. Ответ не JSON — обычно резюме большого раздела не уместилось в лимит и оборвалось; модель
    отвечает без случайности, поэтому тот же запрос даст тот же обрыв: переспрашиваем с просьбой короче и с запасом токенов."""
    extra = ""
    for k in range(tries):
        try:
            s = _tidy(" ".join(str(llm.ask_json(prompt + extra, role="text", max_tokens=700 if not extra else 1200).get("summary", "")).split()))
        except RuntimeError:
            if k == tries - 1:
                raise
            extra = SHORT
            continue
        if s:
            return s
    raise RuntimeError("модель вернула пустое резюме")


def _write(book, path, body, ref="", kids=()):
    """Резюме и список выброшенных чисел. ref — полный текст раздела (body бывает обрезан или состоит из резюме частей),
    kids — резюме подразделов: резюме раздела не должно повторять одно из них.
    Числа, которых нет ни в тексте, ни в пути, — повод переспросить; со второго раза выбрасываются только предложения
    с такими числами, остальное остаётся."""
    prompt = PROMPT.format(book=book, path=path, body=_clean(body))
    known = _nums(body + path + ref)
    hint = ""
    for _ in range(2):
        s = _ask(prompt + hint)
        foreign = sorted(_nums(s) - known)
        copy = any(k and difflib.SequenceMatcher(None, s, k).ratio() > 0.85 for k in kids)
        if not foreign and not copy:
            return s, []
        hint = "\n\nВ прошлый раз " + "; ".join(
            ([f"в резюме попали числа, которых нет в тексте: {', '.join(foreign)}. Пиши только числа из текста"] if foreign else []) +
            (["резюме повторило резюме одного подраздела. Опиши раздел целиком, по всем подразделам"] if copy else [])) + "."
    if not foreign:
        return s, []
    keep = [x for x in SENT.split(s) if not _nums(x) - known]
    return " ".join(keep) or NUM.sub("", SENT.split(s)[0]), foreign


def run(ctx, i):
    d = store.book_dir(i); book = store.nfc(d.name)
    nodes = store.read(d, "tree.json")["nodes"]; by = {n["id"]: n for n in nodes}
    ch = {c["id"]: c for c in store.read(d, "chunks.jsonl")}
    p = d / "summaries.json"
    S = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    todo = [n for n in nodes if n["hash"] not in S]
    ctx.log(f"модель: {llm.provider('text')}; узлов {len(nodes)}, без резюме {len(todo)}")
    if todo and llm.provider("text").startswith("ollama:"):
        import ollama_llm                           # 9b рядом с другой моделью на 14 ГБ не помещается: ядро убивает Ollama
        gone = ollama_llm.unload_others(llm.provider("text").split(":", 1)[1])
        if gone:
            ctx.log(f"выгружены из памяти Ollama: {', '.join(gone)}")

    def path(n):
        out = [n["title"]]
        while n["parent"]:
            n = by[n["parent"]]; out.insert(0, n["title"])
        return " › ".join(out)

    def full(n):                                    # весь текст раздела с подразделами: по нему проверяются числа
        return "\n".join([tree.text_of(n, ch)] + [full(by[k]) for k in n["children"]])

    def kid_sums(n):
        return [(S.get(by[k]["hash"]) or {}).get("summary", "") for k in n["children"]]

    def body(n):
        kids = [by[k] for k in n["children"]]
        parts = any(k["kind"] == "part" for k in kids)
        ks = "\n".join(f"- {k['title']}: {x}" for k, x in zip(kids, kid_sums(n)))
        own = "" if parts else tree.text_of(n, ch)
        if len(own) > LIMIT:
            own = own[:LIMIT * 2 // 3] + "\n…\n" + own[-LIMIT // 3:]
        sub = (f"{PARTS}\nЧасти:\n{ks}" if parts else f"Подразделы:\n{ks}") if ks else ""
        return "\n\n".join(x for x in (f"Текст раздела:\n{own}" if own.strip() else "", sub) if x) or "(текста нет, только заголовок)"
    done = 0
    depth = lambda n: 1 + max((depth(by[k]) for k in n["children"]), default=0)
    levels = {}
    for n in todo:
        levels.setdefault(depth(n), []).append(n)
    ctx.progress(0, len(todo))
    for lv in sorted(levels):                       # раздел пишется по резюме своих детей, поэтому уровни идут по очереди
        ex = ThreadPoolExecutor(1 if llm.provider("text").startswith("ollama:") else PARALLEL)   # Ollama на CPU всё равно по одному
        try:
            jobs = {ex.submit(_write, book, path(n), body(n), full(n), kid_sums(n)): n for n in levels[lv]}
            for f in as_completed(jobs):            # сохраняем каждое готовое: остановка или сбой не теряют сделанного
                n = jobs[f]
                try:
                    text, dropped = f.result()
                except RuntimeError as e:           # узел остаётся без резюме и допишется при следующем запуске
                    ctx.log(f"«{n['title'][:60]}»: резюме не написано ({e})")
                    continue
                S[n["hash"]] = {"summary": text, "by": llm.provider("text"), "at": store.now(), "title": n["title"],
                                **({"dropped": dropped} if dropped else {})}
                if dropped:
                    ctx.log(f"«{n['title'][:60]}»: выброшены предложения с числами не из текста: {', '.join(dropped)}")
                with store.LOCK:
                    edits.write_json(p, {**(json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}), n["hash"]: S[n["hash"]]})
                done += 1; ctx.progress(done, len(todo))
        finally:
            ex.shutdown(cancel_futures=True)
    with store.LOCK:
        store.refresh_tree(d)
    return {"written": done}
