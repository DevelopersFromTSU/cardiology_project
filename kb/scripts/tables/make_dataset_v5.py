"""Данные v5: формат запроса v3 + смешанные разрывы из v4, с исправленными метками и без мусора.
Отличия от v3: метки, проверенные по PDF (поле verified), не считаются спорными; стыки со сломанным извлечением (skip) пропущены;
нет дублей; нет искусственных split, разрезанных ровно между предложениями; из обучения убраны швы, дословно есть в проверке.
«Вторые дозировки» из v4 убраны: они учили тому, чего в PDF нет (ФП 189→190 — это разрезанная ячейка).

Запуск: python scripts/tables/make_dataset_v5.py
Результат: work/joints_data/v5_train.jsonl, v5_test.jsonl, v5_all_real.jsonl
"""
import json, random, re, unicodedata
from joint_format import ordered
from make_dataset_pairs import GRID, DATA, TEST_BOOKS
from make_dataset_v3 import example, synth
from make_dataset_v4 import collect, mixed_split, PER_TYPE

CELL = re.compile(r"\[кол\.(\d+)–\d+, [\d.]+%[^\]]*\] ")
PER_KIND = 150          # искусственных split и new_row на книгу (не больше)


def lines(x):
    u = x["messages"][0]["content"]
    a, b = u[u.index("таблицы:\n") + 9:u.index("\n\nРазрезала")].split("\n\nСтраница Б, первая строка:\n")
    return [l for l in a.split("\n") if not l.startswith("Ячейки, начавшиеся")][-1], b


def cells(line):
    ms = list(CELL.finditer(line))
    return {int(m.group(1)): line[m.end():ms[i + 1].start() - 3 if i + 1 < len(ms) else len(line)] for i, m in enumerate(ms)}


def answer(x):
    return json.loads(x["messages"][1]["content"])


def between_sentences(x):
    """split, в котором оборвано ровно на точке, а продолжение с заглавной: по тексту не отличить от новой строки."""
    a, b = map(cells, lines(x))
    return any(a.get(c, "").endswith(".") and b.get(c, "")[:1].isupper() for c in answer(x)["cols"])


def hidden_continuation(x):
    """new_row, где первая колонка пуста, а в другой текст начинается со строчной: в PDF одна фраза лежит в двух строках таблицы."""
    b = cells(lines(x)[1])
    empty = b.get(1) == "(пусто)"
    return answer(x)["answer"] == "new_row" and empty and any(re.match(r"[а-яё]{5,}", t) for t in b.values())


def main():
    real_train, test, all_real, parts_by_book = [], [], [], []
    for gf in sorted(GRID.glob("*.json")):
        g = json.loads(gf.read_text(encoding="utf-8"))
        book = g["book"]
        is_test = unicodedata.normalize("NFC", book).startswith(TEST_BOOKS)
        labels = {tuple(r["pages"]): r for r in json.loads((DATA / f"{book}.json").read_text(encoding="utf-8"))["real"]
                  if r["kind"] == "joint" and r["label"] is not None and not r.get("skip")}
        for t in g["tables"]:
            for pa, pb in zip(t["parts"], t["parts"][1:]):
                r = labels.get((pa["page"], pb["page"]))
                if not r:
                    continue
                first_b = pb["rows"][0]
                old = sorted(r["first"], key=lambda c: c["bbox"][0])
                cols = [ordered(first_b)[i]["col_from"] + 1 for i, c in enumerate(old) if c["col"] in set(r["cols"])] if r["label"] == "split" else []
                assert r["label"] != "split" or cols, (book, r["pages"])
                ex = example(pa["rows"], first_b, r["label"], cols, source="real", book=book, pages=r["pages"])
                dis = r["label"] != r["rule"] and not r.get("verified")
                ex.update(rule=r["rule"], disputed=dis, group="спорный" if dis else ("проверка" if is_test else "обучение"))
                all_real.append(ex)
                if not dis:
                    (test if is_test else real_train).append(ex)
        if not is_test:
            parts_by_book.append((book, [p["rows"] for t in g["tables"] for p in t["parts"]]))

    seen = {x["messages"][0]["content"] for x in test}
    seams = {lines(x) for x in test}

    def fresh(x):
        key = x["messages"][0]["content"]
        if key in seen or lines(x) in seams or (x["source"] == "synth" and (hidden_continuation(x) or (answer(x)["answer"] == "split" and between_sentences(x)))):
            return False
        seen.add(key)
        return True

    train = [x for x in real_train if fresh(x)]
    pool = {"split": [], "new_row": []}
    for book, parts in parts_by_book:
        got = {"split": 0, "new_row": 0}
        for x in synth(parts, 900, random.Random(1), book):
            k = answer(x)["answer"]
            if got[k] < PER_KIND and fresh(x):
                pool[k].append(x)
                got[k] += 1
    n = min(len(v) for v in pool.values())          # поровну split и new_row
    for v in pool.values():
        train += random.Random(1).sample(v, n)

    mixed, left = [], len(parts_by_book)
    usable = [(b, [p for p in parts if len(p) >= 2]) for b, parts in parts_by_book]
    for book, parts in sorted(usable, key=lambda b: len(b[1])):
        mixed += collect(mixed_split, parts, (PER_TYPE - len(mixed) + left - 1) // left, random.Random(4), book, seen)
        left -= 1
    train += [x for x in mixed if lines(x) not in seams]

    random.Random(5).shuffle(train)
    for name, rows in (("v5_train", train), ("v5_test", test), ("v5_all_real", all_real)):
        (DATA / f"{name}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")
    for name, rows in (("train", train), ("test", test)):
        k = [answer(x)["answer"] for x in rows]
        real = sum(x["source"] == "real" for x in rows)
        print(f"{name}: {len(rows)} (настоящих {real}, искусственных {len(rows) - real}, из них смешанных {sum(x.get('kind') == 'mixed' for x in rows)}); "
              f"split {k.count('split')}, new_row {k.count('new_row')}; разных запросов {len({x['messages'][0]['content'] for x in rows})}")
    print(f"всего настоящих: {len(all_real)}, спорных {sum(x['disputed'] for x in all_real)}")


if __name__ == "__main__":
    main()
