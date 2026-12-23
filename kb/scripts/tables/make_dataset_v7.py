"""Данные v7: все настоящие стыки 10 старых книг + настоящие стыки новых книг РКО. Проверка — только новые книги.

Запуск: python scripts/tables/make_dataset_v7.py   (стандартная библиотека)
Нужны v6_all_real.jsonl, v6_train.jsonl, work/joints_data_rko/, work/tables_grid_rko/, work/joints_data/test_books_v7.json.
Результат в work/joints_data/:
    v7_train.jsonl      только настоящие стыки
    v7_mix_train.jsonl  настоящие + варианты из v6
    v7_test.jsonl       настоящие стыки отложенных книг; в обучении их нет
"""
import json, random, re
from pathlib import Path
from joint_format import ordered
from make_dataset_v3 import example

ROOT = Path(__file__).resolve().parents[2]
DATA, NEW, GRID = ROOT / "work/joints_data", ROOT / "work/joints_data_rko", ROOT / "work/tables_grid_rko"


def read(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x]


def write(name, rows):
    (DATA / f"{name}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")


def seam(x):
    """Только тексты на шве (последняя строка А и первая строка Б), без ширин и номеров колонок."""
    u = x["messages"][0]["content"]
    a, b = u[u.index("таблицы:\n") + 9:u.index("\n\nРазрезала")].split("\n\nСтраница Б, первая строка:\n")
    a = [l for l in a.split("\n") if not l.startswith("Ячейки, начавшиеся")][-1]
    return tuple(re.sub(r"\[кол[^\]]*\]|\W", "", s).lower() for s in (a, b))


def answer(x):
    return json.loads(x["messages"][1]["content"])["answer"]


def main():
    test_books = set(json.loads((DATA / "test_books_v7.json").read_text(encoding="utf-8"))["books"])
    old = read(DATA / "v6_all_real.jsonl")
    train, test, skipped = [dict(x, group="обучение") for x in old], [], []
    for gf in sorted(GRID.glob("*.json")):
        g = json.loads(gf.read_text(encoding="utf-8"))
        book = g["book"]
        src = NEW / f"{book}.json"
        if not src.exists():
            continue
        labels = {tuple(r["pages"]): r for r in json.loads(src.read_text(encoding="utf-8"))["real"] if r["kind"] == "joint"}
        for t in g["tables"]:
            for pa, pb in zip(t["parts"], t["parts"][1:]):
                r = labels.pop((pa["page"], pb["page"]))
                if r.get("skip"):
                    skipped.append((book, r["pages"], r["skip"]))
                    continue
                first_b = pb["rows"][0]
                cells = sorted(r["first"], key=lambda c: c["bbox"][0])
                assert len(cells) == len(first_b), (book, r["pages"], len(cells), len(first_b))
                cols = [ordered(first_b)[i]["col_from"] + 1 for i, c in enumerate(cells) if c["col"] in set(r["cols"])]
                assert (r["label"] == "split") == bool(cols), (book, r["pages"])
                group = "проверка" if book in test_books else "обучение"
                ex = example(pa["rows"], first_b, r["label"], cols, source="real", book=book, pages=r["pages"], group=group)
                (test if book in test_books else train).append(ex)
        assert not labels, (book, list(labels))

    test_seams = {seam(x) for x in test}
    n = len(train)
    train = [x for x in train if seam(x) not in test_seams]
    print(f"убрано из обучения как дословный повтор проверочного стыка: {n - len(train)}")
    variants = [x for x in read(DATA / "v6_train.jsonl") if x["source"] != "real" and seam(x) not in test_seams]
    mix = train + variants
    for rows in (train, mix):
        random.Random(1).shuffle(rows)

    for name, rows in (("v7_train", train), ("v7_mix_train", mix), ("v7_test", test)):
        write(name, rows)
        k = [answer(x) for x in rows]
        print(f"{name}: {len(rows)} (настоящих {sum(x['source'] == 'real' for x in rows)}); split {k.count('split')}, new_row {k.count('new_row')}; "
              f"разных запросов {len({x['messages'][0]['content'] for x in rows})}; самый длинный {max(len(x['messages'][0]['content']) for x in rows)} знаков")
    assert not {x["messages"][0]["content"] for x in test} & {x["messages"][0]["content"] for x in mix}
    assert not test_books & {x.get("book") for x in mix}
    print("пропущено:", len(skipped))


if __name__ == "__main__":
    main()
