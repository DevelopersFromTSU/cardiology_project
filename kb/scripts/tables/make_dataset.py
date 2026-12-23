"""work/joints_data/*.json -> work/joints_data/train.jsonl, test.jsonl, disputed.json (для обучения в Colab).

Запуск: python scripts/tables/make_dataset.py          (только стандартная библиотека)

Делим ПО КНИГАМ: книги из TEST_BOOKS целиком идут в проверку (только настоящие стыки), остальные в обучение
(настоящие + искусственные). Спорные стыки (ответ модели не совпал с правилами кода) в обучение и проверку
не попадают, пока их не посмотрели глазами: лежат в disputed.json.
Формат строки: {"messages": [{"role": "user", ...}, {"role": "assistant", "content": "{\\"answer\\": ..., \\"cols\\": [...]}"}], ...}
"""
import json, re, random, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "work" / "joints_data"
TEST_BOOKS = ("Артериальная гипертония", "Фибрилляция предсердий", "Хроническая сердечная недостаточность")

PROMPT = """Таблица из клинических рекомендаций разорвана границей страницы. Ячейки перечислены с номером колонки; (пусто) — пустая ячейка.

Страница А, последние строки таблицы:
{tail}

Страница Б, первая строка:
{first}

Разрезала ли граница страницы ячейку посередине (текст на странице А оборван, на странице Б продолжается) или на странице Б начинается новая строка?
Ответь только JSON: {{"answer": "split" или "new_row", "cols": [номера колонок страницы Б, дописывающих ячейку страницы А]}}"""


def show(row):
    return " | ".join(f"[кол.{c['col'] + 1}] {re.sub(r'\s+', ' ', c['text']).strip() or '(пусто)'}" for c in row)


def example(r):
    user = PROMPT.format(tail="\n".join(show(x) for x in r["tail"][-3:]), first=show(r["first"]))
    ans = json.dumps({"answer": r["label"], "cols": [c + 1 for c in r["cols"]]}, ensure_ascii=False)
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": ans}],
            "source": r["source"], "book": r["book"], "pages": r.get("pages")}


def main():
    train, test, disputed = [], [], []
    for f in sorted(DATA.glob("*.json")):
        if f.name == "disputed.json":
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        is_test = unicodedata.normalize("NFC", d["book"]).startswith(TEST_BOOKS)
        for r in d["real"]:
            if r["kind"] != "joint" or r["label"] is None:
                continue
            if r["label"] != r["rule"]:
                disputed.append({"book": d["book"], "pages": r["pages"], "model": r["label"], "rule": r["rule"], "cols": r["cols"],
                                 "tail": [show(x) for x in r["tail"]], "first": show(r["first"])})
                continue
            (test if is_test else train).append(example({**r, "book": d["book"]}))
        if not is_test:
            train += [example(s) for s in d["synth"]]
    random.Random(1).shuffle(train)
    for name, rows in (("train", train), ("test", test)):
        (DATA / f"{name}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")
    (DATA / "disputed.json").write_text(json.dumps(disputed, ensure_ascii=False, indent=1), encoding="utf-8")
    cnt = lambda rows, k: sum(json.loads(x["messages"][1]["content"])["answer"] == k for x in rows)
    for name, rows in (("train", train), ("test", test)):
        real = [x for x in rows if x["source"] == "real"]
        print(f"{name}: {len(rows)} (настоящих {len(real)}, искусственных {len(rows) - len(real)}); split {cnt(rows, 'split')}, new_row {cnt(rows, 'new_row')}")
    print("спорных:", len(disputed))


if __name__ == "__main__":
    main()
