"""Данные v6: настоящие стыки обучающих книг + по нескольку вариантов КАЖДОГО из них (случайных разрезов нет).
  split   — та же строка и те же пустые/новые колонки, но разорванные ячейки разрезаны в другом месте
            (по тому же типу начала: строчная буква, маркер списка или заглавная, как в настоящем);
  new_row — та же таблица, граница проведена перед другой строкой с таким же набором заполненных колонок.
Сложным стыкам (смешанная строка, пустая первая колонка) вариантов больше.

Повторы текста: каждый стык даёт один разрез со своим текстом, остальные разрезы делаются на других строках;
один и тот же текст ячейки встречается не больше двух раз.

Запуск: python scripts/tables/make_dataset_v6.py
Результат: work/joints_data/v6_train.jsonl, v6_test.jsonl, v6_all_real.jsonl (проверка та же, что в v5),
v6_mixed_test.jsonl (отдельная проверка смешанных разрывов, искусственная, таблицы проверочных книг)
"""
import collections, json, random, re, shutil, unicodedata
from difflib import SequenceMatcher
from joint_format import flat, ordered
from make_dataset_pairs import spanned_row, GRID, DATA, TEST_BOOKS
from make_dataset_v3 import example
from make_dataset_v5 import lines, answer, between_sentences, hidden_continuation

SIMPLE, HARD = 6, 15          # вариантов на стык
KEEP, MIXED_TEST = 1, 15      # разрезов с текстом самого стыка; примеров в отдельном наборе смешанных разрывов
USE = 2                       # один и тот же текст ячейки модель видит не больше двух раз
RARE = 18                     # каждого редкого вида переноса в обучении не меньше стольки (если хватает строк)
LIST = re.compile(r" (?=[●•▪] )|(?<=[:;.%)а-яё]) (?=[-–] )")   # место перед пунктом списка внутри ячейки
NEAR, NEAR_CAP = 0.9, 2       # почти одинаковых вариантов (сходство швов) не больше двух
HEADER = re.compile(r"(Препарат|Код|Параметр|Критери|Класс|Уровень|УУР|УДД|№|N п/п)")
MARKER = re.compile(r"[-–—•●○◦]")


def norm(text):
    return re.sub(r"[^0-9a-zа-яё|#]", "", text.lower().replace("пусто", ""))


def seam(x):
    a, b = lines(x)
    return norm(a) + "#" + norm(b)


def near(a, b):
    m = SequenceMatcher(None, a, b, autojunk=False)
    return m.real_quick_ratio() > NEAR and m.quick_ratio() > NEAR and m.ratio() > NEAR


def start_class(text):
    t = text.lstrip("\xad ")
    if MARKER.match(t):
        return "marker"
    return "upper" if t[:1].isupper() else "lower"


def vocabulary(grids):
    return {w.lower() for g in grids for t in g["tables"] for p in t["parts"] for r in p["rows"] for c in r
            for w in re.findall(r"[А-Яа-яЁё]+", c["text"])}


def glue(head, tail, vocab):
    """Склеить две половины настоящей ячейки; если слово было разрезано посередине, без пробела."""
    a, b = re.search(r"[А-Яа-яЁё]+$", head), re.match(r"[а-яё]+", tail)
    if a and b and (a.group() + b.group()).lower() in vocab and (a.group().lower() not in vocab or b.group() not in vocab):
        return head + tail
    return head + " " + tail


def cuts(full, kind, rnd):
    """Все подходящие места разреза по границе слова, где продолжение начинается так же, как в настоящем стыке."""
    words = full.split(" ")
    out = []
    for i in range(1, len(words)):
        x, y = " ".join(words[:i]), " ".join(words[i:])
        if len(x) < 4 or len(y) < 3 or start_class(y) != kind or (x.endswith(".") and y[0].isupper()):
            continue
        out.append((x, y))
    if not out and kind != "lower":      # маркеров или заглавных внутри ячейки нет: режем посреди фразы
        return cuts(full, "lower", rnd)
    rnd.shuffle(out)
    return out


def split_variants(rows_a, first_b, cols, n, rnd, vocab, meta):
    targets = []
    for col in cols:
        b = next((c for c in first_b if c["col_from"] + 1 == col), None)
        a = next(((i, j) for i in range(len(rows_a) - 1, -1, -1) for j, c in enumerate(rows_a[i])
                  if c["col_from"] < col <= c["col_to"] and flat(c["text"])), None)
        if b is None or a is None or not flat(b["text"]):
            return []
        full = glue(flat(rows_a[a[0]][a[1]]["text"]), flat(b["text"]), vocab)
        options = cuts(full, start_class(flat(b["text"])), rnd)
        if not options:
            return []
        targets.append((col, a, options))
    out = []
    for k in range(max(len(t[2]) for t in targets)):
        if len(out) >= n:
            break
        rows = [[dict(c) for c in r] for r in rows_a]
        row_b = [dict(c) for c in first_b]
        for col, (i, j), options in targets:
            x, y = options[k % len(options)]
            rows[i][j]["text"] = x
            next(c for c in row_b if c["col_from"] + 1 == col)["text"] = y
        out.append(example(rows, row_b, "split", cols, **meta))
        out[-1]["cells"] = keys(*(glue(flat(rows_a[i][j]["text"]), flat(next(c for c in first_b if c["col_from"] + 1 == col)["text"]), vocab)
                                  for col, (i, j), _ in targets))
    return out


def filled(row):
    return frozenset(c["col_from"] for c in row if flat(c["text"]))


def new_row_variants(table, book_tables, first_b, n, rnd, meta):
    """Граница перед другой строкой: сначала в этой же таблице, затем в таблицах книги с тем же числом колонок."""
    want = filled(first_b)
    near, far = [], []
    for t in book_tables:
        if len(t["grid"]) != len(table["grid"]):
            continue
        for p in t["parts"]:
            for k in range(1, len(p["rows"])):
                row = spanned_row(p["rows"], k)
                if filled(row) == want:
                    (near if t is table else far).append((p["rows"][:k], row))
    rnd.shuffle(near)
    rnd.shuffle(far)
    near.sort(key=lambda s: len(s[0]) < 2)
    out = []
    for a, b in near + far:
        out.append(example(a, b, "new_row", [], **meta))
        out[-1]["cells"] = keys(*(c["text"] for c in b))
    return out


def text_key(text):
    k = norm(text)
    return k[:60] if len(k) >= 30 else None


def keys(*texts):
    return [k for k in map(text_key, texts) if k]


def split_donors(grids, ncols, kind, rnd):
    """Обычный разрез на чужих строках: разорваны ncols длинных ячеек, остальные на странице Б пустые."""
    out = []
    for g in grids:
        for t in g["tables"]:
            for p in t["parts"]:
                for k in range(1, len(p["rows"])):
                    x = p["rows"][k]
                    cut = sorted((j for j in range(len(x)) if len(flat(x[j]["text"])) >= 30), key=lambda j: -len(flat(x[j]["text"])))[:ncols]
                    if len(cut) < ncols:
                        continue
                    heads, row_b = [dict(c) for c in x], [dict(c, text="") for c in x]
                    for j in cut:
                        options = [(a, b) for a, b in cuts(flat(x[j]["text"]), kind, rnd) if min(len(a), len(b)) >= 8]
                        if not options:
                            break
                        heads[j]["text"], row_b[j]["text"] = options[0]
                    else:
                        ex = example(p["rows"][:k] + [heads], row_b, "split", [x[j]["col_from"] + 1 for j in cut],
                                     source="variant", book=g["book"], pages=[p["page"], p["page"] + 1], hard=False, swapped=True)
                        ex["cells"] = keys(*(x[j]["text"] for j in cut))
                        out.append(ex)
    rnd.shuffle(out)
    return out


def mixed_breaks(grids, rnd, **meta):
    """Смешанный разрыв на чужих строках (как 114→115): в строке X разорваны 2–3 длинные ячейки,
    а на странице Б в первых двух колонках начинается другая запись Y той же таблицы. Метка верна по построению."""
    per_row = []
    for g in grids:
        for t in g["tables"]:
            if len(t["grid"]) < 5:
                continue
            for p in t["parts"]:
                for k in range(1, len(p["rows"])):
                    x = p["rows"][k]
                    if len(x) < 4 or x[0]["col_from"] != 0 or not flat(x[0]["text"]) or "Пропафенон" in x[0]["text"]:
                        continue
                    cut = sorted((j for j in range(2, len(x)) if len(flat(x[j]["text"])) >= 40), key=lambda j: -len(flat(x[j]["text"])))[:3]
                    if len(cut) < 2:
                        continue
                    others = [r for q in t["parts"] for r in q["rows"][1:] if len(r) >= 2 and r is not x
                              and not HEADER.match(flat(r[0]["text"]))
                              and r[0]["col_from"] == 0 and r[1]["col_from"] == x[1]["col_from"]
                              and 0 < len(flat(r[0]["text"])) <= 200 and 0 < len(flat(r[1]["text"])) <= 200
                              and flat(r[0]["text"]) != flat(x[0]["text"])]
                    if not others:
                        continue
                    made = []
                    for _ in range(6):
                        heads = [dict(c) for c in x]
                        y = rnd.choice(others)
                        row_b = [dict(c, text="") for c in x]
                        row_b[0]["text"], row_b[1]["text"] = y[0]["text"], y[1]["text"]
                        for j in cut:
                            full = flat(x[j]["text"])
                            options = [(a, b) for a, b in cuts(full, "lower", rnd) if min(len(a), len(b)) >= 12]
                            if not options:
                                break
                            heads[j]["text"], row_b[j]["text"] = options[0]
                        else:
                            cols = [x[j]["col_from"] + 1 for j in cut]
                            made.append(example(p["rows"][:k] + [heads], row_b, "split", cols, book=g["book"],
                                                pages=[p["page"], p["page"] + 1], **meta))
                            made[-1]["cells"] = keys(*(x[j]["text"] for j in cut))
                    if made:
                        per_row.append(made)
    rnd.shuffle(per_row)
    return [made[i] for i in range(6) for made in per_row if i < len(made)]     # сначала по одному на каждую строку


CELL = re.compile(r"\[кол\.(\d+)–\d+[^\]]*\]")


def features(x):
    """Редкие виды переноса, к которым относится пример (по тому, что видит модель)."""
    p, g = x["messages"][0]["content"], answer(x)
    parts = CELL.split(p.split("первая строка:")[1].strip().split("\n")[0])
    b = [(int(parts[i]), parts[i + 1].strip(" |").replace("(пусто)", "")) for i in range(1, len(parts), 2)]
    filled = [(c, t) for c, t in b if t]
    out = {"объединённая ячейка выше"} if "объединена" in p else set()
    if g["answer"] == "split":
        start = next(start_class(t) for c, t in filled if c in g["cols"])
        out |= {"split: продолжение с маркера"} if start == "marker" else {"split: продолжение с заглавной"} if start == "upper" else set()
        if len(g["cols"]) >= 3 and len(filled) == len(g["cols"]):     # смешанные считаются отдельно
            out.add("split: 3+ ячейки")
    else:
        if not any(c == 1 for c, _ in filled):
            out.add("new_row: первая колонка пустая")
        if filled and start_class(filled[0][1]) == "marker":
            out.add("new_row: начинается с маркера")
    return out


def list_splits(grids, rnd):
    """Разрез перед пунктом списка внутри одной ячейки: на странице Б продолжение начинается с маркера."""
    out = []
    for g in grids:
        for t in g["tables"]:
            for p in t["parts"]:
                for k in range(1, len(p["rows"])):
                    for j, c in enumerate(p["rows"][k]):
                        full = flat(c["text"])
                        for m in LIST.finditer(full):
                            a, b = full[:m.start()], full[m.end():]
                            if min(len(a), len(b)) < 12:
                                continue
                            heads = [dict(z) for z in p["rows"][k]]
                            row_b = [dict(z, text="") for z in p["rows"][k]]
                            heads[j]["text"], row_b[j]["text"] = a, b
                            ex = example(p["rows"][:k] + [heads], row_b, "split", [c["col_from"] + 1], source="variant",
                                         book=g["book"], pages=[p["page"], p["page"] + 1], hard=True, swapped=True)
                            ex["cells"] = keys(full)
                            out.append(ex)
    rnd.shuffle(out)
    out.sort(key=lambda x: not re.search(r"\] [●•▪] ", x["messages"][0]["content"].split("первая строка:")[1]))   # сначала точки-маркеры
    return out


def rare_new_rows(grids, rnd):
    """Настоящие границы между строками: под объединённой ячейкой или перед строкой с маркером."""
    out = []
    for g in grids:
        for t in g["tables"]:
            for p in t["parts"]:
                for k in range(1, len(p["rows"])):
                    row = spanned_row(p["rows"], k)
                    texts = [flat(c["text"]) for c in ordered(row) if flat(c["text"])]
                    if not texts or any(re.match(r"[а-яё]{3,}", z) for z in texts):
                        continue
                    ex = example(p["rows"][:k], row, "new_row", [], source="variant", book=g["book"],
                                 pages=[p["page"], p["page"] + 1], hard=True, swapped=True)
                    ex["cells"] = keys(*(c["text"] for c in row))
                    out.append(ex)
    rnd.shuffle(out)
    return out


def main():
    grids = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(GRID.glob("*.json"))]
    vocab = vocabulary(grids)
    test = [json.loads(l) for l in (DATA / "v5_test.jsonl").read_text(encoding="utf-8").splitlines()]
    seen = {x["messages"][0]["content"] for x in test}
    seams = {lines(x) for x in test}
    test_seams = [seam(x) for x in test]
    test_rows = {s.split("#")[1] for s in test_seams}
    accepted = {"split": [], "new_row": []}
    rnd = random.Random(6)

    def fresh(x):
        key = x["messages"][0]["content"]
        if key in seen or lines(x) in seams or hidden_continuation(x) or (answer(x)["answer"] == "split" and between_sentences(x)):
            return False
        s, kind = seam(x), answer(x)["answer"]
        if s.split("#")[1] in test_rows or any(near(s, t) for t in test_seams):
            return False                                   # почти повтор проверочного стыка
        if sum(near(s, t) for t in accepted[kind]) >= NEAR_CAP:
            return False                                   # уже есть два почти таких же
        accepted[kind].append(s)
        seen.add(key)
        return True

    is_test = lambda g: unicodedata.normalize("NFC", g["book"]).startswith(TEST_BOOKS)
    donors = mixed_breaks([g for g in grids if not is_test(g)], random.Random(7), source="variant", hard=True, swapped=True)
    test_cells = {k for g in grids if is_test(g) for t in g["tables"] for p in t["parts"] for r in p["rows"] for k in keys(*(c["text"] for c in r))}
    seen_cells = collections.Counter()
    real, variants, stats, cases = [], [], {}, []
    for g in grids:
        book = g["book"]
        if is_test(g):
            continue
        labels = {tuple(r["pages"]): r for r in json.loads((DATA / f"{book}.json").read_text(encoding="utf-8"))["real"]
                  if r["kind"] == "joint" and r["label"] is not None and not r.get("skip")}
        for t in g["tables"]:
            for pa, pb in zip(t["parts"], t["parts"][1:]):
                r = labels.get((pa["page"], pb["page"]))
                if not r or (r["label"] != r["rule"] and not r.get("verified")):
                    continue
                first_b = pb["rows"][0]
                old = sorted(r["first"], key=lambda c: c["bbox"][0])
                cols = [ordered(first_b)[i]["col_from"] + 1 for i, c in enumerate(old) if c["col"] in set(r["cols"])] if r["label"] == "split" else []
                base = example(pa["rows"], first_b, r["label"], cols, source="real", book=book, pages=r["pages"])
                if cols:
                    full = []
                    for col in cols:
                        tail = next((flat(c["text"]) for row in reversed(pa["rows"]) for c in row if c["col_from"] < col <= c["col_to"] and flat(c["text"])), "")
                        head = next((flat(c["text"]) for c in first_b if c["col_from"] + 1 == col), "")
                        full.append(glue(tail, head, vocab))
                    base["cells"] = keys(*full)
                else:
                    base["cells"] = keys(*(c["text"] for c in first_b))
                seen.add(base["messages"][0]["content"])
                seen_cells.update(base["cells"])
                real.append(base)
                cases.append((g, t, pa, r, first_b, cols))

    def take(got, made, limit, donor=False):
        for x in made:
            if len(got) >= limit:
                break
            full = [seen_cells[k] >= USE or (donor and k in test_cells) for k in x["cells"]]
            used = any(full)
            if not used and fresh(x):
                got.append(x)
                seen_cells.update(x["cells"])

    for g, t, pa, r, first_b, cols in cases:
        book = g["book"]
        mixed = bool(cols) and any(flat(c["text"]) and c["col_from"] + 1 not in cols for c in first_b)
        empty_first = not any(c["col_from"] == 0 and flat(c["text"]) for c in first_b) and any(flat(c["text"]) for c in first_b)
        hard = mixed or (empty_first and len(t["grid"]) > 2 and r["label"] == "new_row")
        n = HARD if hard else SIMPLE
        meta = dict(source="variant", book=book, pages=r["pages"], hard=hard)
        got = []
        if r["label"] == "split":
            take(got, split_variants(pa["rows"], first_b, cols, n * 10, rnd, vocab, meta), KEEP)
            if mixed:                                             # остальные — на других строках
                take(got, donors, n, donor=True)
            else:
                kind = start_class(flat(next(c for c in first_b if c["col_from"] + 1 == cols[0])["text"]))
                train_grids = [h for h in grids if not is_test(h)]
                take(got, split_donors(train_grids, len(cols), kind, rnd), n, donor=True)
        else:
            take(got, new_row_variants(t, g["tables"], first_b, n, rnd, meta), n)
        variants += got
        stats[(book, tuple(r["pages"]))] = (r["label"], hard, len(got))

    train_grids = [h for h in grids if not is_test(h)]
    new_rows = rare_new_rows(train_grids, rnd)
    sources = {
        "split: продолжение с маркера": list_splits(train_grids, rnd),
        "new_row: начинается с маркера": new_rows,
        "new_row: первая колонка пустая": new_rows,
        "split: 3+ ячейки": split_donors(train_grids, 3, "lower", rnd) + split_donors(train_grids, 4, "lower", rnd),
        "split: продолжение с заглавной": split_donors(train_grids, 1, "upper", rnd) + split_donors(train_grids, 2, "upper", rnd),
        "объединённая ячейка выше": split_donors(train_grids, 1, "lower", rnd) + split_donors(train_grids, 2, "lower", rnd) + new_rows,
    }
    count = collections.Counter(k for x in real + variants for k in features(x))
    for name, pool_ in sources.items():
        for x in pool_:
            if count[name] >= RARE:
                break
            got = []
            if name in features(x):
                take(got, [dict(x, hard=True)], 1, donor=True)
            for y in got:
                variants.append(y)
                count.update(features(y))
    print("редкие виды после добора:", ", ".join(f"{k} — {count[k]}" for k in sources))

    train_seams = [seam(x) for x in real + variants]
    mixed_test, taken = [], []
    for x in mixed_breaks([g for g in grids if is_test(g)], random.Random(8), source="mixed_test", group="смешанные"):
        s = seam(x)
        if len(mixed_test) < MIXED_TEST and not between_sentences(x) and not any(near(s, t) for t in train_seams + taken):
            mixed_test.append(x)
            taken.append(s)
    (DATA / "v6_mixed_test.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in mixed_test) + "\n", encoding="utf-8")
    print(f"v6_mixed_test: {len(mixed_test)} смешанных разрывов на таблицах проверочных книг")

    pool = {k: [x for x in variants if answer(x)["answer"] == k] for k in ("split", "new_row")}
    total = {k: len(v) + sum(answer(x)["answer"] == k for x in real) for k, v in pool.items()}
    big = max(total, key=total.get)
    extra = total[big] - min(total.values())
    simple = [i for i, x in enumerate(pool[big]) if not x["hard"] and not features(x)]
    drop = set(rnd.sample(simple, min(extra, len(simple))))      # лишнее убираем только из простых
    train = real + [x for k, v in pool.items() for i, x in enumerate(v) if not (k == big and i in drop)]
    rnd.shuffle(train)

    (DATA / "v6_train.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in train) + "\n", encoding="utf-8")
    for name in ("test", "all_real"):
        shutil.copyfile(DATA / f"v5_{name}.jsonl", DATA / f"v6_{name}.jsonl")
    k = [answer(x)["answer"] for x in train]
    print(f"v6_train: {len(train)} (настоящих {len(real)}, вариантов {len(train) - len(real)}); split {k.count('split')}, new_row {k.count('new_row')}; "
          f"разных запросов {len({x['messages'][0]['content'] for x in train})}")
    print(f"сложных стыков {sum(h for _, h, _ in stats.values())}; без единого варианта: {sum(n == 0 for _, _, n in stats.values())} из {len(stats)}")
    for (book, pages), (label, hard, n) in stats.items():
        if hard or n == 0:
            print(f"  {'сложный' if hard else 'пустой '} {book[:28]:28} {pages[0]}>{pages[1]} {label:7} вариантов {n}")


if __name__ == "__main__":
    main()
