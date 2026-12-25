"""Стык таблицы: какие ячейки первой строки страницы Б дописывают ячейки над ними на странице А (решение по колонкам).

Подход MinerU-Popo: ответ — список 0/1 на каждую ячейку первой строки Б слева направо, 1 = ячейка разрезана границей
страницы и её текст дописывается в ячейку над ней, 0 = своё содержимое. Отсюда тип стыка:
  split   — все непустые ячейки 1: первая строка Б — та же строка, что последняя на А;
  new_row — все 0: Б начинается новой строкой (объединённая сверху ячейка, под которой пусто, протягивается вниз — carry);
  mixed   — часть 1, часть 0: продолжается только текст объединённой сверху ячейки (rowspan > 1), остальное — новая строка.

Решает код, без модели (признаки подобраны на 131 размеченном стыке 10 книг):
  - строка продолжается: первая колонка Б пуста, а над ней на А заполненная ячейка последней строки;
  - ячейка Б начинается со строчной буквы, со скобки, ссылки «[», знака «+ …», запятой; над ней оборванная фраза;
    она продолжает перечень той же ячейки (пункт «-», «•», а в ячейке над ней такие пункты уже есть).
  - если первая колонка Б заполнена с заглавной (новая строка по виду), строчные буквы засчитываются, только когда они
    больше чем в половине остальных непустых ячеек: «нет», «да» в колонке значений — не продолжение.

    python scripts/tables/joint_cells.py        # проверка на размеченных стыках work/pipeline/*/joints.json
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/tables"))
from restore_llm import unfinished  # noqa: E402

BULLET = "-–—•●▪"


def flat(s):
    return " ".join((s or "").split())


def ordered(row):
    return sorted(row, key=lambda c: c["col_from"])


def above(rows, c):
    """Ячейка А над ячейкой Б: колонки пересекаются и ячейка доходит до низа части (с учётом rowspan). -> (строка, ячейка)"""
    for i in range(len(rows) - 1, -1, -1):
        for a in rows[i]:
            if min(a["col_to"], c["col_to"]) - max(a["col_from"], c["col_from"]) > 0 and i + a["rowspan"] >= len(rows):
                return i, a
    return None, None


def repeated_header(head_rows, rows_b, max_rows=5):
    """Сколько первых строк части Б повторяют шапку таблицы (первые строки первой части): те же колонки, rowspan и текст
    без учёта пробелов — как detect_table_headers у MinerU-Popo. Такие строки при склейке выбрасываются."""
    sig = lambda r: [(c["col_from"], c["col_to"], c["rowspan"], re.sub(r"\s+", "", c["text"]).lower()) for c in ordered(r)]
    h = 0
    while h < min(max_rows, len(head_rows), len(rows_b) - 1) and sig(head_rows[h]) == sig(rows_b[h]):
        h += 1
    return h


def cell_signal(a_text, b_text):
    """Признаки того, что текст ячейки Б — хвост ячейки А над ней."""
    s = set()
    if not b_text:
        return s
    if b_text[0].islower():
        s.add("lower")
    if b_text[0] in "(),;[" or (b_text[0] == "+" and len(b_text) > 3):
        s.add("punct")
    if a_text and unfinished(a_text):
        s.add("unfinished")
    if b_text[0] in BULLET and a_text and any(ln.strip()[:1] == b_text[0] for ln in re.split(r"\n|(?<=\s)(?=[-–—•●▪]\s?\S)", a_text)[1:]):
        s.add("list")
    return s


def decide_cells(rows_a, row_b):
    """-> (cells, answer, reasons): cells — 0/1 на каждую ячейку первой строки Б слева направо."""
    B = ordered(row_b)
    info = []
    for c in B:
        i, a = above(rows_a, c)
        at, bt = flat(a["text"]) if a else "", flat(c["text"])
        info.append((c, i, a, cell_signal(at, bt) if a else set(), bt))
    nonempty = [x for x in info if x[4]]
    reasons = set()
    key = next((x for x in info if x[0]["col_from"] == 0), None)
    if key and not key[4] and nonempty:
        _, i, a, _, _ = key
        if a and flat(a["text"]) and a["rowspan"] == 1 and i == len(rows_a) - 1:
            reasons.add("key_empty")
    key_new = bool(key and key[4] and key[4][0].isupper())           # первая колонка Б заполнена: по виду новая строка
    rest = [x for x in nonempty if x is not key]
    for x in nonempty:
        sig = set(x[3])
        if key_new and "lower" in sig and sum("lower" in y[3] for y in rest) * 2 <= len(rest):
            sig.discard("lower")
        reasons |= sig
    spans = lambda x: x[2] is not None and (x[2]["rowspan"] > 1 or x[1] < len(rows_a) - 1)    # ячейка А растянута сверху
    cont = [x for x in nonempty if x[3] and spans(x)]
    fresh = [x for x in nonempty if not x[3] and x[2] is not None and not spans(x)]
    if cont and fresh and "key_empty" not in reasons:
        # продолжается только текст объединённой сверху ячейки, в остальных колонках — новая строка
        return [1 if x in cont else 0 for x in info], "mixed", sorted(reasons)
    if reasons and not key_new:
        return [1] * len(B), "split", sorted(reasons)
    if key_new and "lower" in reasons:                               # строчные в большинстве ячеек: строка продолжается
        return [1] * len(B), "split", sorted(reasons)
    return [0] * len(B), "new_row", sorted(reasons)


def doubts(rows_a, row_b, answer, reasons):
    """Почему решение по стыку может быть неверным -> список пояснений (пусто — уверены). Каждое даёт пометку «проверить».
    Условия выбраны так, чтобы помечать слабые и противоречивые случаи, а не каждую новую строку: на 10 книгах — 8 стыков из 138,
    в том числе единственный, где код разошёлся с разметкой."""
    B = ordered(row_b)
    out = []
    key = next((c for c in B if c["col_from"] == 0), None)
    kt = flat(key["text"]) if key else ""
    lower = sum(flat(c["text"])[:1].islower() for c in B)
    if answer == "mixed":
        out.append("дописана только объединённая сверху ячейка, остальное — новая строка (редкий случай)")
    elif answer == "split" and set(reasons) <= {"unfinished"}:
        out.append("склеено только потому, что фраза в ячейке над ней оборвана")
    elif answer == "split" and set(reasons) == {"lower"} and lower <= 1:
        out.append("склеено по одной ячейке, начинающейся со строчной буквы")
    elif answer == "new_row":
        if key is not None and not kt and any(flat(c["text"]) for c in B):
            out.append("первая колонка на новой странице пуста, но признаков продолжения строки нет")
        elif kt[:1].isdigit() and not re.match(r"\d+[.)]\s", kt + " "):
            _, a = above(rows_a, key)
            at = flat(a["text"]) if a else ""
            if re.search(r"[А-Яа-яЁё]", at) and re.search(r"\d\s*$", at):
                out.append("в ячейке над первой колонкой перечислены значения: возможно, это та же строка")
    return out


def answer_of(cells, row_b):
    """Тип стыка по списку ячеек (ответ модели в том же формате переводится так же)."""
    B = ordered(row_b)
    filled = [v for v, c in zip(cells, B) if flat(c["text"])]
    if filled and all(filled):
        return "split"
    return "mixed" if any(cells) else "new_row"


def evaluate():
    import collections
    conf, wrong = collections.Counter(), []
    for d in sorted((ROOT / "work/pipeline").iterdir()):
        if not (d / "grid.json").exists() or not (d / "joints.json").exists():
            continue
        grid = json.loads((d / "grid.json").read_text(encoding="utf-8"))
        for j in json.loads((d / "joints.json").read_text(encoding="utf-8")):
            if not j.get("gold"):
                continue
            parts = {p["page"]: p for p in grid[j["table"] - 1]["parts"]}
            cells, ans, why = decide_cells(parts[j["pages"][0]]["rows"], parts[j["pages"][1]]["rows"][0])
            row_ans = "new_row" if ans == "new_row" else "split" if ans == "split" else "mixed"
            conf[(j["gold"], row_ans)] += 1
            if row_ans != j["gold"]:
                wrong.append(f"{Path(d).name[:30]} стр. {j['pages']}: разметка {j['gold']}, код {ans} {cells} {why}")
    ok = sum(v for (g, a), v in conf.items() if g == a)
    print(f"Совпало с разметкой: {ok} из {sum(conf.values())}")
    print("Разметка → код:", dict(conf))
    print("\n".join(wrong))


if __name__ == "__main__":
    evaluate()
