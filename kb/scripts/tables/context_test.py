"""Проба: локальная Qwen (Ollama) указывает, какие строки рядом с таблицей — название и сноски.
Модель отвечает ТОЛЬКО номерами строк; текст по номерам берёт код и складывает в один файл.
Запуск (из корня проекта): python scripts/tables/context_test.py "книга.pdf" 189 199 218 [--model имя]
Номера — страницы, где начинаются таблицы. Нужен заранее сделанный work/tables_grid/<книга>.json.
Результат: work/context_test/<книга>/p<стр>_<n>.txt и answers.json."""
import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carry_rule import assemble                      # noqa: E402
from prepare_tables import ROOT, region_cells       # noqa: E402

MODEL = "qwen3:4b-instruct-2507-q4_K_M"
BEFORE, AFTER = 30, 12                               # сколько строк текста показываем до и после таблицы
HEADING = re.compile(r"^(Таблица\s|Приложение\s|[АБВГ]-?\d[.\s]|\d{1,2}(\.\d+)+\.?\s)")

PROMPT = """Ты размечаешь страницу клинических рекомендаций. Ниже пронумерованные строки текста вокруг таблицы. Сама таблица показана меткой [ТАБЛИЦА], её начало приведено внутри метки.

{lines}

Найди:
1. "title" — номера строк НАЗВАНИЯ этой таблицы. Это строки прямо над таблицей: подпись «Таблица ...» (со всеми её продолжениями) или, если подписи нет, заголовок раздела, под которым стоит таблица. Служебные строки («Содержание:», «Ключ (интерпретация):») названием не являются.
2. "footnotes" — номера строк СНОСОК этой таблицы. Это строки прямо под таблицей: пояснения со значками (*, a, b, 1, 2), расшифровки сокращений вида «АД — артериальное давление; ...» (это тоже сноска, даже без значка), «Примечание:», ключ к баллам. Обычный текст книги и название следующей таблицы сноской не являются.

Если названия или сносок нет, верни пустой список. Ответь только JSON."""

SCHEMA = {"type": "object", "required": ["title", "footnotes"],
          "properties": {"title": {"type": "array", "items": {"type": "integer"}},
                         "footnotes": {"type": "array", "items": {"type": "integer"}}}}


def flat(text):
    return " ".join(text.split())


def lines_of(page):
    """Строки страницы; куски одной строки (растянутые пробелы) склеены."""
    raw = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(s["text"] for s in line["spans"])
            if text.strip():
                raw.append([line["bbox"][1], line["bbox"][3], line["bbox"][0], text])
    raw.sort(key=lambda r: ((r[0] + r[1]) / 2, r[2]))
    out = []
    for r in raw:
        if out and abs((r[0] + r[1]) / 2 - (out[-1][0] + out[-1][1]) / 2) < 4:
            out[-1][3] += " " + r[3]
        else:
            out.append(r[:])
    return [(r[0], r[1], flat(r[3])) for r in out if not r[3].strip().isdigit()]


def areas(doc, grid, page):
    """Высоты (верх, низ) самих ячеек всех таблиц страницы."""
    out = []
    for t in grid["tables"]:
        for part in t["parts"]:
            if part["page"] == page:
                region = pymupdf.Rect(part["bbox"])
                cells = region_cells(doc[page - 1], region)
                out.append((min([c[4][1] for c in cells], default=region.y0),
                            max([c[4][3] for c in cells], default=region.y1)))
    return sorted(out)


def free_lines(doc, grid, page, low=0, high=1e9):
    """Строки вне таблиц между высотами low..high (по середине строки)."""
    boxes = areas(doc, grid, page)
    return [t for top, bottom, t in lines_of(doc[page - 1])
            if low <= (top + bottom) / 2 <= high and not any(a - 1 <= (top + bottom) / 2 <= b + 1 for a, b in boxes)]


def context(doc, grid, table):
    """Только строки между соседними таблицами: чужие подписи и сноски модели не показываем (проверено: так точнее всего)."""
    first, last = table["pages"][0], table["pages"][-1]
    boxes = areas(doc, grid, first)
    top = min(a for a, _ in boxes if a >= table["parts"][0]["bbox"][1] - 5)
    above = free_lines(doc, grid, first, max([b for a, b in boxes if b <= top - 2] or [0]), top)
    if first > 1 and not any(HEADING.match(t) for t in above) and not any(b <= top - 2 for _, b in boxes):   # начало названия на прошлой странице
        prev = areas(doc, grid, first - 1)
        above = free_lines(doc, grid, first - 1, max([b for _, b in prev] or [0])) + above
    boxes = areas(doc, grid, last)
    region = table["parts"][-1]["bbox"]
    bottom = max([b for a, b in boxes if a <= region[3]] or [region[3]])
    nxt = min([a for a, _ in boxes if a >= bottom + 2] or [1e9])
    below = free_lines(doc, grid, last, bottom, nxt)
    if len(below) < 2 and nxt == 1e9 and last < doc.page_count:                     # сноски ушли на следующую страницу
        after = areas(doc, grid, last + 1)
        below += free_lines(doc, grid, last + 1, 0, min([a for a, _ in after] or [1e9]))
    return above[-BEFORE:], below[:AFTER]


def rows_text(rows):
    return [" | ".join(flat(c["text"]) for c in row if c["text"].strip()) for row in rows]


def ask(model, prompt):
    body = {"model": model, "stream": False, "format": SCHEMA, "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 200},
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(json.loads(urllib.request.urlopen(req, timeout=900).read())["message"]["content"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("pages", type=int, nargs="+")
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    book = Path(a.pdf).stem
    doc = pymupdf.open(a.pdf)
    grid = json.loads((ROOT / "work" / "tables_grid" / f"{book}.json").read_text(encoding="utf-8"))
    joints = ROOT / "work" / "joints_data" / f"{book}.json"
    labels = {tuple(r["pages"]): r["label"] for r in json.loads(joints.read_text(encoding="utf-8"))["real"]
              if r["kind"] == "joint" and r["label"]} if joints.exists() else {}
    out = ROOT / "work" / "context_test" / book
    out.mkdir(parents=True, exist_ok=True)
    answers, seen = [], {}
    for table in grid["tables"]:
        page = table["pages"][0]
        if page not in a.pages:
            continue
        seen[page] = seen.get(page, 0) + 1
        name = f"p{page}_{seen[page]}"
        above, below = context(doc, grid, table)
        rows = assemble(table["parts"], labels)
        head = " / ".join(rows_text(rows[:2]))[:200]
        numbered = [f"{i}. {t}" for i, t in enumerate(above, 1)]
        numbered.append(f"[ТАБЛИЦА: {head} …]")
        numbered += [f"{i}. {t}" for i, t in enumerate(below, len(above) + 1)]
        all_lines = above + below
        start = time.time()
        got = ask(a.model, PROMPT.format(lines="\n".join(numbered)))
        seconds = round(time.time() - start, 1)
        # код проверяет номера: название только над таблицей, сноски только под ней
        title = sorted({n for n in got.get("title", []) if 1 <= n <= len(above)})
        notes = sorted({n for n in got.get("footnotes", []) if len(above) < n <= len(all_lines)})
        dropped = sorted(set(got.get("title", [])) - set(title)) + sorted(set(got.get("footnotes", [])) - set(notes))
        if title:                                     # название идёт от найденной строки до самой таблицы
            title = list(range(title[0], len(above) + 1))
        for n in list(notes):                         # сноска продолжается, пока строка не кончилась точкой
            while n < len(all_lines) and not all_lines[n - 1].rstrip().endswith((".", ":", "]")) and not HEADING.match(all_lines[n]):
                n += 1
                notes = sorted(set(notes) | {n})
        text = ["ИСТОЧНИК: " + f"{book}, стр. {table['pages'][0]}–{table['pages'][-1]}", "", "НАЗВАНИЕ:",
                " ".join(all_lines[n - 1] for n in title) or "(не найдено)", "", "ТАБЛИЦА:", *rows_text(rows)]
        if notes:
            text += ["", "СНОСКИ:", *[all_lines[n - 1] for n in notes]]
        (out / f"{name}.txt").write_text("\n".join(text), encoding="utf-8")
        answers.append({"table": name, "title": title, "footnotes": notes, "dropped": dropped, "seconds": seconds, "lines": numbered})
        print(f"\n=== {name} ({seconds} с){' | отброшены номера ' + str(dropped) if dropped else ''}")
        print("  НАЗВАНИЕ:", re.sub(r"\s+", " ", " ".join(all_lines[n - 1] for n in title))[:220] or "—")
        print("  СНОСКИ:", *([f"\n    {all_lines[n - 1][:110]}" for n in notes] or ["—"]))
    (out / "answers.json").write_text(json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
