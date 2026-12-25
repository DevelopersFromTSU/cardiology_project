"""JSON по страницам -> пометки разрывов таблиц -> склейка таблиц.

Запуск (нужен pymupdf):
    python scripts/tables/join_tables.py "путь/к/книге.pdf"                без модели
    python scripts/tables/join_tables.py книга.pdf --model ИМЯ             стыки решает модель из Ollama

Результат: work/tables_json/<книга>/
    pages/page_N.json   блоки страницы по порядку: text или table (с пометками continues_prev / continues_next)
    joints.json         все стыки: три строки и ответ
    tables.json, tables.txt   собранные таблицы
    tables/tNNN_pA-B/   части таблицы до склейки (part_N.json, page_N.png) — вход для restore_llm.py

Без модели разорванную ячейку сшивает код (is_continuation). Где первая колонка пуста, а признаков продолжения нет,
строки не сливаются и остаётся отметка «разрыв страницы».
С моделью она только выбирает один из трёх ответов, текст ячеек не переписывает.
Проверено: qwen3-vl:4b-instruct для этого не годится (почти всегда отвечает «продолжение»).
"""
import argparse, json, re, shutil, urllib.request
from pathlib import Path
import pymupdf
from prepare_tables import ROOT, cell_text, column_edges, edge_stubs, regions, region_cells, show, title_of
from restore_llm import joint, unfinished

PROMPT = """Таблица из клинических рекомендаций могла разорваться на границе двух страниц. Тебе даны три строки; ячейки строки разделены знаком |.

Первая строка таблицы на странице А (часто это названия колонок):
{head}

Последняя строка на странице А:
{last}

Первая строка в начале страницы Б:
{first}

Выбери один ответ:
"continuation" - первая строка страницы Б дописывает последнюю строку страницы А (оборванная фраза, пустая первая ячейка, текст начинается с середины предложения);
"new_row" - это та же таблица, но уже следующая, отдельная строка;
"new_table" - это другая таблица (другая тема, другое устройство колонок).
Ответь только JSON: {{"answer": "..."}}
"""


BREAK = [{"col": 0, "rowspan": 1, "colspan": 1, "bbox": [0, 0, 0, 0], "text": "--- разрыв страницы ---"}]


def page_blocks(doc, p):
    """Блоки страницы сверху вниз. Текст внутри таблиц в обычный текст не попадает."""
    page = doc[p - 1]
    regs = sorted(regions(page) + edge_stubs(doc, p), key=lambda r: r.y0)    # + однострочные куски таблиц у края страницы
    blocks = []
    for r in regs:
        rows = {}
        cells = region_cells(page, r)
        edges = column_edges(page, cells)
        for row, col, rs, cs, box in cells:
            rows.setdefault(row, []).append({"col": col, "rowspan": rs, "colspan": cs, "bbox": [round(v, 1) for v in box],
                                             "text": "\n".join(cell_text(page, box, edges))})
        blocks.append((r.y0, {"type": "table", "title": title_of(doc, p, r, min((box[1] for _, _, _, _, box in cells), default=r.y0)), "bbox": [round(v, 1) for v in r], "rows": [rows[k] for k in sorted(rows)]}))
    for b in page.get_text("blocks"):
        center = pymupdf.Point((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        if b[4].strip() and not b[4].strip().isdigit() and not any(r.contains(center) for r in regs):
            blocks.append((b[1], {"type": "text", "text": b[4].strip()}))
    return [b for _, b in sorted(blocks, key=lambda x: x[0])]


def mark_breaks(pages):
    """Стык: страница кончается таблицей, а следующая с таблицы начинается."""
    for p, blocks in pages.items():
        nxt = pages.get(p + 1)
        if blocks and nxt and blocks[-1]["type"] == "table" and nxt[0]["type"] == "table":
            blocks[-1]["continues_next"] = True
            nxt[0]["continues_prev"] = True


def line(row):
    return " | ".join(show(c["text"]) or "(пусто)" for c in row)


def ask(model, head, last, first):
    body = {"model": model, "stream": False, "think": False, "format": "json",
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 50},
            "messages": [{"role": "user", "content": PROMPT.format(head=line(head), last=line(last), first=line(first))}]}
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    text = json.loads(urllib.request.urlopen(req, timeout=600).read())["message"]["content"]
    m = re.search(r"continuation|new_row|new_table", text)
    return m.group(0) if m else "?"


def above(rows, cell):
    """Ячейка той же колонки (перекрытие по x) в самой нижней строке, где она есть."""
    for row in reversed(rows):
        over = lambda t: min(t["bbox"][2], cell["bbox"][2]) - max(t["bbox"][0], cell["bbox"][0])
        found = [t for t in row if over(t) > 5]
        if found:
            return max(found, key=over)
    return None


def is_continuation(rows, first):
    """Первая строка новой страницы дописывает последнюю строку предыдущей?
    Нужны оба признака: первая колонка пуста (или начинается со строчной) и текст по виду не начат заново."""
    head = first[0]["text"].strip()
    if head.startswith("["):                                     # на новой страницу уехала только ссылка из названия
        return True
    for c in first:                                              # фраза в той же колонке оборвана на союзе, запятой...
        prev = above(rows, c) if c["text"].strip() else None
        if prev and unfinished(prev["text"]):
            return True
    if len(first) > 1 and head and not head[:1].islower():
        return False
    for c in first:
        text = c["text"].strip()
        if not text:
            continue
        prev = above(rows, c)
        tail = prev["text"].rstrip() if prev else ""
        if text[:1].islower() or tail.endswith((",", ":", "-")):
            return True
        if len(first) > 1 and text.startswith(("-", "–", "•")):     # следующий пункт перечня в той же ячейке
            return True
    return False


def glue(rows, part, answer):
    """Добавить строки следующей страницы; при continuation первую дописать в ячейки тех же колонок."""
    if answer != "continuation":
        return rows + part
    rows = [[dict(c) for c in row] for row in rows]
    for c in part[0]:
        target = above(rows, c) if c["text"] else None
        if target:
            target["text"] = (target["text"] + joint(target["text"], c["text"]) + c["text"]).strip()
    return rows + part[1:]


def save_parts(doc, folder, tables):
    """Папка на таблицу: каждая часть как есть (до склейки) с номерами ячеек и картинкой."""
    answers = {}                                                # ответы модели переживают повторную сборку
    if folder.exists():
        answers = {f.relative_to(folder): f.read_bytes() for f in folder.glob("*/answer_*.json")}
        shutil.rmtree(folder)
    for n, t in enumerate(tables, 1):
        d = folder / f"t{n:03d}_p{t['pages'][0]}" if len(t["pages"]) == 1 else folder / f"t{n:03d}_p{t['pages'][0]}-{t['pages'][-1]}"
        d.mkdir(parents=True)
        for p, b in t["raw"]:
            rows = [[{"id": f"p{p}r{i}c{c['col']}", **c} for c in row] for i, row in enumerate(b["rows"])]
            (d / f"part_{p}.json").write_text(json.dumps({"page": p, "title": t["title"], "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
            doc[p - 1].get_pixmap(clip=pymupdf.Rect(b["bbox"]) + (-4, -4, 4, 4), dpi=130).save(d / f"page_{p}.png")
        for rel, data in answers.items():
            if rel.parent.name == d.name:
                (d / rel.name).write_bytes(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--model", help="модель Ollama для стыков; без неё решает код")
    ap.add_argument("--out", default=str(ROOT / "work" / "tables_json"))
    a = ap.parse_args()
    doc = pymupdf.open(a.pdf)
    out = Path(a.out) / Path(a.pdf).stem
    (out / "pages").mkdir(parents=True, exist_ok=True)
    pages = {p: page_blocks(doc, p) for p in range(1, doc.page_count + 1)}
    mark_breaks(pages)
    for p, blocks in pages.items():
        (out / "pages" / f"page_{p}.json").write_text(json.dumps({"page": p, "blocks": blocks}, ensure_ascii=False, indent=1), encoding="utf-8")

    tables, joints, current = [], [], None
    for p, blocks in pages.items():
        for b in blocks:
            if b["type"] != "table":
                continue
            joined, answer = False, None
            if b.get("continues_prev") and current:
                head, last, first = current["part"][0], current["rows"][-1], b["rows"][0]
                if a.model:
                    answer = ask(a.model, head, last, first)
                    joined = answer in ("continuation", "new_row")
                else:                                       # подпись «Таблица ...» внутри рамки = началась новая
                    joined = not line(first).startswith("Таблица")
                    if joined:
                        answer = "continuation" if is_continuation(current["rows"], first) else "new_row"
                joints.append({"pages": [p - 1, p], "head": line(head), "last": line(last), "first": line(first), "answer": answer})
            if joined:
                if not a.model and answer == "new_row" and len(b["rows"][0]) > 1 and not b["rows"][0][0]["text"]:
                    current["rows"] = current["rows"] + [BREAK] + b["rows"]     # сомнительно: оставить отметку
                else:
                    current["rows"] = glue(current["rows"], b["rows"], answer)
                current["pages"].append(p)
                current["raw"].append((p, b))
                current["part"] = b["rows"]
            else:
                current = {"title": b["title"], "pages": [p], "rows": b["rows"], "part": b["rows"], "raw": [(p, b)]}
                tables.append(current)
    save_parts(doc, out / "tables", tables)
    for t in tables:
        del t["part"], t["raw"]
    (out / "joints.json").write_text(json.dumps(joints, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "tables.json").write_text(json.dumps(tables, ensure_ascii=False, indent=1), encoding="utf-8")
    txt = []
    for t in tables:
        txt += ["", f"=== {t['title'] or '(без названия)'}  [стр. {', '.join(map(str, t['pages']))}]"] + [line(r) for r in t["rows"]]
    (out / "tables.txt").write_text("\n".join(txt) + "\n", encoding="utf-8-sig")
    print(f"стыков {len(joints)}, таблиц {len(tables)} -> {out}")


if __name__ == "__main__":
    main()
