"""Таблицы из PDF: только текст ячеек и их координаты. Модель не вызывается, смысл таблицы код не угадывает.

Запуск (нужен pymupdf):
    python scripts/tables/prepare_tables.py "путь/к/книге.pdf"
    python scripts/tables/prepare_tables.py книга.pdf --pages 160-200

Результат: work/tables_text/<книга>/
    t001_p106/table.txt     по ячейке: [x1 y1 x2 y2] и текст по абзацам (пункты перечня — отдельными строками)
    t001_p106/page_106.png  картинка этой части таблицы
    index.txt               список таблиц: номер, страницы, название

Таблица = область, обведённая линиями (в том числе из одного столбца). Берутся только таблицы, набранные текстом.
"""
import argparse, re, sys
from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/pipeline"))
import textfix  # noqa: F401,E402  (символьные знаки и подчёркнутые > <)


NO_CLIP = pymupdf.TEXTFLAGS_WORDS & ~pymupdf.TEXT_MEDIABOX_CLIP & ~getattr(pymupdf, "TEXT_CLIP", 0)
_words = {}


def page_words(page):
    """Все слова страницы целиком -> [(x0, cy, слово, точка, по которой слово относится к ячейке, x1)].
    Слово, выступающее за границу ячейки, на странице обрезано («индекс» виден как «екс»). Берём его полностью,
    а к ячейке относим по видимой части; полностью скрытое (в том числе под нижней границей) — туда же, куда предыдущее слово."""
    key = (page.parent.name, page.number)
    if key not in _words:
        seen = page.get_text("words")
        out, anchor = [], None
        for w in page.get_text("words", flags=NO_CLIP):
            cy = (w[1] + w[3]) / 2
            part = [v for v in seen if abs((v[1] + v[3]) / 2 - cy) < 3 and min(v[2], w[2]) - max(v[0], w[0]) > 0 and v[4] in w[4]]
            if part:
                anchor = ((min(v[0] for v in part) + max(v[2] for v in part)) / 2, cy)
            elif anchor is None:
                anchor = ((w[0] + w[2]) / 2, cy)
            out.append((w[0], cy, w[4], anchor, w[2]))
        _words[key] = out
    return _words[key]


SHORT_WORDS = set("и в с к у о а я не на по до за из от же ли бы то но их ее его или при для под над без как все так".split())
_vocab = {}


def vocabulary(doc):
    """Слова, встречающиеся в книге: по ним проверяется склейка разорванного слова."""
    if doc.name not in _vocab:
        _vocab[doc.name] = {w for page in doc for w in re.findall(r"[а-яёa-z]+", page.get_text().lower())}
    return _vocab[doc.name]


def broken_word(page, line, nxt, edge):
    """Слово шире ячейки Word режет без дефиса («имидазолиновы | х»): оно одно в строке, доходит до края,
    а продолжение со строчной. Склеиваем, если такое слово есть в книге или хвост — не самостоятельное слово."""
    if len(line) != 1 or edge - line[-1][1] >= 9:
        return False
    head, tail = re.search(r"[А-ЯЁа-яёA-Za-z]+$", line[-1][2]), re.match(r"[а-яёa-z]+", nxt[0][2])
    if not head or not tail:
        return False
    return (head[0] + tail[0]).lower() in vocabulary(page.parent) or (len(tail[0]) <= 2 and tail[0] not in SHORT_WORDS)


def new_item(line, nxt, bbox, edge):
    """Начинает ли следующая строка новый пункт перечня (а не перенесена по ширине)."""
    last, first = line[-1][2], nxt[0][2]
    if re.match(r"^(•|\uf0b7|o$)", first):
        return True
    if last.endswith((",", "(", "«", "-", "/")) or nxt[0][0] < bbox[0]:        # фраза не кончена; слово торчит из ячейки
        return False
    marker = re.match(r"^(-|–|—|\xad)", first)
    if marker and last.endswith((";", ".", ":", ")")):
        return True
    fits = line[-1][1] + 3 + (nxt[0][1] - nxt[0][0]) <= edge - 1               # слово влезало, но с новой строки = Enter
    return bool(fits and (marker or re.match(r"^[A-ZА-ЯЁ]", first) or last.endswith((";", "."))))


def column_edges(page, cells):
    """Где реально кончаются строки в каждой колонке: у текста бывает свой отступ справа, край ячейки тогда дальше."""
    edges = {}
    for *_, b in cells:
        ends = [x1 for _, _, _, (ax, ay), x1 in page_words(page) if b[0] <= ax <= b[2] and b[1] <= ay <= b[3] and x1 <= b[2]]
        key = (round(b[0]), round(b[2]))
        edges[key] = max(ends + [edges.get(key, 0)])
    return edges


def cell_text(page, bbox, edges=None):
    """Текст ячейки по абзацам: перенесённые по ширине строки соединены, каждый пункт перечня — отдельный элемент."""
    inside = sorted((cy, x0, x1, word) for x0, cy, word, (ax, ay), x1 in page_words(page)
                    if bbox[0] <= ax <= bbox[2] and bbox[1] <= ay <= bbox[3])
    lines = []
    for cy, x0, x1, word in inside:
        if lines and cy - lines[-1][0] < 4:
            lines[-1][1].append((x0, x1, word))
        else:
            lines.append((cy, [(x0, x1, word)]))
    lines = [sorted(words) for _, words in lines]
    if not lines:
        return []
    edge = bbox[2] - min(7, max(0, min(l[0][0] for l in lines) - bbox[0]))       # правый край текста = край минус поле
    column = (edges or {}).get((round(bbox[0]), round(bbox[2])))
    # замеру верим, только если он явно показывает отступ и строки в колонке длинные (по паре коротких слов край не понять)
    if column and edge - column > 9 and column - bbox[0] > 0.6 * (bbox[2] - bbox[0]):
        edge = column
    text = lambda l: " ".join(w for *_, w in l)
    out = [text(lines[0])]
    for line, nxt in zip(lines, lines[1:]):
        if broken_word(page, line, nxt, edge):
            out[-1] += text(nxt)
        elif new_item(line, nxt, bbox, edge):
            out.append(text(nxt))
        else:
            out[-1] += ("" if re.search(r"[а-яё]-$", out[-1]) and nxt[0][2][:1].islower() else " ") + text(nxt)
    return out


def show(text):
    """Абзацы ячейки в одну строку: пункты перечня разделяются «;»."""
    out = ""
    for part in text.split("\n"):
        if out:
            out += " " if out.endswith((";", ".", ":", ",")) else "; "
        out += part
    return out


def regions(page):
    """Области, обведённые линиями. Берутся и из одного столбца (find_tables их пропускает)."""
    drawn = [g for g in page.get_drawings() if not (g["type"] == "f" and g["fill"] and min(g["fill"]) > 0.98)]   # белые подложки под текстом
    out = [r for r in page.cluster_drawings(drawings=drawn, x_tolerance=3, y_tolerance=3) if r.width > 200 and r.height > 25] if drawn else []
    out = [r for r in out if page.get_text(clip=r).strip()]
    return sorted(out, key=lambda r: r.y0)


def _short_regions(page):
    drawn = [g for g in page.get_drawings() if not (g["type"] == "f" and g["fill"] and min(g["fill"]) > 0.98)]
    out = [r for r in page.cluster_drawings(drawings=drawn, x_tolerance=3, y_tolerance=3) if r.width > 200 and 10 < r.height <= 25] if drawn else []
    return [r for r in out if page.get_text(clip=r).strip()]


def edge_stubs(doc, p):
    """Куски таблиц ниже порога высоты regions (одна строка 10–25 pt): хвост таблицы вверху страницы или её начало внизу.
    Берутся, только если на соседней странице у этого края таблица той же ширины (±10 %): иначе это рамка вокруг текста."""
    page = doc[p - 1]
    H, out = page.rect.height, []
    same = lambda a, b: abs(a.width - b.width) / min(a.width, b.width) < 0.10
    for r in _short_regions(page):
        if r.y0 < 0.2 * H and p > 1:
            prev = doc[p - 2]
            rs = regions(prev)
            if rs and rs[-1].y1 > 0.75 * prev.rect.height and same(rs[-1], r):
                out.append(r)
        elif r.y1 > 0.8 * H and p < doc.page_count:
            nxt = doc[p]
            rs = regions(nxt)
            if rs and rs[0].y0 < 0.25 * nxt.rect.height and same(rs[0], r):
                out.append(r)
    return out


def line_positions(page, region, horizontal):
    pos = []
    for g in page.get_drawings():
        q = g["rect"]
        if horizontal and q.height < 2 and q.width > region.width * 0.8 and region.y0 - 3 <= q.y0 <= region.y1 + 3:
            pos.append(q.y0)
    pos = sorted(pos + [region.y0, region.y1])
    return [y for i, y in enumerate(pos) if i == 0 or y - pos[i - 1] > 6]


def cluster(values, tol=4):
    out = []
    for v in sorted(values):
        if not out or v - out[-1] > tol:
            out.append(v)
    return out


def region_cells(page, region):
    """-> [(row, col, rowspan, colspan, bbox)] для одной области."""
    # только настоящие линии: края цветных заливок и подложек за границы ячеек не принимаются
    found = page.find_tables(clip=region + (-3, -3, 3, 3), strategy="lines_strict").tables
    boxes = []
    if found:
        t = max(found, key=lambda t: pymupdf.Rect(t.bbox).get_area())
        tb = pymupdf.Rect(t.bbox)
        if tb.get_area() > 0.85 * region.get_area():
            boxes = [tuple(c) for c in t.cells if c]
        elif t.col_count > 1 and tb.width > 0.85 * region.width and tb.get_area() > 0.4 * region.get_area():
            # в область кроме таблицы попал блок примечаний: сетка берётся у таблицы, остаток — строкой на всю ширину
            boxes = [tuple(c) for c in t.cells if c]
            for a, b in ((region.y0, tb.y0), (tb.y1, region.y1)):
                if b - a > 8 and page.get_text(clip=pymupdf.Rect(region.x0, a, region.x1, b)).strip():
                    boxes.append((tb.x0, a, tb.x1, b))
    if not boxes:                                        # один столбец: строки по горизонтальным линиям
        ys = line_positions(page, region, True)
        boxes = [(region.x0, a, region.x1, b) for a, b in zip(ys, ys[1:])]
    xs = cluster([v for b in boxes for v in (b[0], b[2])])
    ys = cluster([v for b in boxes for v in (b[1], b[3])])
    near = lambda arr, v: min(range(len(arr)), key=lambda i: abs(arr[i] - v))
    out = []
    for b in boxes:
        r0, r1, c0, c1 = near(ys, b[1]), near(ys, b[3]), near(xs, b[0]), near(xs, b[2])
        out.append((r0, c0, max(1, r1 - r0), max(1, c1 - c0), b))
    return sorted(out, key=lambda c: (c[0], c[1]))


def text_between(page, y0, y1):
    """Текст страницы между высотами y0..y1 без номера страницы."""
    B = [b for b in page.get_text("blocks") if b[1] >= y0 - 1 and b[3] <= y1 + 1 and b[4].strip() and not b[4].strip().isdigit()]
    return " ".join(" ".join(b[4].split()) for b in sorted(B, key=lambda b: b[1]))


def find_tables_in_book(doc, first, last):
    """Список таблиц; каждая = список частей (номер страницы, область). Части соседних страниц объединяются,
    если под первой нет текста, над второй нет текста и совпадают левый и правый края."""
    tables, prev = [], None
    for p in range(first, last + 1):
        page = doc[p - 1]
        regs = regions(page)
        for k, r in enumerate(regs):
            joins = (k == 0 and prev and prev[0] == p - 1
                     and not text_between(doc[p - 2], prev[1].y1 + 2, doc[p - 2].rect.height)
                     and not text_between(page, 0, r.y0 - 2)
                     and abs(prev[1].x0 - r.x0) < 8 and abs(prev[1].x1 - r.x1) < 8)
            if joins:
                tables[-1].append((p, r))
            else:
                tables.append([(p, r)])
            prev = (p, r)
    return tables


CAPTION = re.compile(r"^\s*Таблица\s+[\wА-Яа-яЁё/.\-]*\d[\wА-Яа-яЁё/.\-]*\s*[.\-–—:]")


def caption_in(page, y0, y1):
    """Подпись «Таблица N. ...» среди последних строк текста между высотами y0..y1.
    Подписью считается строка, которая НАЧИНАЕТСЯ с «Таблица <номер>.» (упоминание «см. Таблица 5» в середине фразы не подходит);
    к ней присоединяются следующие строки до таблицы."""
    lines = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            top, bottom = l["bbox"][1], l["bbox"][3]
            text = " ".join("".join(sp["text"] for sp in l["spans"]).split())
            if top >= y0 - 1 and bottom <= y1 + 1 and text and not text.isdigit():
                lines.append((top, text))
    lines.sort()
    for i in range(len(lines) - 1, max(-1, len(lines) - 7), -1):      # последние 6 строк
        if CAPTION.match(lines[i][1]):
            return " ".join(t for _, t in lines[i:])[:300]
    return ""


def title_of(doc, p, region, top=None):
    """Название таблицы. top — высота первой строки ячеек: подпись может лежать внутри рамки, над ячейками."""
    page = doc[p - 1]
    above = [r for r in regions(page) if r.y1 < region.y0 - 2]
    found = caption_in(page, above[-1].y1 if above else 0, top if top is not None else region.y0)
    if not found and not above and p > 1:                       # название осталось внизу предыдущей страницы
        prev = doc[p - 2]
        rs = regions(prev)
        found = caption_in(prev, rs[-1].y1 if rs else prev.rect.height * 0.7, prev.rect.height)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--pages", help="диапазон, например 160-200 (по умолчанию вся книга)")
    ap.add_argument("--out", default=str(ROOT / "work" / "tables_text"))
    a = ap.parse_args()
    doc = pymupdf.open(a.pdf)
    first, last = map(int, a.pages.split("-")) if a.pages else (1, doc.page_count)
    out = Path(a.out) / Path(a.pdf).stem
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for n, parts in enumerate(find_tables_in_book(doc, first, last), 1):
        name = f"t{n:03d}_p{parts[0][0]}"
        d = out / name
        d.mkdir(exist_ok=True)
        title = title_of(doc, *parts[0])
        text = [title or "(без названия)"]
        for p, r in parts:
            page = doc[p - 1]
            page.get_pixmap(clip=r + (-4, -4, 4, 4), dpi=150).save(d / f"page_{p}.png")
            text += ["", f"=== страница {p} ==="]
            cells = region_cells(page, r)
            edges = column_edges(page, cells)
            for *_, box in cells:
                lines = cell_text(page, box, edges)
                text.append("[" + " ".join(str(round(v)) for v in box) + "]" + ("" if lines else " (пусто)"))
                text += ["    " + l for l in lines]
        (d / "table.txt").write_text("\n".join(text) + "\n", encoding="utf-8-sig")
        index.append(f"{name:12} стр {[p for p, _ in parts]}  {title[:90]}")
    (out / "index.txt").write_text("\n".join(index) + "\n", encoding="utf-8-sig")
    print(f"таблиц: {len(index)} -> {out}")


if __name__ == "__main__":
    main()
