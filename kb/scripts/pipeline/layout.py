"""Где на странице PDF стоит каждый чанк: рамки строк для показа в интерфейсе и проверка, что текст чанка действительно есть в PDF.

Строки страниц берутся тем же sections.page_lines, из которого собраны разделы, поэтому сравнение идёт буква в букву
(без пробелов, знаков и дефисов переноса). Результат — final/layout.json:
    pages     размеры страниц            chunks    {id: {boxes: [[стр, x0, y0, x1, y1]], found: доля найденных букв}}
    objects   {id: [[стр, рамка]]}       headings  [{section, title, level, boxes}]
    lost      строки страниц, которых нет ни в одном чанке"""
import re

import pymupdf
import sections

LET = re.compile(r"[^0-9a-zа-я]+")
PM = re.compile(r"⟦p\d+⟧")
PUA = re.compile(r"[\ue000-\uf8ff\ufffd]")


def letters(t):
    return LET.sub("", t.lower().replace("ё", "е"))


class Stream:
    """Все строки книги одной строкой букв; по месту в ней восстанавливаются страница и рамка."""

    def __init__(self, doc):
        self.lines, self.first, buf, n = [], {}, [], 0
        for i in range(len(doc)):
            self.first[i + 1] = n
            got = []
            sections.page_lines(doc, i, got)
            for txt, box in got:
                a = letters(txt)
                if a:
                    self.lines.append((n, n + len(a), i + 1, box, txt)); buf.append(a); n += len(a)
        self.first[len(doc) + 1] = n
        self.text, self.used = "".join(buf), bytearray(n)

    def mark(self, a, b):
        self.used[a:b] = b"\1" * (b - a)

    def boxes(self, a, b):
        import bisect
        out, k = [], max(0, bisect.bisect_right(self.lines, (a, float("inf"))) - 1)
        while k < len(self.lines) and self.lines[k][0] < b:
            s, e, page, (x0, y0, x1, y1), _ = self.lines[k]
            u, v = max(a, s), min(b, e)
            if v > u:
                w = (x1 - x0) / (e - s)
                out.append([page, round(x0 + (u - s) * w, 1), round(y0, 1), round(x0 + (v - s) * w, 1), round(y1, 1)])
            k += 1
        return out

    def find(self, piece, lo, hi, cur):
        """Место куска между lo и hi: сначала после cur, потом с начала; если целиком нет — самые длинные совпавшие части."""
        for start in (max(lo, cur), lo):
            p = self.text.find(piece, start, hi)
            if p >= 0:
                return [(p, p + len(piece))]
        if len(piece) < 12:
            return []
        from difflib import SequenceMatcher
        m = SequenceMatcher(None, self.text[lo:hi], piece, autojunk=False)
        return [(lo + x.a, lo + x.a + x.size) for x in m.get_matching_blocks() if x.size >= 8]


def table_words(pdf, objs):
    """Слова PDF внутри рамок каждой таблицы и каждой области, рамку которой задал человек (box): по ним quality ищет потери."""
    doc, out = pymupdf.open(pdf), {}
    for oid, o in objs.items():
        parts = ([o["box"]] if o.get("box") else []) + list(o.get("parts") or [])[1 if o.get("box") else 0:]
        if parts and (o["type"] == "table" or o.get("box")):
            out[oid] = " ".join(w[4] for p, b in parts for w in doc[p - 1].get_text("words", clip=pymupdf.Rect(b)))
    return out


def build(pdf, all_sects, chunks, objs, exclude, skipped=()):
    doc = pymupdf.open(pdf)
    st = Stream(doc)
    res = {"pages": [[round(p.rect.width, 1), round(p.rect.height, 1)] for p in doc], "chunks": {}, "objects": {}, "headings": [], "lost": [],
           "skipped": sorted(skipped)}
    owner = {}
    for p, lst in exclude.items():
        cur = None
        for b, m in lst:
            cur = m.strip("[]") if m else None
            if cur in objs:
                owner.setdefault(cur, []).append([p + 1, *[round(v, 1) for v in b]])
    for oid, o in objs.items():                       # продолжения таблиц на следующих страницах
        for p, b in o.get("parts", []):
            if [p, *b] not in owner.get(oid, []) and not any(x[0] == p for x in owner.get(oid, [])):
                owner.setdefault(oid, []).append([p, *[round(v, 1) for v in b]])
    res["objects"] = owner
    for s in all_sects:
        head, title = letters(s["head"]), letters(s["path"][-1])
        lo, hi = st.first[s["page_from"]], st.first[min(s["page_from"] + 2, len(doc) + 1)]
        t, p = next(((x, k) for x in (head, title) if x for k in [st.text.find(x, lo, hi)] if k >= 0), ("", -1))
        if p >= 0:
            st.mark(p, p + len(t))
        if s["kind"] == "refs":                       # список литературы в чанки не идёт намеренно
            body = letters(PM.sub("", s.get("raw", s["text"])))
            k = st.text.find(body[:200], lo) if body else -1
            if k >= 0:
                st.mark(k, min(len(st.text), k + len(body)))
        res["headings"].append({"section": s["id"], "title": s["path"][-1], "level": len(s["path"]), "boxes": st.boxes(p, p + len(t)) if p >= 0 else []})
    cur = 0
    for c in chunks:
        if c["type"] != "text":
            pages = set(range(c["page"], c.get("page_end", c["page"]) + 1))
            res["chunks"][c["id"]] = {"boxes": [b for b in owner.get(c["object"], []) if b[0] in pages] or owner.get(c["object"], []), "found": 1.0}
            continue
        body = c.get("orig", c["text"]).partition("\n\n")[2]
        lo, hi = st.first[c["page"]], st.first[c.get("page_end", c["page"]) + 1]
        spans, total, got, begin = [], 0, 0, None
        for ln in body.split("\n"):
            a = letters(ln)
            if not a:
                continue
            total += len(a)
            for x, y in st.find(a, lo, hi, cur if begin is None else begin):
                spans.append((x, y)); got += y - x; begin = y; st.mark(x, y)
        if spans:
            cur = max(lo, spans[0][0])
        res["chunks"][c["id"]] = {"boxes": [b for x, y in spans for b in st.boxes(x, y)], "found": round(min(1, got / total), 3) if total else 1.0}
    live = {p for s in all_sects for p in range(s["page_from"], s["page_to"] + 1)}
    caps = [letters(o["title"] + (o.get("caption") or "") + o["text"][:3000]) for o in objs.values()]      # подпись стоит в самом объекте
    for a, b, page, box, txt in st.lines:
        if page in live and page not in res["skipped"] and b - a >= 6 and sum(st.used[a:b]) < 0.5 * (b - a) \
                and not any(st.text[a:b] in x for x in caps):
            res["lost"].append({"page": page, "text": txt, "box": [round(v, 1) for v in box]})
    return res
