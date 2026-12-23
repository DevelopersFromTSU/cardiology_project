"""Проверка готовой книги (после build_book.py): одинаковый набор метрик для любой книги.

    python scripts/pipeline/audit_book.py "<книга>.pdf" [--json]

Читает work/pipeline/<книга>/ (final/, grid.json, tables.json, figures.json) и сам PDF; ничего не меняет.
Метрики (всё в коротком виде, серьёзное отмечено «!»):
  текст    - строки обычного текста PDF, которых нет в итоге (кроме списка литературы)
  таблицы  - слова в рамках таблиц PDF, которых нет в таблицах итога
  чанки    - размеры, оторванные от пункта уровни доказательности, чанки со строчной буквы, просочившиеся заголовки
  рисунки  - количество, ошибки модели, тип"""
import collections, json, re, sys
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/pipeline"))
import assemble_book as ab
import sections

TOK = lambda t: re.findall(r"[А-Яа-яЁёA-Za-z]+|\d+(?:[.,]\d+)?", t.lower())
GRADE = re.compile(r"^[•\-–\s]*(ЕОК|ЕОАГ|УУР|\(УУР|УДД)")
body = lambda c: c["text"].split("\n\n", 1)[1] if "\n\n" in c["text"] else c["text"]


def audit(pdf):
    pdf = str(pdf)
    book = Path(pdf).stem
    out = ROOT / "work/pipeline" / book
    fin = out / "final"
    rd = lambda n: [json.loads(l) for l in (fin / n).read_text(encoding="utf-8").splitlines() if l.strip()]
    S, C, O = rd("sections.jsonl"), rd("chunks.jsonl"), rd("objects.jsonl")
    doc = fitz.open(pdf)
    res = {"book": book, "pages": len(doc), "pages_no_text": sum(len(p.get_text().strip()) < 50 for p in doc),
           "sections": len(S), "chunks": len(C), "objects": len(O)}
    # --- текст
    grid, tables, figures = ab.load(out)
    objs, exclude = ab.build_objects(grid, tables, figures)
    sections.EXCLUDE.clear(); sections.EXCLUDE.update(exclude); sections._EDGES.clear()
    ng = lambda t, n=3: {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}
    alltok = []
    for s in S:
        alltok += TOK(s["text"]) + TOK(" ".join(s["path"]))
    G3 = ng(alltok)
    pages = sorted({p for s in S for p in range(s["pages"][0], s["pages"][1] + 1)})
    lost, checked = [], 0
    for pn in pages:
        for ln in sections.page_lines(doc, pn - 1):
            t = TOK(ln)
            if ln.startswith("[[") or len(t) < 3:
                continue
            checked += 1
            if len(ng(t) & G3) / max(1, len(ng(t))) < 0.5:
                lost.append((pn, ln[:90]))
    res["text_lines"] = checked
    res["text_lost"] = len(lost)
    res["text_lost_pages"] = dict(collections.Counter(p for p, _ in lost).most_common(5))
    res["text_lost_sample"] = lost[:5]
    # --- таблицы
    tl = tp = 0
    worst = []
    for t in tables:
        pdf_c = collections.Counter()
        for part in grid[t["n"] - 1]["parts"]:
            x0, y0, x1, y1 = part["bbox"]
            pdf_c.update(TOK(" ".join(w[4] for w in doc[part["page"] - 1].get_text("words", clip=fitz.Rect(x0 - 1, y0 - 1, x1 + 1, y1 + 1)))))
        out_c = collections.Counter(TOK(" ".join(c for r in t["rows"] for c in r) + " " + " ".join(t["notes"]) + " " + t["title"]))
        miss = sum(n - out_c[w] for w, n in pdf_c.items() if n > out_c[w])
        tl += miss; tp += sum(pdf_c.values())
        if miss > 0.05 * max(1, sum(pdf_c.values())) and miss >= 5:
            worst.append((t["id"], miss, sum(pdf_c.values())))
    res["tables"] = len(tables)
    res["table_words"] = tp
    res["table_lost"] = tl
    res["table_worst"] = worst[:5]
    res["tables_no_title"] = sum(1 for t in tables if not t["title"])
    # --- чанки
    T = [c for c in C if c["type"] == "text"]
    sizes = sorted(len(body(c)) for c in T) or [0]
    res["chunk_types"] = dict(collections.Counter(c["type"] for c in C))
    res["chunk_text_median"] = sizes[len(sizes) // 2]
    res["chunk_max"] = max(len(c["text"]) for c in C) if C else 0
    res["chunk_over_1800"] = sum(len(c["text"]) > 1800 for c in C)
    res["chunk_grade_first"] = sum(bool(GRADE.match(body(c))) for c in T)
    res["chunk_lowercase_first"] = sum(body(c)[:1].islower() for c in T)
    res["chunk_tiny_lt100"] = sum(len(body(c)) < 100 for c in T)
    heads = [(p, s["id"]) for s in S for p in [s["path"][-1]] if len(p) > 25]
    res["heading_leaks"] = sum(1 for h, sid in heads for s in S if s["id"] != sid and h in s["text"])
    res["marks_left"] = sum("⟦" in c["text"] or "[[" in c["text"] for c in C)
    # --- рисунки
    F = [o for o in objs.values() if o["type"] == "figure"]
    res["figures"] = len(F)
    res["figures_error"] = sum(1 for o in F if o.get("error") or o.get("kind") in ("error", "unparsed", None))
    res["figure_kinds"] = dict(collections.Counter(o.get("kind") for o in F))
    return res


def show(r):
    flag = lambda bad: "!" if bad else " "
    print(f"{r['book']}: страниц {r['pages']} (без текста {r['pages_no_text']}), разделов {r['sections']}, чанков {r['chunks']} {r['chunk_types']}")
    print(f" {flag(r['text_lost'] > 0.01 * max(1, r['text_lines']))} текст: строк {r['text_lines']}, не найдено {r['text_lost']} (страницы {r['text_lost_pages']})")
    for p, l in r["text_lost_sample"]:
        print(f"      стр.{p}: {l!r}")
    print(f" {flag(r['table_lost'] > 0.02 * max(1, r['table_words']))} таблицы: {r['tables']}, слов в рамках {r['table_words']}, потеряно {r['table_lost']}, без названия {r['tables_no_title']}, худшие {r['table_worst']}")
    print(f" {flag(r['chunk_grade_first'] or r['heading_leaks'] or r['marks_left'] or r['chunk_over_1800'] > 2)} чанки: медиана {r['chunk_text_median']}, макс {r['chunk_max']}, >1800: {r['chunk_over_1800']}, "
          f"с уровня доказательности: {r['chunk_grade_first']}, со строчной: {r['chunk_lowercase_first']}, <100 знаков: {r['chunk_tiny_lt100']}, заголовки в чужом тексте: {r['heading_leaks']}, служебные метки: {r['marks_left']}")
    print(f" {flag(r['figures_error'])} рисунки: {r['figures']} {r['figure_kinds']}, с ошибкой модели {r['figures_error']}")


if __name__ == "__main__":
    r = audit(sys.argv[1])
    show(r)
    if "--json" in sys.argv:
        d = ROOT / "work/audit"
        d.mkdir(exist_ok=True)
        (d / f"{r['book']}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
