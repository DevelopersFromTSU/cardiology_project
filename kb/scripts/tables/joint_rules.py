"""Отбор стыков таблиц на границе страниц: одна таблица продолжается или это две разные таблицы.

Подход MinerU-Popo (data_engine/table_merge_filter.py), правила для книг РКО. Кандидат — последняя таблица страницы N
и первая таблица страницы N+1. Правила идут по порядку, первое «нет» отсеивает пару:
  1. текст между таблицами: после первой на её странице или перед второй на её (колонтитулы, номера страниц,
     сноски и подписи текстом не считаются);
  2. подписи согласованы: если у обеих есть номер таблицы, номера совпадают;
  3. подпись «Таблица N» у второй без маркера продолжения («Продолжение таблицы», «(окончание)») — новая таблица;
  4. сноски под первой: без маркера продолжения у второй — ни одной, с маркером — не больше одной;
  5. ширина рамок различается меньше чем на 10 %;
  6. колонки совместимы: совпадает число колонок всей части или ячеек в строках на стыке, либо границы колонок одной части
     лежат на границах другой (у продолжения с объединёнными ячейками колонок меньше — в HTML это colspan, у нас координаты).
Каждое решение пишется с причиной: какое правило сработало.

Проверка на всех книгах (старое правило против новых, расхождения — с номерами страниц):
    python scripts/tables/joint_rules.py                    # все PDF из ../pipeline/data
    python scripts/tables/joint_rules.py --book гиперт      # книги, в названии которых есть подстрока
Результат: work/joint_rules/<книга>.json и сводка work/joint_rules/summary.md
"""
import argparse, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/tables"))
sys.path.insert(0, str(ROOT / "scripts/pipeline"))

WIDTH_TOL = 0.10
EDGES_NEED = 0.8      # колонки совместимы, если столько границ меньшей сетки лежит на границах большей
# маркер продолжения: «Продолжение таблицы 5», «Окончание табл. П2», «(продолжение)», строка из одного слова
CONT = re.compile(r"(продолжение|окончание)\s+(табл|приложени)|\(\s*(продолжение|окончание)[^)]*\)|^\s*(продолжение|окончание)\s*\.?\s*$", re.I)
CAPTION = re.compile(r"^\s*(Таблица|Табл\.)\s*[\wА-Яа-яЁё/.\-]*\d", re.I)
NUM = re.compile(r"(?:Таблиц[аы]|Табл\.)\s*([А-ЯA-Zа-яa-z]?\s*\d+(?:[./]\s*[А-ЯA-Zа-яa-z]?\d+)*)", re.I)
# сноски и пояснения под таблицей: «Примечание», «Сокращения: …», «* …», «¹ …», «1 – …»
NOTE = re.compile(r"^\s*(Примечани|Сокращени|Ключ|Комментари|Источник|Пояснени|[*†‡#¹²³⁴⁵⁶⁷⁸⁹]|\d{1,2}\s*[)\-–—]\s)", re.I)


def table_number(caption):
    m = NUM.search(caption or "")
    return re.sub(r"\s+", "", m.group(1)).rstrip(".").lower() if m else None


def noise_filter(doc):
    """Колонтитулы и номера страниц: те же правила, что для текста книги (sections.repeated_edges)."""
    import sections
    edges = sections.repeated_edges(doc)

    def is_noise(text):
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        for l in lines:
            if l.isdigit() or len(l) <= 2:
                continue
            key = re.sub(r"\d+", "#", sections.norm(l))
            if len(key) >= 12 and key in edges:
                continue
            return False
        return True
    return is_noise


EDGE_TOL = 4          # pt: границы колонок двух частей одной таблицы совпадают с такой точностью


def grid(b):
    from grid_tables import build_grid
    return build_grid([(0, b)])


def ncols(b):
    return max(0, len(grid(b)) - 1)


def edges_match(ga, gb):
    """Доля границ колонок меньшей сетки, которые есть в большей. У продолжения с объединёнными ячейками колонок меньше,
    но каждая его граница лежит на границе первой части (так в HTML это решает colspan, у нас — координаты)."""
    small, big = (ga, gb) if len(ga) <= len(gb) else (gb, ga)
    if not small:
        return 0.0
    return sum(any(abs(x - y) <= EDGE_TOL for y in big) for x in small) / len(small)


def row_text(row):
    return " ".join(" ".join(c["text"].split()) for c in sorted(row, key=lambda c: c["bbox"][0]))


def features(pa, ta, pb, tb, blocks_a, blocks_b, is_noise):
    """Признаки пары: ta — последняя таблица страницы pa, tb — первая таблица страницы pb (блоки из join_tables.page_blocks)."""
    ia, ib = blocks_a.index(ta), blocks_b.index(tb)
    after = [b["text"] for b in blocks_a[ia + 1:] if b["type"] == "text" and not is_noise(b["text"])]
    before = [b["text"] for b in blocks_b[:ib] if b["type"] == "text" and not is_noise(b["text"])]
    tables_after = sum(b["type"] == "table" for b in blocks_a[ia + 1:])        # не бывает: ta последняя; на всякий случай
    notes_a = [t for t in after if NOTE.match(t)]
    text_a = [t for t in after if not NOTE.match(t)]
    first_row = row_text(tb["rows"][0]) if tb["rows"] else ""
    marker_b = [t for t in before if CONT.search(t)] + ([first_row] if CONT.search(first_row[:120]) else [])
    caps_b = [t for t in before if CAPTION.match(t)] + ([first_row] if CAPTION.match(first_row) else [])
    text_b = [t for t in before if not CONT.search(t) and not CAPTION.match(t)]
    wa, wb = ta["bbox"][2] - ta["bbox"][0], tb["bbox"][2] - tb["bbox"][0]
    last_a = ta["rows"][-1] if ta["rows"] else []
    first_b = tb["rows"][0] if tb["rows"] else []
    return {
        "pages": [pa, pb],
        "text_after_a": text_a, "notes_after_a": notes_a, "text_before_b": text_b,
        "caption_a": ta.get("title") or "", "caption_b": (caps_b or marker_b or [""])[0][:200],
        "marker_b": bool(marker_b), "has_caption_b": bool(caps_b),
        "width_a": round(wa, 1), "width_b": round(wb, 1), "width_diff": round(abs(wa - wb) / max(1, min(wa, wb)), 3),
        "cols_a": ncols(ta), "cols_b": ncols(tb), "row_cells_a": len(last_a), "row_cells_b": len(first_b),
        "edges_match": round(edges_match(grid(ta), grid(tb)), 2),
        "tables_after_a": tables_after,
    }


def decide(f):
    """-> (одна таблица?, правило, пояснение). Порядок как у MinerU-Popo: первое «нет» решает."""
    if f["text_after_a"]:
        return False, "text_between", f"текст после таблицы на стр. {f['pages'][0]}: {f['text_after_a'][0][:80]}"
    if f["text_before_b"]:
        return False, "text_between", f"текст перед таблицей на стр. {f['pages'][1]}: {f['text_before_b'][0][:80]}"
    na, nb = table_number(f["caption_a"]), table_number(f["caption_b"])
    if na and nb and na != nb:
        return False, "caption_numbers", f"номера таблиц разные: {na} и {nb}"
    if f["has_caption_b"] and not f["marker_b"] and not (na and nb and na == nb):
        return False, "new_caption", f"у второй своя подпись без «продолжение»: {f['caption_b'][:80]}"
    limit = 1 if f["marker_b"] else 0
    if len(f["notes_after_a"]) > limit:
        return False, "footnotes", f"сноски под первой таблицей ({len(f['notes_after_a'])}): {f['notes_after_a'][0][:80]}"
    if f["width_diff"] >= WIDTH_TOL:
        return False, "width", f"ширина рамок {f['width_a']} и {f['width_b']} (разница {f['width_diff']:.0%})"
    if f["cols_a"] != f["cols_b"] and f["row_cells_a"] != f["row_cells_b"] and f["edges_match"] < EDGES_NEED:
        return False, "columns", (f"колонок {f['cols_a']} и {f['cols_b']}, ячеек в строках на стыке {f['row_cells_a']} и {f['row_cells_b']}, "
                                  f"совпало границ {f['edges_match']:.0%}")
    why = "маркер продолжения" if f["marker_b"] else "правила пройдены"
    return True, "ok", why


def doubts(f, ok, rule):
    """Пограничные решения о том, одна ли это таблица -> пояснения для пометки «проверить» (на 10 книгах РКО таких нет)."""
    out = []
    if ok and f["cols_a"] != f["cols_b"] and f["row_cells_a"] != f["row_cells_b"] and f["edges_match"] < 1:
        out.append(f"части признаны одной таблицей, хотя совпала только часть границ колонок ({f['edges_match']:.0%})")
    if ok and f["width_diff"] >= WIDTH_TOL / 2:
        out.append(f"части признаны одной таблицей, хотя ширина рамок различается на {f['width_diff']:.0%}")
    if not ok and rule in ("width", "columns") and not f["has_caption_b"]:
        out.append("похоже на продолжение (между частями нет текста, у второй нет своей подписи), но "
                   + ("ширина рамок различается" if rule == "width" else "колонки не совпадают") + ": возможно, это одна таблица")
    return out


def candidates(doc, pages, is_noise):
    """Все границы страниц, где на обеих страницах есть таблицы: (страница, таблица A, страница+1, таблица B, признаки)."""
    out = []
    for p, bl in pages.items():
        nxt = pages.get(p + 1)
        if not bl or not nxt:
            continue
        ta = [b for b in bl if b["type"] == "table"]
        tb = [b for b in nxt if b["type"] == "table"]
        if ta and tb:
            out.append((p, ta[-1], p + 1, tb[0], features(p, ta[-1], p + 1, tb[0], bl, nxt, is_noise)))
    return out


def old_rule(bl, nxt):
    """Правило до этой правки (join_tables.mark_breaks): страница кончается таблицей, следующая с таблицы начинается."""
    return bool(bl and nxt and bl[-1]["type"] == "table" and nxt[0]["type"] == "table")


def survey(pdf, out_dir):
    import pymupdf, sections
    from join_tables import page_blocks
    doc = pymupdf.open(pdf)
    sk = sections.skip_pages(str(pdf))
    skip = set(sk["front"] + sk["refs"])
    pages = {p: ([] if p in skip else page_blocks(doc, p)) for p in range(1, doc.page_count + 1)}
    is_noise = noise_filter(doc)
    rows = []
    for pa, ta, pb, tb, f in candidates(doc, pages, is_noise):
        ok, rule, why = decide(f)
        old = old_rule(pages[pa], pages[pb])
        # старое правило вдобавок требовало, чтобы первая строка второй части не начиналась с «Таблица» (run_book.extract_tables)
        if old and tb["rows"] and row_text(tb["rows"][0]).startswith("Таблица"):
            old = False
        rows.append({**f, "old": old, "new": ok, "rule": rule, "why": why})
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{Path(pdf).stem}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--book", help="подстрока названия книги")
    ap.add_argument("--data", default=str(ROOT.parent / "pipeline" / "data"))
    a = ap.parse_args()
    out = ROOT / "work" / "joint_rules"
    pdfs = sorted(Path(a.data).glob("*.pdf"))
    if a.book:
        pdfs = [p for p in pdfs if a.book.lower() in p.stem.lower()]
    md = ["# Стыки таблиц: старое правило против правил MinerU-Popo", "",
          "| Книга | Кандидатов | Старое: одна таблица | Новое: одна таблица | Расходятся |", "|---|---|---|---|---|"]
    diffs = []
    for pdf in pdfs:
        rows = survey(pdf, out)
        d = [r for r in rows if r["old"] != r["new"]]
        md.append(f"| {pdf.stem} | {len(rows)} | {sum(r['old'] for r in rows)} | {sum(r['new'] for r in rows)} | {len(d)} |")
        diffs += [(pdf.stem, r) for r in d]
        print(f"{pdf.stem}: кандидатов {len(rows)}, старое {sum(r['old'] for r in rows)}, новое {sum(r['new'] for r in rows)}, расходятся {len(d)}", flush=True)
    md += ["", "## Расхождения", ""]
    for book, r in diffs:
        md.append(f"- **{book}**, стр. {r['pages'][0]}→{r['pages'][1]}: старое {'одна' if r['old'] else 'две'}, "
                  f"новое {'одна' if r['new'] else 'две'} — {r['rule']}: {r['why']}")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nСводка: {out / 'summary.md'}")


if __name__ == "__main__":
    main()
