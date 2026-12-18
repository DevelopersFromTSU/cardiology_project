"""Сверка разобранных книг (pipeline/result/<книга>/page_N.json) с исходными PDF клинических рекомендаций.

Зачем: база знаний собрана моделью (Gemini очищал текст и оцифровывал картинки). Если в базе потеряно
или выдумано число (доза, порог, срок), черновик будет опираться на ошибку. Модель для проверки не нужна:
у текста и таблиц в PDF есть текстовый слой, с ним и сравниваем.

    python -m eval.kb_audit                          # все книги
    python -m eval.kb_audit --book "подъемом"        # книги, в названии которых есть подстрока
    python -m eval.kb_audit --render                 # + PNG страниц с картинками и самых подозрительных
    python -m eval.kb_audit --qdrant                 # + сколько фрагментов каждой книги в Qdrant

Что проверяется на каждой странице:
  - числа: есть в PDF, но нет в базе (потеряно) и есть в базе, но нет в PDF (выдумано или искажено);
  - покрытие текста: какая доля слов страницы PDF нашлась в базе (низкое — потерян кусок);
  - есть ли на странице картинка или таблица (картинки текстовым слоем не проверить — только глазами);
  - статус разбора (analysis_status, errors) и страницы PDF, которых нет в базе.
Результат: eval/kb_audit/summary.md, eval/kb_audit/<книга>.md, eval/kb_audit/pages.csv.
Это грубый фильтр: он показывает, куда смотреть, а не что именно неверно.
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "pipeline" / "data"
RESULT_DIR = ROOT / "pipeline" / "result"
OUT_DIR = ROOT / "eval" / "kb_audit"

SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉", "01234567890123456789")


def fix_name(name: str) -> str:
    """Имя файла из архива с Windows: «ê¡Σáα¬Γ…» → «Инфаркт…» (CP866, прочитанная как CP437)."""
    try:
        return name.encode("cp437").decode("cp866")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return name


def norm_name(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().replace("ё", "е")).strip()


def find_pdf(book: str) -> Path | None:
    want = norm_name(book)
    for p in PDF_DIR.glob("*.pdf"):
        if norm_name(fix_name(p.stem)) == want or norm_name(p.stem) == want:
            return p
    return None


def clean(text: str, page_no: int | None = None, pdf: bool = False) -> str:
    t = text.translate(SUP).replace("\u00ad", "")
    t = re.sub("[\uf020-\uf07e]", lambda m: chr(ord(m.group()) - 0xF000), t)  # шрифт Symbol: \uf05b → «[»
    t = re.sub(r"-\n(?=[а-яёa-z])", "", t)                     # перенос слова
    t = re.sub(r"\[\s*\d[\d\s,;–\-]*\]", " ", t)                 # ссылки на литературу [12, 14-16]
    refs = r"\d{1,3}(?:\s*[–\-]\s*\d{1,3})?(?:\s*,\s*\d{1,3}(?:\s*[–\-]\s*\d{1,3})?)*"
    if pdf:  # только в PDF: в базе «| 30–39]» — это ячейка таблицы в «Условия: […]», а не ссылка
        t = re.sub(rf"(?<![\w.,]){refs}\s*\]", " ", t)            # хвост ссылки, «[» на прошлой строке/странице
        t = re.sub(rf"\[\s*{refs}(?=\s*$)", " ", t, flags=re.M)  # начало ссылки в конце строки
    t = re.sub(rf"(?<=[^\d\s|])\s+{refs}\.?\s*(?=[ЕE][ОO][КK])", " ", t)  # ссылки без скобок перед «ЕОК I A»
    t = re.sub(r"(\d)\s*[хx×]\s*10\s?(\d{1,2})(?=\s*/)", r"\1 x 10^\2", t)  # «50х109/л» в PDF = 50×10⁹/л
    t = re.sub(r"(\d)\s*[хx×]\s*10\^", r"\1 x 10^", t)
    t = re.sub(r"(?<=\d)[ \u00a0\u2009\u202f](?=\d{3}\b)", "", t)  # 1 000 → 1000 (в т.ч. неразрывный пробел)
    t = re.sub(r"(?<=\*)\d{1,2}\b", "", t)                         # сноска после звёздочек: «Тикагрелор**3»
    if page_no is not None:
        t = re.sub(rf"(?m)^\s*{page_no}\s*$", " ", t)           # колонтитул с номером страницы
    return t


# число целиком, даже вплотную к буквам («5мг», «50х10^9»): соседние цифры и дробная часть не режутся
NUM = re.compile(r"(?<![\d.,])(\d+(?:[.,]\d+)?)(?![\d])")
LIST_MARK = re.compile(r"(?m)^\s*\d{1,2}[.)]\s|(?<![\d.,])\d{1,2}\.(?=\s*[\]|]|\s+[А-ЯЁ])|(?<=\|)\s*\d{1,2}\s*(?=\])")


def numbers(text: str) -> Counter:
    t = LIST_MARK.sub(" ", text)                                  # нумерация пунктов «1. », «2) », «| 3.]»
    return Counter(m.group(1).replace(",", ".") for m in NUM.finditer(t))


RANGE = re.compile(r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*[–—\-]\s*(\d+(?:[.,]\d+)?)(?![\d])")


def merged_ranges(pdf_text: str, base_added: set[str]) -> dict[str, str]:
    """Диапазон «2–4» в базе превратился в число «24»: пропал знак тире. Ищем такие склейки."""
    out = {}
    for a, b in RANGE.findall(pdf_text):
        glued = (a + b).replace(",", ".")
        glued2 = a.replace(",", ".") + b.replace(",", ".")
        for g in (glued, glued2):
            if g in base_added:
                out[g] = f"{a}–{b}"
    return out


def words(text: str) -> set[str]:
    t = text.lower().replace("ё", "е")
    return {w[:6] for w in re.findall(r"[а-яa-z]{5,}", t)}


def context(text: str, num: str, width: int = 60) -> str:
    pat = re.escape(num).replace(r"\.", "[.,]")
    m = re.search(rf"(?<![\d.,]){pat}(?![\d])", text)
    if not m:
        return ""
    s = text[max(0, m.start() - width): m.end() + width]
    return " ".join(s.split())


def audit_book(book_dir: Path, tables: bool, render: bool, render_top: int) -> dict:
    import fitz  # PyMuPDF

    book = book_dir.name
    pdf = find_pdf(book)
    jsons = {int(m.group(1)): f for f in book_dir.glob("page_*.json") if (m := re.match(r"page_(\d+)\.json", f.name))}
    res = {"book": book, "pdf": pdf.name if pdf else None, "pages": [], "missing_pages": [], "json_pages": len(jsons)}
    cache: dict[int, dict] = {}

    def base_page(k: int) -> dict:
        if k not in cache:
            cache[k] = json.loads(jsons[k].read_text(encoding="utf-8")) if k in jsons else {}
        return cache[k]

    def neighbours_numbers(k: int) -> Counter:
        """Числа соседних страниц базы: продолжение таблицы или абзаца модель могла отнести к соседней странице."""
        c = Counter()
        for j in (k - 1, k + 1):
            c.update(numbers(clean(base_page(j).get("refined_text") or "")))
        return c
    if not pdf:
        res["error"] = "PDF не найден в pipeline/data (сравните названия папки и файла)"
        return res
    doc = fitz.open(pdf)
    res["pdf_pages"] = len(doc)

    for n in range(1, len(doc) + 1):
        page = doc[n - 1]
        raw = page.get_text()
        pdf_text = clean(raw, n, pdf=True)
        has_img = bool(page.get_images(full=True))
        has_tab = False
        if tables:
            try:
                has_tab = bool(page.find_tables().tables)
            except Exception:
                pass
        if n not in jsons:
            if len(raw.strip()) > 300:
                res["missing_pages"].append((n, " ".join(raw.split())[:80], has_img or has_tab))
            continue
        data = base_page(n)
        base_text = clean(data.get("refined_text") or "")
        pn, bn = numbers(pdf_text), numbers(base_text)
        # Потеряно — по числу вхождений: «50» встречалось трижды, а в базе дважды — одно потеряно или изменено.
        # Лишнее — только значения, которых в PDF нет совсем: таблица в базе повторяет шапку в каждой строке.
        lost = pn - bn
        nb = neighbours_numbers(n)
        moved = Counter({k: v for k, v in lost.items() if nb[k] >= v})   # нашлись на соседней странице базы
        lost = lost - moved
        added = Counter({k: 1 for k in set(bn) - set(pn)})  # на страницах с картинкой числа из картинки в текстовом слое PDF нет — это не ошибка
        merged = merged_ranges(pdf_text, set(added))
        pw = words(pdf_text)
        coverage = len(pw & words(base_text)) / len(pw) if pw else 1.0
        status = data.get("analysis_status")
        score = 2 * sum(lost.values()) + (0 if has_img else 3 * len(added)) + (8 if coverage < 0.7 else 3 if coverage < 0.85 else 0) \
            + (5 if status not in (None, "success") else 0) + (2 if has_img else 0) + 10 * len(merged)
        res["pages"].append({
            "page": n, "score": score, "coverage": round(coverage, 2), "image": has_img, "table": has_tab,
            "status": status, "errors": data.get("errors") or [],
            "lost": sorted(lost.elements()), "added": sorted(added), "moved": sorted(moved), "merged": merged,
            "lost_ctx": {k: context(pdf_text, k) for k in list(lost)[:8]},
            "added_ctx": {k: context(base_text, k) for k in list(added)[:8]},
            "topic": data.get("topic"),
        })

    if render:
        img_dir = OUT_DIR / book
        img_dir.mkdir(parents=True, exist_ok=True)
        top = sorted(res["pages"], key=lambda p: -p["score"])[:render_top]
        for p in {p["page"]: p for p in top + [p for p in res["pages"] if p["image"]]}.values():
            doc[p["page"] - 1].get_pixmap(dpi=110).save(img_dir / f"p{p['page']}.png")
    return res


def ranges(nums: list[int]) -> str:
    out, start = [], None
    for i, n in enumerate(nums):
        if start is None:
            start = n
        if i == len(nums) - 1 or nums[i + 1] != n + 1:
            out.append(f"{start}" if start == n else f"{start}–{n}")
            start = None
    return ", ".join(out)


def book_md(r: dict, top: int) -> str:
    L = [f"# Сверка с PDF: {r['book']}", ""]
    if r.get("error"):
        return "\n".join(L + [r["error"], ""])
    pages = r["pages"]
    imgs = [p for p in pages if p["image"]]
    L += [f"PDF: `{r['pdf']}`, страниц {r['pdf_pages']}; в базе страниц {r['json_pages']}.", ""]
    if r["missing_pages"]:
        L += ["## Страницы PDF с текстом, которых нет в базе", "",
              "Список литературы, авторы и титул пропускаются намеренно — проверьте, что пропущено только это.", ""]
        L += [f"- **{ranges([m[0] for m in r['missing_pages']])}**", ""]
        L += [f"  - с. {n}: {head}{' — есть картинка/таблица' if vis else ''}" for n, head, vis in r["missing_pages"][:15]]
        if len(r["missing_pages"]) > 15:
            L.append(f"  - … ещё {len(r['missing_pages']) - 15}")
        L.append("")
    if imgs:
        L += ["## Картинки — сверить глазами", "",
              "Текстовым слоем их не проверить: блок-схемы, шкалы, таблицы-картинки. PNG — с флагом --render.", ""]
        L += [f"- с. {p['page']}: {p['topic'] or ''}" for p in imgs] + [""]
    L += [f"## Самые подозрительные страницы (топ-{top})", "",
          "| Стр. | Балл | Покрытие слов | Потеряно чисел | Лишних чисел | Картинка | Таблица | Статус |",
          "|---|---|---|---|---|---|---|---|"]
    worst = sorted(pages, key=lambda p: -p["score"])[:top]
    for p in worst:
        L.append(f"| {p['page']} | {p['score']} | {p['coverage']:.0%} | {len(p['lost'])} | {len(p['added'])} | "
                 f"{'да' if p['image'] else ''} | {'да' if p['table'] else ''} | {p['status'] or ''} |")
    L.append("")
    for p in worst:
        if not (p["lost"] or p["added"] or p["coverage"] < 0.85 or p["errors"] or p.get("moved") or p.get("merged")):
            continue
        L.append(f"### с. {p['page']} — {p['topic'] or ''}")
        if p["errors"]:
            L.append(f"- ошибки разбора: {'; '.join(p['errors'])}")
        if p["coverage"] < 0.85:
            L.append(f"- найдено в базе только {p['coverage']:.0%} слов страницы — возможно, потерян кусок текста")
        for g, rng in (p.get("merged") or {}).items():
            L.append(f"- **склеен диапазон**: в PDF «{rng}», в базе «{g}» — пропало тире, число стало другим")
        if p.get("moved"):
            L.append(f"- на соседней странице базы нашлись: {', '.join(p['moved'][:12])} — вероятно, перенос таблицы или абзаца, не потеря")
        for k, ctx in p["lost_ctx"].items():
            L.append(f"- потеряно **{k}**: PDF «…{ctx}…»")
        if p["image"] and p["added"]:
            L.append(f"- на странице картинка: числа из неё ({', '.join(p['added'][:12])}) в тексте PDF не видны — сверить с картинкой")
        else:
            for k, ctx in p["added_ctx"].items():
                L.append(f"- лишнее **{k}**: база «…{ctx}…»")
        L.append("")
    return "\n".join(L)


def qdrant_counts() -> Counter:
    import os
    from qdrant_client import QdrantClient
    q = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
    c, off = Counter(), None
    while True:
        pts, off = q.scroll(os.getenv("COLLECTION_NAME", "medical_docs"), limit=1000, offset=off,
                            with_payload=["book"], with_vectors=False)
        c.update(p.payload.get("book", "unknown_book") for p in pts)
        if off is None:
            return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", help="подстрока названия книги")
    ap.add_argument("--no-tables", action="store_true", help="не искать таблицы (быстрее)")
    ap.add_argument("--render", action="store_true", help="сохранить PNG страниц с картинками и самых подозрительных")
    ap.add_argument("--top", type=int, default=25, help="сколько подозрительных страниц показывать на книгу")
    ap.add_argument("--qdrant", action="store_true", help="посчитать фрагменты каждой книги в Qdrant")
    a = ap.parse_args()

    books = sorted(d for d in RESULT_DIR.iterdir() if d.is_dir() and not d.name.startswith("_"))  # _backup — копии kb_fix
    if a.book:
        books = [d for d in books if a.book.lower() in d.name.lower()]
    if not books:
        sys.exit("Нет папок книг в pipeline/result")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    for d in books:
        print(f"{d.name}…", flush=True)
        r = audit_book(d, tables=not a.no_tables, render=a.render, render_top=min(a.top, 10))
        results.append(r)
        (OUT_DIR / f"{d.name}.md").write_text(book_md(r, a.top), encoding="utf-8")

    with open(OUT_DIR / "pages.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["book", "page", "score", "coverage", "lost", "added", "merged", "image", "table", "status"])
        for r in results:
            for p in r["pages"]:
                w.writerow([r["book"], p["page"], p["score"], p["coverage"], " ".join(p["lost"]), " ".join(p["added"]), " ".join(f"{v}→{k}" for k, v in p["merged"].items()),
                            int(p["image"]), int(p["table"]), p["status"]])

    qc = qdrant_counts() if a.qdrant else None
    S = ["# Сверка базы знаний с PDF", "",
         "| Книга | Стр. PDF | Стр. в базе | Пропущено стр. с текстом | Картинки | Стр. с потерей чисел | Стр. с лишними числами | Покрытие < 85 % | Склеенные диапазоны |"
         + (" Фрагментов в Qdrant |" if qc is not None else ""),
         "|---|---|---|---|---|---|---|---|---|" + ("---|" if qc is not None else "")]
    for r in results:
        if r.get("error"):
            S.append(f"| {r['book']} | {r['error']} |")
            continue
        P = r["pages"]
        row = (f"| {r['book']} | {r['pdf_pages']} | {r['json_pages']} | {len(r['missing_pages'])} | "
               f"{sum(p['image'] for p in P)} | {sum(1 for p in P if p['lost'])} | {sum(1 for p in P if p['added'] and not p['image'])} | "
               f"{sum(1 for p in P if p['coverage'] < 0.85)} | {sum(len(p['merged']) for p in P)} |")
        if qc is not None:
            row += f" {qc.get(r['book'], 0)} |"
        S.append(row)
    if qc is not None and not a.book:  # с --book остальные книги просто не проверялись
        extra = [b for b in qc if b not in {r["book"] for r in results}]
        if extra:
            S += ["", "Книги в Qdrant без папки в pipeline/result: " + ", ".join(f"{b} ({qc[b]})" for b in extra)]
    S += ["", "Подробности по книге — `eval/kb_audit/<книга>.md`, все страницы — `pages.csv`."]
    (OUT_DIR / "summary.md").write_text("\n".join(S), encoding="utf-8")
    print("\n".join(S))


if __name__ == "__main__":
    main()
