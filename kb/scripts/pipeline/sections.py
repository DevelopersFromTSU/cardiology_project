"""Деление книги на главы и подглавы (дерево разделов).

Запуск:  python scripts/pipeline/sections.py "<книга>.pdf"   -> work/pipeline/<книга>/sections.json и sections.md

Порядок поиска заголовков (от надёжного к запасному):
  1) оглавление книги: строки "<номер> <название> ..... <страница>" (длинные заголовки переносятся на следующую строку);
  2) каждый заголовок из оглавления ищем в тексте тела книги (на печатной странице +-1, строго вперёд по порядку);
  3) если оглавления нет - заголовки по номеру в начале строки ("3.6.2. Название"), только если номер идёт по порядку.
Глубина берётся из нумерации (1 -> 1, 1.1 -> 2, 3.6.2 -> 3); ненумерованные (Список сокращений, Приложение А1) - глубина 1.
Чанк = текст раздела от его заголовка до следующего заголовка любой глубины; у чанка есть путь ("3 > 3.6 > 3.6.2"),
страницы, а таблицы и картинки хранятся отдельно и привязываются к разделу по странице (ссылкой, целиком)."""
import json, re, sys
from pathlib import Path
import fitz

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/pipeline"))
import textfix  # noqa: F401,E402  (символьные знаки и подчёркнутые > <)
LEAD = re.compile(r"^(.*?)\s*(?:\.+\s*|\s|(?<=[а-яё\)]))(\d{1,5})\s*$")   # последняя ветка: страница приклеена к слову ("сердца56")
GLUED = re.compile(r"^(.*?\S)\s*(?:\.+\s*|\s)(\d{1,5})\s+(\d+(?:\.\d+)*\.?\s?[^\d\s].*)$")  # две записи в одной строке
NUM = re.compile(r"^(\d+(?:\.\d+)*)\.?\s*([^\d\s].*)$")
SKIP_LINE = re.compile(r"^\s*\d{1,3}\s*$")          # номер страницы


def fixpage(txt, npages):
    """Номер страницы из оглавления. Допустимо <= npages+5. Если больше - в некоторых PDF последние цифры напечатаны
    дважды ("1044" вместо 104, "11717" вместо 117): берём самый длинный префикс, у которого хвост повторён."""
    v = int(txt)
    if v <= npages + 5:
        return v
    for k in range(len(txt) - 1, 0, -1):
        head, tail = txt[:k], txt[k:]
        if int(head) <= npages + 5 and head.endswith(tail):
            return int(head)
    return None


def norm(s):
    return re.sub(r"[\s\u00a0]+", " ", s).strip().lower().replace("ё", "е")


EXCLUDE = {}      # {индекс страницы с 0: [((x0, y0, x1, y1), метка | None)]}: области таблиц и картинок; строки внутри не берём,
                  # а на месте области (по y) в поток строк ставится метка вида "[[T003]]" (для 2-й и далее частей таблицы метки нет)
_EDGES = {}


_TEXT = {}      # (файл, время изменения) -> {(страница, вид): текст}; сборка читает страницы несколько раз, а после правки в интерфейсе идёт заново


def page_text(doc, i, kind="text"):
    """Текст страницы из PDF с памятью на две последние книги."""
    try:
        key = (doc.name, Path(doc.name).stat().st_mtime_ns)
    except OSError:
        return doc[i].get_text(kind)
    if key not in _TEXT:
        for old in list(_TEXT)[:-1]:
            _TEXT.pop(old, None)
        _TEXT[key] = {}
    got = _TEXT[key]
    if (i, kind) not in got:
        got[i, kind] = doc[i].get_text(kind)
    return got[i, kind]


def repeated_edges(doc):
    """Колонтитулы: строки (цифры заменены на #) среди первых/последних двух строк, повторяющиеся на >= 30% страниц."""
    k = id(doc)
    if k not in _EDGES:
        cnt = {}
        for i in range(len(doc)):
            ls = [l.strip() for l in page_text(doc, i).splitlines() if l.strip() and not SKIP_LINE.match(l)]
            for l in set(ls[:2] + ls[-2:]):
                key = re.sub(r"\d+", "#", norm(l))
                cnt[key] = cnt.get(key, 0) + 1
        need = max(5, 0.3 * len(doc))
        _EDGES[k] = {key for key, c in cnt.items() if c >= need and len(key) >= 12}
    return _EDGES[k]


def page_lines(doc, i, boxes=None):
    """Строки страницы i в порядке PDF без номеров страниц, колонтитулов и строк внутри EXCLUDE; на месте областей - метки.
    boxes - список, куда дописываются (строка, рамка) для показа текста на странице (layout.py)."""
    rep_edges = repeated_edges(doc)
    H = doc[i].rect.height
    marks = sorted(EXCLUDE.get(i, ()), key=lambda m: m[0][1])
    out, done = [], [0]

    def flush(y):
        while done[0] < len(marks) and marks[done[0]][0][1] <= y + 1:
            if marks[done[0]][1]:
                out.append(marks[done[0]][1])
            done[0] += 1
    blocks_ = [b for b in page_text(doc, i, "dict")["blocks"] if b.get("type") == 0]
    rows = [(ln["bbox"][1], ln["bbox"][3]) for b in blocks_ for ln in b["lines"] if "".join(sp["text"] for sp in ln["spans"]).strip()]

    def alone(y0, y1):          # на одной строке с числом нет другого текста
        return not any(min(y1, b1) - max(y0, b0) > 0.5 * (y1 - y0) and (b0, b1) != (y0, y1) for b0, b1 in rows)
    for b in blocks_:
        for ln in b["lines"]:
            txt = "".join(sp["text"] for sp in ln["spans"]).strip()
            if not txt:
                continue
            x0, y0, x1, y1 = ln["bbox"]
            if SKIP_LINE.match(txt) and (y1 < 0.15 * H or y0 > 0.85 * H) and alone(y0, y1):   # номер страницы: у края и один на своей строке; число внутри текста не трогаем
                continue
            flush(y0)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if any(r[0] - 2 <= cx <= r[2] + 2 and r[1] - 2 <= cy <= r[3] + 2 for r, _ in marks):
                continue
            if len(norm(txt)) >= 12 and re.sub(r"\d+", "#", norm(txt)) in rep_edges:
                continue
            out.append(txt)
            if boxes is not None:
                boxes.append((txt, ln["bbox"]))
    flush(1e9)
    return out


VOCAB = {"hy": set(), "pl": set(), "pre": set()}   # слова книги: с дефисом целиком («предсердно-желудочковый») и самостоятельные слова; решают, терять ли дефис при переносе
PAGE = re.compile(r"⟦p\d+⟧")      # метка начала страницы в потоке строк (только при build(page_marks=True))
BULLET = re.compile(r"^(•|●|○|■|▪|◦|➢|✓|–|—|·|-\s|\d+[.)]\s|\[\[)")


def learn_vocab(pages):
    """Словарь самой книги: слова с дефисом внутри строки и самостоятельные слова (не часть слова с дефисом)."""
    hy, pl = set(), set()
    for lines in pages:
        for ln in lines:
            t = ln.lower().replace("ё", "е")
            hy.update(re.findall(r"[а-яa-z]+(?:-[а-яa-z]+)+", t))
            pl.update(re.findall(r"(?<![\w-])[а-яa-z]{3,}(?![\w-])", t))
    VOCAB["hy"], VOCAB["pl"], VOCAB["pre"] = hy, pl, {w.split("-")[0] for w in hy} | {w.rsplit("-", 1)[0] for w in hy}


def keep_hyphen(out, core):
    """Перенос «A-» + «B»: дефис остаётся в составном слове (оно встречается в книге с дефисом, или A - самостоятельное слово,
    а склейка AB в книге не встречается); иначе это перенос по слогам и дефис убирается."""
    m, b = re.search(r"([а-яё]+)-$", out), re.match(r"[а-яё]+", core)
    if not m or not b:
        return False
    a, b = m.group(1).lower().replace("ё", "е"), b.group(0).lower().replace("ё", "е")
    if a + "-" + b in VOCAB["hy"] or (a in VOCAB["pre"] and len(a) >= 5 and a + b not in VOCAB["pl"]):
        return True
    if a + b in VOCAB["pl"]:
        return False
    if len(a) >= 5 and a in VOCAB["pl"]:
        return True
    return len(a) >= 5 and a.endswith("о") and len(b) >= 5 and b in VOCAB["pl"]      # «костно-» + «суставной»: составное прилагательное


def join_lines(lines):
    """Строки -> текст: строки списков и метки с новой строки, переносы слов («гипер-» + «тензия») склеиваются.
    Метки страниц ⟦pN⟧ не мешают склейке: вставляются перед следующей строкой."""
    out, pend = "", ""
    for core in lines:
        if PAGE.fullmatch(core):
            pend += core
            continue
        ln, pend = pend + core, ""
        if not out:
            out = ln
        elif core.startswith("[[") or out.endswith("]]") or BULLET.match(core):
            out += "\n" + ln
        elif re.search(r"[а-яё]-$", out[-2:]) and core[:1].islower():
            out = (out + ln) if keep_hyphen(out, core) else (out[:-1] + ln)
        else:
            out += " " + ln
    return out + pend


def parse_toc(doc, max_pages=8):
    """Строки оглавления -> [(номер|None, название, печатная_страница)]."""
    start = next((i for i in range(min(len(doc), 12)) if norm(doc[i].get_text()[:40]).startswith("оглавление")
                  or "оглавление" in norm(doc[i].get_text()[:80])), None)
    if start is None:
        return [], None
    items, buf, last = [], "", start
    for i in range(start, min(len(doc), start + max_pages)):
        got = 0
        raw = [l.strip() for l in doc[i].get_text().splitlines() if l.strip()]
        for k, ln in enumerate(raw):
            if norm(ln) == "оглавление":
                continue
            if re.fullmatch(r"\d{1,3}", ln):
                # одиночное число: первая строка страницы - её номер (пропускаем); иначе это страница незавершённого заголовка
                if k == 0 or not buf:
                    continue
            buf = (buf + " " + ln).strip()
            while True:
                g = GLUED.match(buf)
                if g and fixpage(g.group(2), len(doc)) is not None:
                    head, buf = g.group(1) + " ." + "...." + " " + g.group(2), g.group(3)   # первая запись целиком, остаток дальше
                    m = LEAD.match(head)
                    title, page = m.group(1).strip(), fixpage(m.group(2), len(doc))
                    mn = NUM.match(re.sub(r'^(\d+)\.\s*\.(\d+)', r'\1.\2', title))   # '1. .5' -> '1.5'
                    num, name = (mn.group(1), mn.group(2)) if mn else (None, title)
                    items.append((num, name.strip(" ."), page)); got += 1
                    continue
                break
            m = LEAD.match(buf) if re.search(r"\.+\s*\d+\s*$|\s\d{1,5}\s*$|[а-яё\)]\d{1,5}\s*$", buf) and len(buf) > 8 else None
            if m and fixpage(m.group(2), len(doc)) is not None:
                title, page = m.group(1).strip(" ."), fixpage(m.group(2), len(doc)); buf = ""; got += 1
                mn = NUM.match(re.sub(r'^(\d+)\.\s*\.(\d+)', r'\1.\2', title))   # '1. .5' -> '1.5'
                num, name = (mn.group(1), mn.group(2)) if mn else (None, title)
                items.append((num, name.strip(" ."), page))
            elif len(buf) > 400:
                buf = ""
        if got == 0:
            break
        last = i
    return items, last


def depth(num):
    return num.count(".") + 1 if num else 1


def similar(a, b):
    from difflib import SequenceMatcher
    return SequenceMatcher(None, a, b).ratio()


def locate(doc, items, toc_last, offset):
    """Для каждого пункта оглавления находит (страница pdf, строка). Двигаемся строго вперёд.
    Сначала точное совпадение начала названия; если не нашли - нечёткое (опечатки в самой книге или ошибки OCR):
    для нумерованных заголовков нужен тот же номер и похожесть названия >= 0.6, для ненумерованных >= 0.8."""
    pos, cur = [], (toc_last + 1, 0)
    for num, name, page in items:
        want = norm(name)[:28]
        found = None
        for mode in ("exact", "fuzzy"):
            for pi in range(max(cur[0], page - 1 + offset - 1), min(len(doc), page + offset + 2)):
                lines = page_lines(doc, pi)
                for li, ln in enumerate(lines):
                    if pi == cur[0] and li < cur[1]:
                        continue
                    n = norm(ln)
                    joined = norm(" ".join(lines[li:li + 12]))   # заголовок мог перенестись
                    joined = re.sub(r"^(\d+)\.\s*\.(\d+)", r"\1.\2", joined)   # "1. .5" -> "1.5" (опечатка бывает и в тексте)
                    if mode == "exact":
                        if num:
                            hit = joined.startswith(norm(num) + " " + want[:20]) or joined.startswith(norm(num) + ". " + want[:20])
                        else:
                            hit = n.startswith(want) or joined.startswith(want)
                    elif num:
                        m = re.match(r"^" + re.escape(norm(num)) + r"\.?\s+(.*)", joined)
                        hit = bool(m) and similar(m.group(1)[:len(want)], want) >= 0.6
                    else:
                        hit = similar(joined[:len(want)], want) >= 0.8
                    if hit:
                        found = (pi, li); break
                if found:
                    break
            if found:
                break
        pos.append(found)
        if found:
            cur = (found[0], found[1] + 1)
    return pos


def heading_lines(lines, li, num, name):
    """Сколько строк занимает заголовок, начавшийся на строке li (длинные названия переносятся на 2-3 строки).
    Следующая строка относится к заголовку, только если вместе с ней текст всё ещё похож на начало названия."""
    target = norm((num + " " if num else "") + name)
    acc = norm(lines[li])
    n = 1
    while len(acc) < 0.98 * len(target) and li + n < len(lines) and n < 25:
        new = norm(acc + " " + lines[li + n])
        if similar(new, target[:len(new)]) < 0.8:
            break
        acc, n = new, n + 1
    return n


def build(pdf, exclude=None, page_marks=False):
    """exclude - области таблиц и картинок (см. EXCLUDE): их текст в разделы не попадает, на их месте остаются метки."""
    EXCLUDE.clear()
    EXCLUDE.update(exclude or {})
    _EDGES.clear()
    doc = fitz.open(pdf)
    items, toc_last = parse_toc(doc)
    res = {"book": Path(pdf).stem, "pages": len(doc), "toc_items": len(items), "sections": []}
    if not items:
        res["warning"] = "оглавление не найдено; нужен запасной путь по нумерации в тексте"
        return res
    # сдвиг печатных номеров: страница с печатным номером = индекс pdf + 1 + offset (чаще всего 0)
    offset = 0
    pos = locate(doc, items, toc_last, offset)
    res["located"] = sum(p is not None for p in pos)
    # собираем текст между найденными заголовками
    pages = [page_lines(doc, i) for i in range(len(doc))]
    learn_vocab(pages)
    stack = []
    # запасное правило: заголовок в тексте не найден -> раздел начинается с начала страницы из оглавления
    # (но не раньше предыдущего найденного заголовка); такие разделы помечаем approx
    approx, prev = set(), (toc_last + 1, 0)
    for k, (p, (num, name, page)) in enumerate(zip(pos, items)):
        if p is None:
            p = max((min(len(doc) - 1, page - 1 + offset), 0), prev)
            pos[k] = p; approx.add(k)
        prev = p
    res["approx"] = [f"{(items[k][0] + ' ') if items[k][0] else ''}{items[k][1]}"[:80] for k in sorted(approx)]
    # ненумерованные пункты ПОСРЕДИ оглавления (в оглавлении книги номера не напечатаны): родитель - пронумерованный пункт
    # с наибольшей (страница, порядок) не позже их страницы; помечаем parent_guess. Пункты до первого нумерованного и после
    # закрывающего блока (Список литературы, Приложения, Критерии оценки качества) остаются верхнего уровня.
    TOP = re.compile(r"^(Список|Приложени|Критерии оценки|Термины|Оглавление)", re.I)
    guess, seen_num, closed = {}, False, False
    for k, (num, name, page) in enumerate(items):
        if num:
            seen_num = True
        elif seen_num and not closed:
            if TOP.match(name):
                closed = True
            else:
                cand = [(pg, j) for j, (n2, _, pg) in enumerate(items) if n2 and pg <= page and j != k]
                if cand:
                    guess[k] = items[max(cand)[1]][0]
    marks = [(p, it) for p, it in zip(pos, items) if p]
    for k, (p, (num, name, page)) in enumerate(marks):
        end = marks[k + 1][0] if k + 1 < len(marks) else (len(doc) - 1, len(pages[-1]))
        ik = items.index((num, name, page))
        hl = 1 if ik in approx else heading_lines(pages[p[0]], p[1], num, name)
        lines = []
        for pi in range(p[0], end[0] + 1):
            a = p[1] + hl if pi == p[0] else 0
            b = end[1] if pi == end[0] else len(pages[pi])
            if page_marks:
                lines.append(f"⟦p{pi + 1}⟧")
            lines += pages[pi][a:b]
        pn = guess.get(ik)
        d = depth(num) if num else (depth(pn) + 1 if pn else 1)
        label = (num + " " if num else "") + name
        stack = stack[:d - 1] + [label] * 0
        res["sections"].append({"num": num, "title": name, "depth": d, "page_from": p[0] + 1, "page_to": end[0] + 1,
                                "approx": ik in approx, "parent_guess": pn,
                                "head": "" if ik in approx else " ".join(pages[p[0]][p[1]:p[1] + hl]), "text": join_lines(lines)})
    # путь "глава > подглава": по нумерации, предки ищем по префиксу номера
    by_num = {s["num"]: s for s in res["sections"] if s["num"]}
    def numpath(n):
        path = []
        while n:
            if n in by_num:
                path.insert(0, f"{n} {by_num[n]['title']}")
            n = n.rsplit(".", 1)[0] if "." in n else None
        return path
    for s in res["sections"]:
        if s["num"]:   # предки по номеру, последнее звено - сам раздел (номера в книге бывают повторены)
            par = s["num"].rsplit(".", 1)[0] if "." in s["num"] else None
            s["path"] = numpath(par) + [f"{s['num']} {s['title']}"]
        else:
            s["path"] = [s["title"]]
        if not s["num"] and s.get("parent_guess") in by_num:
            s["path"] = numpath(s["parent_guess"]) + [s["title"]]
        # заголовок чанка: книга + цепочка от главы до раздела; идёт в начало текста, чтобы поиск и модель видели контекст
        chain = " › ".join(("Глава " + x) if i == 0 and re.match(r"^\d+ ", x) else x for i, x in enumerate(s["path"]))
        # kind: refs - список литературы (в нарезку для поиска не идёт); text - всё остальное, включая сокращения и термины
        s["kind"] = "refs" if re.match(r"^Список литературы", s["title"], re.I) else "text"
        s["header"] = f"Книга: {res['book']}\nРаздел: {chain}"
        s["chunk"] = s["header"] + "\n\n" + s["text"]
    res["missing"] = res["approx"]
    return res


def skip_pages(pdf):
    """Страницы, которые не нужны ни таблицам, ни картинкам: начало книги (обложка, оглавление - всё до первого раздела)
    и страницы списка литературы. Первая и последняя страница литературы НЕ пропускаются: на них могут стоять конец
    предыдущего и начало следующего раздела (там бывают таблицы). Возвращает {"front": [...], "refs": [...]} (номера с 1)."""
    return skipped_of(build(pdf))


def skipped_of(r):
    """То же по готовому результату build."""
    out = {"front": [], "refs": []}
    if not r["sections"]:
        return out
    out["front"] = list(range(1, r["sections"][0]["page_from"]))
    for s in r["sections"]:
        if re.match(r"^Список литературы", s["title"], re.I):
            out["refs"] += list(range(s["page_from"] + 1, s["page_to"]))
    return out


def attach(res, tables, figures):
    """Таблицы и картинки остаются целыми и отдельными; в разделе лежат только ссылки на них. Раздел определяется по странице:
    если на странице начинается несколько разделов, берём последний, начавшийся на ней или раньше (по y-координате уточнить
    нельзя: её в tables.json нет), такие случаи помечаем ambiguous."""
    secs = res["sections"]
    for s in secs:
        s["tables"], s["figures"] = [], []

    def owner(page):
        cand = [i for i, s in enumerate(secs) if s["page_from"] <= page <= s["page_to"]]
        if not cand:
            return None, False
        starts_here = [i for i in cand if secs[i]["page_from"] == page]
        return (starts_here[-1] if len(starts_here) > 1 else cand[-1]), len(starts_here) > 1
    amb = 0
    for t in tables:
        i, a = owner(int(t["pages"][0]))
        if i is not None:
            secs[i]["tables"].append({"n": t["n"], "pages": t["pages"], "ambiguous": a}); amb += a
    for f in figures:
        if "page" not in f:
            continue
        i, a = owner(int(f["page"]))
        if i is not None:
            secs[i]["figures"].append({"page": f["page"], "source": f.get("source", ""), "ambiguous": a}); amb += a
    res["links_ambiguous"] = amb


if __name__ == "__main__":
    pdf = sys.argv[1]
    r = build(pdf)
    out = ROOT / "work" / "pipeline" / Path(pdf).stem
    out.mkdir(parents=True, exist_ok=True)
    tj, fj = out / "tables.json", out / "figures.json"
    if r["sections"] and tj.exists():
        attach(r, json.load(open(tj, encoding="utf-8")), json.load(open(fj, encoding="utf-8")) if fj.exists() else [])
    with open(out / "chunks.jsonl", "w", encoding="utf-8") as f:   # по строке на раздел с текстом (пустые разделы-родители пропущены)
        for k, sec in enumerate(r["sections"]):
            if sec["text"].strip() and sec["kind"] != "refs":
                f.write(json.dumps({"id": f"{k:03d}", "num": sec["num"], "path": sec["path"], "pages": [sec["page_from"], sec["page_to"]],
                                    "approx": sec["approx"], "tables": [t["n"] for t in sec.get("tables", [])],
                                    "figures": [x["page"] for x in sec.get("figures", [])], "text": sec["chunk"]}, ensure_ascii=False) + "\n")
    json.dump(r, open(out / "sections.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(out / "sections.md", "w", encoding="utf-8") as f:
        for s in r["sections"]:
            f.write(f"{'#' * min(6, s['depth'])} {(s['num'] + ' ') if s['num'] else ''}{s['title']}  (стр. {s['page_from']}-{s['page_to']})\n")
            f.write(f"путь: {' > '.join(s['path'])}\n")
            if s.get("tables") or s.get("figures"):
                f.write(f"таблицы: {[t['n'] for t in s.get('tables', [])]}  картинки (стр.): {[x['page'] for x in s.get('figures', [])]}\n")
            f.write(f"\n{s['text'][:1500]}{'...' if len(s['text']) > 1500 else ''}\n\n")
    print(f"пунктов в оглавлении {r['toc_items']}, найдено в тексте {r.get('located')}, разделов {len(r['sections'])}")
    for m in r.get("missing", [])[:15]:
        print("  не найден:", m[:90])
