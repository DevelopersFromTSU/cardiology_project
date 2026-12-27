"""Оценка чанков: насколько система уверена, что чанк собран верно. Это не вероятность, а список причин усомниться.

Каждая причина: code, level (error | warn | info), text. Пометка «проверить» ставится при любой ошибке или при оценке ниже THR.
Оценка = произведение весов причин (для сортировки в интерфейсе). Проверка человеком снимает пометку, пока текст чанка не изменился."""
import hashlib, re

import edits
from layout import PUA, letters

THR = 0.8          # ниже — «проверить»: достаточно одной причины уровня warn
W = {"error": 0.4, "warn": 0.75, "info": 0.95}
MIX = re.compile(r"\b(?=\w*[а-яё])(?=\w*[a-z])[а-яёa-z]{3,}\b", re.I)
LAT, CYR = set("aceopxyABCEHKMOPTX"), set("асеорхуАВСЕНКМОРТХ")      # буквы-двойники: выглядят одинаково, для поиска это разные слова


def twins(w):
    """Слово, набранное вперемешку двойниками («Cтадии» с латинской C). «ИМпST», «СУИQT» — обычные сокращения, не ошибка."""
    lat, cyr = [x for x in w if x.isascii()], [x for x in w if not x.isascii()]
    return all(x in LAT for x in lat) or all(x in CYR for x in cyr)


NUM = re.compile(r"\d+(?:[.,]\d+)?")
nums = lambda t: {x.replace(",", ".") for x in NUM.findall(t)}


def text_hash(t):
    return hashlib.sha1(letters(t).encode()).hexdigest()[:12]


def r(code, level, text):
    return {"code": code, "level": level, "text": text}


def text_reasons(c, loc, approx):
    body = c["text"].partition("\n\n")[2]
    out = []
    if not c.get("edited"):
        if loc["found"] < 0.9:
            out.append(r("not_in_pdf", "error", f"{round((1 - loc['found']) * 100)}% текста не найдено на странице PDF"))
        elif loc["found"] < 0.985:
            out.append(r("not_in_pdf", "warn", f"{round((1 - loc['found']) * 100, 1)}% текста не найдено на странице PDF"))
    if body[:1].islower():
        out.append(r("cut_start", "warn", "начинается с середины предложения"))
    if re.search(r"[а-яёa-z,(–-]$", body) and len(body) > 60:
        out.append(r("cut_end", "info", "конец без точки: пункт списка или оборванная фраза"))
    if len(body) < 60:
        out.append(r("tiny", "warn", "слишком короткий, без контекста"))
    if c["section"] in approx:
        out.append(r("approx_heading", "warn", "заголовок раздела в тексте не найден, начало взято по номеру страницы"))
    return out


def common_reasons(t):
    out = []
    if PUA.search(t):
        out.append(r("glyph", "error", "нечитаемые символы шрифта"))
    if "[?]" in t:
        out.append(r("unread", "error", "модель не разобрала слово: стоит [?]"))
    if "⟦" in t or "[[" in t:
        out.append(r("marks", "error", "остались служебные метки"))
    mix = sorted({w for w in MIX.findall(t) if twins(w)})
    words = [w for w in mix if not re.match(r"I", w)]                 # «IIaС» — класс рекомендации: на смысл не влияет
    if mix:
        out.append(r("mixed", "warn" if words else "info", "латинские буквы среди русских: " + ", ".join((words or mix)[:4])))
    return out


def object_reasons(o, words):
    """words — текст области таблицы из PDF (для сверки чисел)."""
    out = []
    if words and o.get("box"):                             # текст под рамкой уходит из разделов: он обязан остаться в самом объекте
        have = letters(o["text"] + (o["title"] or "") + (o.get("caption") or ""))
        ws = [w for w in words.split() if len(letters(w)) > 2]
        gone = [w for w in ws if letters(w) not in have]
        if len(gone) > max(1, 0.05 * len(ws)):
            out.append(r("box_text", "error", f"в рамке есть текст, которого нет в описании ({len(gone)} слов): " + " ".join(gone[:8])))
    if not (o["title"] or o.get("caption")):
        out.append(r("no_title", "warn", "нет названия"))
    if o.get("stale"):
        out.append(r("stale_edit", "warn", "ручная правка сделана для прежней версии: объект с тех пор прочитан заново"))
    if o["type"] == "table":
        if not o["rows"]:
            return out + [r("empty", "error", "пустая таблица")]
        for p in o.get("problems", [])[:3]:
            out.append(r("grid", "warn", f"сетка таблицы: {p}"))
        if len({len(x) for x in o["rows"]} - {1}) > 1:                # строка из одной ячейки — подзаголовок на всю ширину
            out.append(r("columns", "warn", "в строках разное число колонок"))
        cells = [x for row in o["rows"] for x in row]
        if len(cells) > 8 and sum(not x for x in cells) > 0.4 * len(cells):
            out.append(r("empty_cells", "warn", "больше 40% ячеек пустые: возможно, сбиты колонки"))
        if o.get("split_joint"):
            out.append(r("joint", "info", "строка склеена через разрыв страницы"))
        for d in o.get("joint_doubts") or []:                         # только чанкам на страницах стыка (см. build)
            pa, pb = d["pages"]
            out.append({**r("joint_doubt", "warn", f"стык таблицы, стр. {pa}→{pb}: {d['text']}"), "pages": [pa, pb]})
        if words and not o.get("edited"):
            miss = nums(words) - nums(o["text"] + " " + o["title"])
            if miss:
                out.append(r("lost_numbers", "error", "числа есть в PDF, но не в таблице: " + ", ".join(sorted(miss)[:8])))
        return out
    if o.get("error"):
        out.append(r("vision_error", "error", "картинка не прочитана: модель не ответила"))
    elif len(o["text"].strip()) < 20:
        out.append(r("empty", "error", "у картинки почти нет описания"))
    if o.get("edited") or o.get("fixed"):
        return out
    if not o.get("checked") and not o.get("error"):       # слова сверяются ниже, а верность стрелок и веток кодом не проверить
        who = "разобрал код (OCR и линии)" if o.get("by") == "cv" else "прочитала модель"
        out.append(r("unchecked", "warn", f"картинку {who}: сверьте стрелки, ветки и числа с оригиналом"))
    blocks = o.get("blocks") or []
    text = letters(o["text"] + (o["title"] or "") + (o.get("caption") or ""))
    lost = [b["text"] for b in blocks if len(letters(b["text"])) >= 3 and letters(b["text"]) not in text]
    if lost and len(lost) > 0.1 * len(blocks):
        out.append(r("blocks_lost", "warn", f"в описание не вошли блоки картинки ({len(lost)} из {len(blocks)}): " + "; ".join(" ".join(x.split())[:40] for x in lost[:3])))
    miss = nums(" ".join(b["text"] for b in blocks)) - nums(o["text"] + " " + (o["title"] or "") + " " + (o.get("caption") or ""))
    if miss:
        out.append(r("lost_numbers", "error", "числа есть на картинке, но не в описании: " + ", ".join(sorted(miss)[:8])))
    if o.get("restored"):
        out.append(r("disputed", "warn", "модель спорила сама с собой при сверке картинки"))
    for d in o.get("doubts") or []:                    # сомнения разбора картинки без модели — чанкам с этим местом
        if d.get("kind") == "ocr":                     # OCR не уверен в строке: число могло прочитаться неверно
            out.append(r("ocr_doubt", "warn", f"{d['text']}: {d['src'][:120]}"))
        elif d.get("kind") == "loose":                 # блок схемы, к которому не нашлось ни одной линии
            out.append({**r("loose_block", "warn", f"{d['text']}: {d['src'][:120]}"),
                        "about": [x.strip()[:20] for x in d["src"].split(";")]})
        elif d.get("kind") == "reading":               # инфографика, график: текст есть, связей между частями нет
            out.append(r("reading_order", "warn", d["text"]))
        elif d.get("kind") == "cell":                  # число шкалы риска: чтения разошлись или не растёт с соседними
            out.append({**r("cell_doubt", "warn", f"число шкалы ({d['src'][:40]}) {d['text'][:160]}"),
                        "about": [d["src"].split(",")[0][:20]]})
        else:                                          # связь блок-схемы без наконечника
            out.append({**r("edge_doubt", "warn", f"связь схемы «{d['src'][:30]}» -> «{d['dst'][:30]}»: {d['text']}"),
                        "about": [d["src"][:20], d["dst"][:20]]})
    return out


def verdict(reasons, review):
    """Причины и проверка человеком -> оценка и пометка «проверить»."""
    score = 1.0
    for x in reasons:
        score *= W[x["level"]]
    bad = bool(review and review["status"] == "bad")
    need = bad or (not review and (score < THR or any(x["level"] == "error" for x in reasons)))
    return {"score": round(0.0 if bad else 1.0 if review else score, 2), "needs_review": need, "reasons": reasons, "review": review}


def build(chunks, objs, layout, approx, words, E):
    """-> {id чанка: {score, needs_review, reasons, review}}"""
    obj_r = {i: object_reasons(o, words.get(i, "")) for i, o in objs.items()}
    out = {}
    for c in chunks:
        rs = common_reasons(c["text"]) + (text_reasons(c, layout["chunks"][c["id"]], approx) if c["type"] == "text" else obj_r.get(c.get("object"), []))
        p0 = c.get("page") or 0
        p1 = c.get("page_end") or p0
        rs = [x for x in rs if "pages" not in x or (p0 and p0 <= x["pages"][1] and p1 >= x["pages"][0])]   # причина про стык — чанкам его страниц
        flat = " ".join(c["text"].split())
        rs = [x for x in rs if "about" not in x or any(a and a in flat for a in x["about"])]           # связь схемы — чанкам с её блоками
        out[c["id"]] = verdict(rs, edits.review_of(E, c["text"]))
    return out
