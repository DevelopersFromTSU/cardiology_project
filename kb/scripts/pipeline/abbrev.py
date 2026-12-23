"""Расшифровка сокращений для поиска.

parse_abbrev(sections) -> {сокращение: расшифровка} из раздела «Список сокращений» самой книги.
expand(text, abbr)     -> текст, где первое вхождение каждого сокращения в чанке дополнено расшифровкой в скобках: «АГ (артериальная гипертензия)».

Исходный текст чанка не меняется: расшифрованный вариант кладётся в поле search_text (по нему строится вектор), см. assemble_book.
Сокращение с несколькими разными расшифровками в книге не расшифровывается (неоднозначно); расшифровка не добавляется, если она уже стоит рядом."""
import re

# сокращение: заглавная буква, дальше буквы/цифры/дефис/слэш (иАПФ, ЭхоКГ, CKD-EPI, СН-нФВ, ДАД/САД)
ABBR = r"[A-ZА-ЯЁ][A-Za-zА-ЯЁа-яё0-9\-/]{1,14}"
ENTRY = re.compile(r"(?:(?<=\s)|^)(" + ABBR + r")\s+[—–]\s+")
MAXLEN = 70
MAX_PER_CHUNK = 6      # больше не расшифровываем: чанк не должен превращаться в словарь


def parse_abbrev(sections):
    """Ищет раздел со списком сокращений (название содержит «сокращен»), разбирает «X — расшифровка» подряд."""
    sec = next((s for s in sections if "сокращен" in s["path"][-1].lower() and len(s["text"]) > 100), None)
    if not sec:
        return {}
    text = " ".join(sec["text"].split())
    hits = list(ENTRY.finditer(text))
    found = {}
    for i, m in enumerate(hits):
        end = hits[i + 1].start() if i + 1 < len(hits) else len(text)
        exp = text[m.end():end].strip(" ;,.")
        if not exp or len(exp) > MAXLEN * 2:
            continue
        found.setdefault(m.group(1), set()).add(exp)
    if len(found) < 10:                                # список без тире: «АГ артериальная гипертония АД артериальное давление …»
        found = {}
        cur, words = None, []
        for w in text.split():
            if re.fullmatch(r"[a-zа-я]{0,2}[A-ZА-ЯЁ][A-Za-zА-ЯЁа-яё0-9\-/]*", w) and sum(ch.isupper() for ch in w) >= 2 or (cur is None and re.fullmatch(ABBR, w)):
                if cur and words:
                    found.setdefault(cur, set()).add(" ".join(words))
                cur, words = w, []
            elif cur:
                words.append(w)
        if cur and words:
            found.setdefault(cur, set()).add(" ".join(words))
        found = {k: v for k, v in found.items() if all(x[:1].islower() for x in v)}
    out = {}
    for k, vs in found.items():
        if len(vs) == 1:                               # неоднозначные пропускаем
            exp = next(iter(vs))
            out[k] = exp if len(exp) <= MAXLEN else exp[:MAXLEN].rsplit(" ", 1)[0]
    return out


def expand(text, abbr):
    """Первое вхождение каждого известного сокращения -> «СОКР (расшифровка)». Заголовок чанка (до пустой строки) тоже обрабатывается."""
    if not abbr:
        return text
    low = text.lower()
    marks = []
    for m in re.finditer(r"(?<![\w\-/])(" + ABBR + r")(?![\w\-/])", text):
        k = m.group(1)
        if k not in abbr or any(k == x[2] for x in marks):
            continue
        exp = abbr[k]
        if exp.lower()[:14] in low:                    # расшифровка уже есть в чанке («артериальная гипертензия (АГ)»)
            continue
        if text[m.end():m.end() + 1] == "(" or text[max(0, m.start() - 1):m.start()] == "(":
            continue
        marks.append((m.start(), m.end(), k))
        if len(marks) >= MAX_PER_CHUNK:
            break
    out, pos = [], 0
    for a, b, k in marks:
        out.append(text[pos:b]); out.append(f" ({abbr[k]})"); pos = b
    out.append(text[pos:])
    return "".join(out)
