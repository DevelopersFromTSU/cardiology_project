"""Исправление прочитанного с картинки текста по словам из книг и пометка сомнительных мест.
Слова и пары соседних слов берутся из текстового слоя PDF (n-граммы 1 и 2); описания картинок туда не входят.
  1. Буквы другого алфавита («Кlacс» -> «Класс»): слово из книг выглядит так же — заменяем. Короткие слова (до 4 букв) — только если
     все буквы совпадают на вид точно («OKC» -> «ОКС»): «mг» может быть и «мг», и «пг».
  2. Опечатка («неотложююго» -> «неотложного»): слова нет в книгах, похожее есть ровно одно (или соседние слова уверенно выбирают одно) и модель сама читала это место неуверенно — заменяем.
     Если читали две модели, заменяем только на то, что независимо прочитала вторая: иначе верное, но редкое слово («повысился», «очевидцем») подменяется похожим из книг.
  3. Всё остальное сомнительное не трогаем, а помечаем: неуверенное чтение, несколько вариантов, разные ответы двух моделей.
Числа, знаки сравнения и единицы измерения не исправляются никогда, только помечаются.
    repair(text, conf=None, other=None, lost=0) -> {"text", "fixes": [{was, now, why}], "doubts": [{what, why}]}"""
import collections, functools, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "work/reading/books_text.json"
LOW, SURE = 0.80, 0.97        # ниже LOW — место сомнительное; от SURE — модель уверена, слово вне словаря не трогаем
UNITS = {"мг", "мкг", "г", "кг", "мл", "л", "дл", "ммоль", "мкмоль", "нг", "пг", "мм", "рт", "ст", "мин", "ч", "сут", "уд", "см", "ме", "ед", "с"}
# одинаковые или почти одинаковые на вид знаки сводятся к одному
LOOK = {**dict(zip("abcdehiklmnoprtuxy", "авсдениклмпоргтиху")), "0": "о", "ё": "е", "й": "и", "γ": "г", "|": "л", "№": "н"}
SAME = dict(zip("ABCEHKMOPTXYaceopxy", "АВСЕНКМОРТХУасеорху"))   # буквы, одинаковые на вид точно
WORD = re.compile(r"[A-Za-zА-Яа-яЁёΓγ№|][A-Za-zА-Яа-яЁёΓγ№|0-9]*")


def look(w):
    return "".join(LOOK.get(c, c) for c in w.lower().replace("Γ".lower(), "г"))


def cyr(w):
    return bool(re.fullmatch(r"[А-Яа-яЁё]+", w))


def build_books():
    import fitz
    out = {}
    for d in sorted((ROOT / "work/pipeline").iterdir()):
        for p in list((ROOT.parent / "pipeline/data").rglob(d.name + "*.pdf"))[:1]:
            with fitz.open(p) as doc:
                out[d.name] = re.sub(r"[-­‐]\s*\n\s*(?=[а-яё])", "", "\n".join(pg.get_text() for pg in doc))
    CACHE.parent.mkdir(parents=True, exist_ok=True); CACHE.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


@functools.lru_cache(1)
def lexicon():
    books = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else build_books()
    uni, bi, case = collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
    for t in books.values():
        ws = WORD.findall(t); lw = [w.lower() for w in ws]
        uni.update(lw); bi.update(zip(lw, lw[1:]))
        for w, l in zip(ws, lw):
            case[l][w] += 1
    uni = collections.Counter({w: n for w, n in uni.items() if n > 1 or cyr(w)})
    by = collections.defaultdict(list); ln = collections.defaultdict(list); pre = set()
    for w in uni:
        by[look(w)].append(w)
        if cyr(w) and len(w) > 3:
            ln[len(w)].append((w, look(w)))
        for k in range(5, len(w)):
            pre.add(w[:k])
    return uni, bi, by, ln, pre, case


def near(a, b, k):
    """Расстояние правки, не больше k (иначе k+1)."""
    if abs(len(a) - len(b)) > k:
        return k + 1
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1):
            q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (x != y)))
        if min(q) > k:
            return k + 1
        p = q
    return p[-1]


def like_case(new, old, case):
    """Регистр исправленного слова — как у прочитанного; сокращения — как в книгах."""
    up = case[new].most_common(1)[0][0] if case.get(new) else new
    if sum(c.isupper() for c in up) > 1:
        return up
    big = sum(c.isupper() for c in old)
    return new.upper() if len(old) > 2 and big > 0.7 * len(old) else new[:1].upper() + new[1:] if old[:1].isupper() else new


def rank(cands, prev, nxt, uni, bi):
    return sorted(((5 * (bi[(prev, c)] > 0) + 5 * (bi[(c, nxt)] > 0) + min(4, len(str(uni[c]))), c) for c in cands), reverse=True)


def turns(w):
    """Сколько раз внутри слова меняется алфавит."""
    k = ["r" if re.match("[А-Яа-яЁё]", c) else "l" for c in w if c.isalpha()]
    return sum(a != b for a, b in zip(k, k[1:]))


def bare(s):
    """Для сравнения двух ответов: только буквы, цифры и знаки, меняющие смысл (< > ≤ ≥ % + стрелки, запятая внутри числа)."""
    sys.path.insert(0, str(ROOT / "scripts/eval"))
    from eval_read import norm
    return re.sub(r"[^\w<>≤≥%+/*↑↓→.,]|(?<!\d)[.,]|[.,](?!\d)", "", norm(s).lower())


def repair(text, conf=None, other=None, lost=0):
    if re.fullmatch(r"[\s↑↓→←↗↘↙↖]+", text) and len((other or "").strip()) <= 1:       # в рамку попала только стрелка
        return {"text": text, "fixes": [], "doubts": []}
    uni, bi, by, ln, pre, case = lexicon()
    conf = conf if conf and len(conf) == len(text) else None
    heard = {w.lower() for w in WORD.findall(repair(other)["text"])} if other is not None else None      # слова, которые прочитала вторая модель
    ms = list(WORD.finditer(text)); low = [m.group().lower() for m in ms]
    fixes, doubts, out, at = [], [], [], 0
    for i, m in enumerate(ms):
        w, l = m.group(), low[i]; c = min(conf[m.start():m.end()]) if conf else None; new = why = None
        prev, nxt = low[i - 1] if i else "", low[i + 1] if i + 1 < len(ms) else ""
        mixed = bool(re.search(r"[A-Za-zΓγ№|]", w)) and bool(re.search(r"[А-Яа-яЁё]", w))
        if re.fullmatch(r"[lI1|]{2,3}[aа]|[lI|]{2,3}[bЬь]", w) and prev in ("еок", "eok", "рко", "класс"):     # класс рекомендаций: только l и I, смысл однозначен
            new = "I" * (len(w) - 1) + ("a" if w[-1] in "aа" else "b"); why = "класс рекомендаций"
        elif l in uni and not mixed and (cyr(w) or uni[l] >= 3):
            pass
        else:
            same = rank([x for x in by.get(look(w), []) if x != l], prev, nxt, uni, bi)
            strict = "".join(SAME.get(c, c) for c in w)
            if len(w) <= 4:
                if len(w) > 1 and cyr(strict) and strict.lower() in uni and strict.lower() not in UNITS:
                    new, why = strict, "алфавит"
                elif mixed:
                    doubts.append({"what": w, "why": "смешаны русские и латинские буквы"})
                elif not cyr(w):
                    doubts.append({"what": w, "why": "короткое слово, которого нет в книгах"})
            elif same and (len(same) == 1 or same[0][0] > same[1][0]) and turns(same[0][1]) <= turns(w):      # в самих книгах «CУИQT» набрано с латинской C: хуже не делаем
                new, why = same[0][1], "алфавит"
            elif len(w) >= 5 and (cyr(w) or mixed):
                k = 2 if len(w) >= 9 else 1; L = look(w); best = {}
                for n in range(len(w) - k, len(w) + k + 1):
                    for x, lx in ln.get(n, ()):
                        d = near(L, lx, k)
                        if d <= k:
                            best.setdefault(d, []).append(x)
                known = cyr(w) and l[:max(5, len(l) - 2)] in pre        # другая форма слова из книг: «нестабильна» при «нестабильная»
                if heard is not None and l in heard:
                    pass                                                # слова нет в книгах, но обе модели прочитали его одинаково
                elif best and not known and not (c is not None and c >= SURE):
                    r = rank(best[min(best)], prev, nxt, uni, bi)
                    if ((len(r) == 1 or r[0][0] - r[1][0] >= 4) and conf) if heard is None else r[0][1] in heard:
                        new, why = r[0][1], "опечатка"
                    else:
                        doubts.append({"what": w, "why": "похоже на: " + ", ".join(x for _, x in r[:3])})
                elif not known and (c is None or c < SURE):
                    doubts.append({"what": w, "why": "слова нет в книгах"})
            elif mixed:
                doubts.append({"what": w, "why": "смешаны русские и латинские буквы"})
        if new and (new if len(w) <= 4 else like_case(new, w, case)) != w:
            now = new if why == "класс рекомендаций" or len(w) <= 4 else like_case(new, w, case)
            fixes.append({"was": w, "now": now, "why": why}); out += [text[at:m.start()], now]; at = m.end()
        elif c is not None and c < LOW and not any(d["what"] == w for d in doubts):
            doubts.append({"what": w, "why": "прочитано неуверенно"})
    fixed = "".join(out) + text[at:]
    if conf:
        for m in re.finditer(r"[<>≤≥±]?\s?\d[\d.,/–-]*\s?%?|[<>≤≥*]+", text):
            if min(conf[m.start():m.end()]) < LOW:
                doubts.append({"what": m.group().strip(), "why": "число или знак прочитаны неуверенно"})
    if lost >= 2:
        doubts.append({"what": "", "why": f"часть вырeза не прочитана (букв вне строк: {lost})".replace("вырeза", "выреза")})
    if not re.search(r"\w", text):
        doubts.append({"what": "", "why": "текст не прочитан"})
    if "\ufffd" in text:
        doubts.append({"what": text, "why": "есть нечитаемый знак"})
    if other is not None and bare(repair(other)["text"]) != bare(fixed):
        doubts.append({"what": other, "why": "вторая модель прочитала иначе"})
        num = lambda t: re.findall(r"\d+(?:[.,]\d+)?|[<>≤≥%]", bare(t))
        if num(fixed) != num(repair(other)["text"]) and num(fixed):
            doubts.append({"what": " ".join(num(fixed)), "why": "числа прочитаны по-разному"})
    return {"text": fixed, "fixes": fixes, "doubts": doubts}
