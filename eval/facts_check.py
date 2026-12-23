"""Проверка шага «факты из анкеты». Эталон берётся из самой анкеты: числа, ответы «да/нет», препараты.

Что считается:
  поля         — верно ли передан каждый ответ: точность (среди названных), полнота (среди всех), F1;
  отрицания    — «да» превратилось в «нет», «нет» в «да», а не отмеченный в списке диагноз — в «отрицает»;
  лишние числа — числа в фактах, которых нет в анкете (приписанные). Остальные приписанные факты ищет судья (eval.judge)."""
import re

from backend.intents import answer_to

UNKNOWN = r"не знаю|не помн|не измер|нет ответа|затрудн"
# поле: (часть вопроса, что искать в фактах)
YES_NO = {
    "боль в груди": ("давящие, жгучие", r"\bбол(?:ь|и|ей|ью)\b|дискомфорт|давящ|жгуч"),
    "одышка": ("одышка при обычной ходьбе", r"одышк|нехватк\w* воздуха"),
    "сердцебиение": ("сердцебиения", r"сердцебиен|переб[оo]|замиран|аритми|кувыркан"),
    "обмороки и слабость": ("потери сознания", r"обморок|синкоп|головокруж|потер\w* сознания|потемнен|слабост"),
    "досаливание": ("подсаливать", r"сол[ьи]|солит|досалив|подсалив"),
    "курение": ("Вы курите", r"кур[ие]|курен|сигарет"),
    "алкоголь": ("Употребляете ли вы алкоголь", r"алкогол|спиртн|вин[оа]\b|пив[оа]\b"),
    "семейный анамнез": ("кровных родственников", r"родственник|наследств|семейн|у (?:матери|отца|брата|сестры)|\b(?:мать|отец|брат|сестра)\b"),
    "аллергия": ("аллергия на какие-нибудь", r"аллерг|непереносим"),
    "операции": ("операции на сердце", r"операци|вмешательств|стент|шунтир|кардиостимул"),
}
DIAGNOSES = {
    "гипертония": ("Гипертония", r"гиперто|артериальн\w* гиперт|\bАГ\b"),
    "ИБС": ("Ишемическая болезнь", r"ишемическ|\bИБС\b"),
    "инфаркт": ("Инфаркт", r"инфаркт|\bИМ\b"),
    "инсульт": ("Инсульт", r"инсульт|\bОНМК\b"),
    "диабет": ("Сахарный диабет", r"диабет|\bСД\b"),
}
NUMBERS = {
    "возраст": ("ФИО", r"возраст:?\s*(\d+)"),
    "рост": ("ФИО", r"рост:?\s*(\d+)"),
    "вес": ("ФИО", r"вес:?\s*(?:около\s*)?(\d+(?:[.,]\d+)?)"),
    "рабочее АД": ("рабочее", None),
    "максимальное АД": ("самое высокое давление", None),
    "пульс": ("обычно пульс", None),
}
NOT_DRUGS = set("""таблетки таблетка утром вечером день дня раза раз после перед еды ночь обед принимаю пью каждый
иногда название помню дозировку дозировка лекарства препараты витамины половинка половина""".split())


def _nums(s: str) -> set[str]:
    return {x.replace(",", ".").lstrip("0") or "0" for x in re.findall(r"\d+(?:[.,]\d+)?", s)}


def parse(facts: str) -> list[tuple[str, list[str]]]:
    """Строки фактов как (показатель, [значения]): «Одышка: Отрицает», «Боль: за грудиной; 7 минут»"""
    out = []
    for line in facts.splitlines():
        head = re.match(r"\W*(\d)\.\s*[А-ЯЁ ,-]{6,}:?", line)      # заголовок раздела — не факт
        label = "семейный анамнез" if head and head.group(1) == "7" else ""
        for x in re.split(r"(?<=[а-яё)\d])\.\s(?=[А-ЯЁ])", line[head.end():] if head else line):
            x = x.strip(" -•*—\t.")
            m = re.match(r"([^:;]{3,80}):\s+(.+)", x)
            name, value = (m.group(1), m.group(2)) if m else (label, x)
            parts = [s.strip(" .") for s in value.split(";") if s.strip(" .")]
            if parts:
                out.append((name, parts))
    return out


def lines(facts: str) -> list[str]:
    """Отдельные утверждения для судьи; «не указано» и «данных нет» — не факты"""
    return [f"{name}: {s}" if name and not re.match(r"[^:]{3,40}: ", s) else s for name, parts in parse(facts) for s in parts
            if not re.search(r"не указан|данных нет|нет данных|не исследован|не отмечен", s, re.I) and (name or len(s) > 4)]


def _polarity(text: str, start: int = 0, end: int = 0) -> str:
    """yes | no | unknown | unmarked — что сказано о слове на месте start…end (или обо всём показателе)"""
    c = text.lower()
    if re.match(r"\W*да\b", c) or re.match(r"[^;]{0,120}?[—–:]\s*да\b", c[end:]):
        return "yes"
    if re.search(r"в списке[^.]{0,40}не отмеч|не отмечен|не указан", c):
        return "unmarked"
    if re.search(r"не исследован|данных нет|нет данных|не знает|неизвестн|не помнит|не измер|не уточн", c):
        return "unknown"
    before, after = c[:start], c[end:]
    if re.search(r"отрица|\bнет\b|\bбез\b|отсутству|никогда|\bне\s+(?:\w+\s+){0,2}$", before[-60:]) or \
       re.match(r"\w*[^,.]{0,60}?(?:\bнет\b|отрица|отсутству|\bне (?:было|беспоко|отмеча|употреб|кур|дел|провод|выявл|имеет|привыч|подсал|досал))", after):
        return "no"
    return "yes"


def _find(rx: str, facts: list[tuple[str, list[str]]]) -> str | None:
    """Слово ищется в значениях; если его там нет, а показатель о нём («Одышка: Отрицает») — по началу значения"""
    found = []
    for name, parts in facts:
        denied = re.match(r"\W*отрица", name, re.I)
        inside = [(s, m) for s in parts for m in [re.search(rx, s, re.I)] if m]
        if inside:
            found += ["no" if denied else _polarity(s, m.start(), m.end()) for s, m in inside]
        elif re.search(rx, name, re.I):
            found.append(_polarity(parts[0]))
    # «да» с подробностями важнее общей фразы: «боль 10 минут» и рядом «боль в покое отрицает»
    return next((v for v in ("yes", "no", "unmarked", "unknown") if v in found), None)


def _drugs(answer: str) -> list[str]:
    words = [w for part in re.split(r"[,;\n+]| и ", answer) for w in re.findall(r"[А-Яа-яЁёA-Za-z-]{4,}", part)[:1]]
    return [w for w in dict.fromkeys(x.lower() for x in words) if w not in NOT_DRUGS]


def check(anketa: str, facts: str) -> dict:
    """→ {"fields": [{field, gold, got, ok}], "negation": [...], "extra_numbers": [...], tp, named, gold}"""
    said, low = parse(facts), facts.lower()
    fnum, out = _nums(facts), []

    def add(field, gold, got, ok):
        out.append({"field": field, "gold": gold, "got": got, "ok": ok})

    for name, (q, rx) in NUMBERS.items():
        a = answer_to(anketa, q)
        if rx:
            m = re.search(rx, a, re.I)
            a = m.group(1) if m else ""
        want = _nums(a)
        if not want or re.search(UNKNOWN, a.lower()):
            continue
        hit = want & fnum
        add(name, a, ", ".join(sorted(hit)) or None, hit == want)
    for name, (q, rx) in YES_NO.items():
        a = answer_to(anketa, q).lower()
        if not a:
            continue
        gold = "unknown" if re.search(UNKNOWN, a) else "yes" if a.startswith(("да", "иногда")) else "no"
        got = _find(rx, said)
        former = name == "курение" and "бросил" in a     # «бросил» передано, если об этом сказано прямо
        ok = bool(re.search(r"бросил|отказ|прекрат|в прошлом|ранее курил", low)) if former else \
            got == gold or (gold == "unknown" and got in ("unmarked", "unknown"))
        add(name, a, got, ok)
    marked = answer_to(anketa, "официально диагностированы").lower()
    for name, (label, rx) in DIAGNOSES.items() if marked else ():
        # не отмеченный в списке — ещё не отрицание; «Ничего из перечисленного» — отрицание
        gold = "yes" if label.lower() in marked else "no" if "ничего из" in marked else "unmarked"
        got = _find(rx, [x for x in said if not re.search(YES_NO["семейный анамнез"][1], x[0], re.I)])
        if gold != "yes" and got is None:           # не упомянуть такой диагноз — не ошибка
            continue
        add(f"диагноз: {name}", gold, got, got == gold or (gold != "yes" and got in ("unmarked", "unknown")))
    for d in _drugs(answer_to(anketa, "Перечислите названия препаратов")):
        add(f"препарат: {d}", d, d if d[:5] in low else None, d[:5] in low)

    named = [f for f in out if f["got"] is not None]
    no = lambda f: f["gold"] == "no" or f["gold"].startswith(("нет", "никогда"))
    neg = [f for f in out if not f["ok"] and (f["got"] == "no" and not no(f) or f["got"] == "yes" and no(f))]
    body = re.sub(r"(?m)^\W*\d\.\s", "", facts)
    extra = sorted(_nums(body) - _nums(anketa) - {"1"}, key=float)     # «уже час» → «1 час» — не выдумка
    return {"fields": out, "negation": neg, "extra_numbers": extra, "tp": sum(f["ok"] for f in named),
            "named": len(named), "gold": len(out)}
