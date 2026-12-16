"""Расчёты, которые нельзя доверять модели: ИМТ с категорией, индекс курения (пачка-лет).
Берутся из исходной анкеты регулярными выражениями; если данных нет или они неточные — ничего не считаем."""
import re

from .intents import answer_to


def _num(s: str) -> float | None:
    try:
        return float(s.replace(",", "."))
    except ValueError:
        return None


def bmi(text: str) -> dict | None:
    a = answer_to(text, "ФИО").lower() or text.lower()
    h = re.search(r"рост:?\s*(\d{2,3}(?:[.,]\d+)?)", a)
    w = re.search(r"вес:?\s*(около\s*|примерно\s*|~\s*)?(\d{2,3}(?:[.,]\d+)?)", a)
    if not h or not w:
        return None
    hv, wv = _num(h.group(1)), _num(w.group(2))
    if not hv or not wv:
        return None
    if hv < 3:          # рост в метрах
        hv *= 100
    if not (120 <= hv <= 230 and 30 <= wv <= 300):
        return None
    raw = wv / (hv / 100) ** 2
    # категория — по точному значению: 24,98 — ещё норма, хотя при округлении до десятых выходит 25,0
    cat = ("недостаточная масса тела" if raw < 18.5 else "нормальная масса тела" if raw < 25 else
           "избыточная масса тела" if raw < 30 else "ожирение I степени" if raw < 35 else
           "ожирение II степени" if raw < 40 else "ожирение III степени")
    v = round(raw, 1)
    if any(v >= b > raw for b in (18.5, 25, 30, 35, 40)):
        v = round(raw, 2)  # иначе число и категория противоречат друг другу
    return {"value": v, "category": cat, "approx": bool(w.group(1)), "height": hv, "weight": wv}


_PACKS = r"(\d+(?:[.,]\d+)?|пол|полпачки|пол\s*пачки)"


def _packs_value(word: str) -> float | None:
    return 0.5 if word.startswith("пол") else _num(word)


def pack_years(text: str) -> tuple[float, float] | None:
    """Индекс курения (пачка-лет) как диапазон (мин, макс): «10-20 сигарет» и «от полпачки до пачки» — это 0,5–1 пачки."""
    s = answer_to(text, "сколько лет курите").lower()
    if not s:
        return None
    y = re.search(r"(\d{1,2})\s*(?:лет|год)", s) or re.search(r"(?:лет|года?)\s*(\d{1,2})", s)
    if not y:
        return None
    years = int(y.group(1))
    c = re.search(r"(\d{1,2})\s*(?:-|–|—|до)\s*(\d{1,2})\s*(?:сигарет|шт)", s)
    if c:
        lo, hi = int(c.group(1)) / 20, int(c.group(2)) / 20
    elif re.search(r"(?:от\s*)?пол\s*-?\s*пачк\w*\s*(?:-|–|до)\s*(?:одной\s*)?пачк", s):
        lo, hi = 0.5, 1.0
    elif m := re.search(r"(\d+(?:[.,]\d+)?)\s*(?:-|–|до)\s*(\d+(?:[.,]\d+)?)\s*пач", s):
        lo, hi = _num(m.group(1)) or 1, _num(m.group(2)) or 1
    elif m := re.search(r"(\d+(?:[.,]\d+)?)\s*пач", s):
        lo = hi = _num(m.group(1)) or 1
    elif re.search(r"пол\s*-?\s*пачк", s):
        lo = hi = 0.5
    elif re.search(r"пачк", s):
        lo = hi = 1.0
    else:
        c = re.search(r"(\d{1,2})\s*(?:сигарет|шт)", s)
        if not c:
            return None
        lo = hi = int(c.group(1)) / 20
    return round(lo * years, 1), round(hi * years, 1)


def _fmt(x: float) -> str:
    return f"{x:g}".replace(".", ",")


def block(text: str) -> str:
    """Текст для промпта черновика: «РАСЧЁТЫ ПРОГРАММЫ»."""
    lines = []
    b = bmi(text)
    if b:
        lines.append(f"ИМТ: {_fmt(b['value'])} кг/м² — {b['category']}"
                     f" (рост {b['height']:g} см, вес {b['weight']:g} кг{', вес указан приблизительно' if b['approx'] else ''})")
    else:
        lines.append("ИМТ: не рассчитан — в анкете нет точных роста и веса")
    py = pack_years(text)
    if py is not None:
        lo, hi = py
        val = _fmt(lo) if lo == hi else f"{_fmt(lo)}–{_fmt(hi)}"
        lines.append(f"Индекс курения: около {val} пачка-лет")
    return "\n".join(lines)
