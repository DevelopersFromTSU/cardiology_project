"""Доверительные интервалы для метрик по анкетам.

Пункты одной анкеты зависимы, поэтому бутстреп пересчитывает целые анкеты (кластеры), а не пункты.
Метрика — доля: по каждой анкете пара (числитель, знаменатель). Модели сравниваются парно: одни и те же анкеты."""
import random

B = 4000


def share(rows: dict) -> float | None:
    """{анкета: (числитель, знаменатель)} → общая доля"""
    den = sum(d for _, d in rows.values())
    return sum(n for n, _ in rows.values()) / den if den else None


def _draws(keys: list, fn) -> tuple[float, float] | tuple[None, None]:
    rnd, out = random.Random(0), []
    for _ in range(B):
        v = fn([keys[rnd.randrange(len(keys))] for _ in keys])
        if v is not None:
            out.append(v)
    out.sort()
    return (out[int(0.025 * len(out))], out[min(len(out) - 1, int(0.975 * len(out)))]) if out else (None, None)


def ci(rows: dict) -> dict:
    """→ {"value", "low", "high", "n", "of", "cases"}; интервал — от двух анкет"""
    rows = {k: v for k, v in rows.items() if v and v[1]}
    out = {"value": share(rows), "low": None, "high": None, "n": sum(n for n, _ in rows.values()),
           "of": sum(d for _, d in rows.values()), "cases": len(rows)}
    if len(rows) > 1:
        def f(ks):
            den = sum(rows[k][1] for k in ks)
            return sum(rows[k][0] for k in ks) / den if den else None
        out["low"], out["high"] = _draws(sorted(rows), f)
    return out


def paired(a: dict, b: dict) -> dict:
    """Разность долей a − b на общих анкетах. «Доказана», только если интервал не накрывает ноль."""
    keys = sorted(k for k in a.keys() & b.keys() if a[k] and b[k] and a[k][1] and b[k][1])
    if not keys:
        return {"diff": None, "low": None, "high": None, "cases": 0, "proven": False}

    def f(ks):
        x, y = share({i: a[k] for i, k in enumerate(ks)}), share({i: b[k] for i, k in enumerate(ks)})
        return None if x is None or y is None else x - y
    low, high = _draws(keys, f) if len(keys) > 1 else (None, None)
    return {"diff": f(keys), "low": low, "high": high, "cases": len(keys),
            "proven": low is not None and (low > 0 or high < 0)}


def pct(x: dict) -> str:
    if x["value"] is None:
        return "нет данных"
    s = f"{x['value']:.0%} ({x['n']}/{x['of']})"
    return s + (f", 95% ДИ {x['low']:.0%}–{x['high']:.0%}" if x["low"] is not None else "")
