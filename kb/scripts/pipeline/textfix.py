"""Исправление текста, который PDF отдаёт неверно. Подключается одним `import textfix`: заменяет fitz.Page.get_text,
поэтому действует на все этапы (разделы, таблицы, названия).

1. Значки из символьного шрифта приходят кодами U+F0xx («≤130» выглядит как «130») -> настоящие знаки.
2. «≥», «≤», набранные как «>», «<» с нарисованной снизу чертой, -> «≥», «≤»."""
import pymupdf

SYMBOL = str.maketrans({
    0xF0A3: "≤", 0xF0B3: "≥", 0xF0B4: "×", 0xF0B0: "°", 0xF0B1: "±", 0xF0B9: "≠", 0xF0BB: "≈", 0xF07E: "~",
    0xF061: "α", 0xF062: "β", 0xF067: "γ", 0xF064: "δ", 0xF065: "ε", 0xF044: "Δ", 0xF06D: "μ", 0xF0E2: "β",
    0xF05B: "[", 0xF05D: "]", 0xF028: "(", 0xF029: ")", 0xF025: "%", 0xF02B: "+", 0xF02C: ",", 0xF03C: "<", 0xF03D: "=", 0xF03E: ">", 0xF02D: "-", 0xF02E: ".", 0xF020: " ",
    **{0xF030 + d: str(d) for d in range(10)},
    0xF0AE: "→", 0xF0AD: "↑", 0xF0AF: "↓",
    0xF0B7: "•", 0xF0A7: "•", 0xF0D8: "•",
})
GE = {">": "≥", "<": "≤"}

_orig = pymupdf.Page.get_text
_cache = {}


def _signs(page):
    """Все знаки > и < страницы по порядку: (x, y центра, подчёркнут ли)."""
    key = (page.parent.name, page.number)
    if key not in _cache:
        lines = []
        for g in page.get_drawings():
            for it in g["items"]:
                if it[0] == "l" and abs(it[1].y - it[2].y) < 0.5 and 2 < abs(it[1].x - it[2].x) < 12:
                    lines.append((min(it[1].x, it[2].x), max(it[1].x, it[2].x), it[1].y))
                elif it[0] == "re" and it[1].height < 1.5 and 2 < it[1].width < 12:
                    lines.append((it[1].x0, it[1].x1, it[1].y0))
        out = []
        if lines:
            for b in _orig(page, "rawdict")["blocks"]:
                for ln in b.get("lines", []):
                    for s in ln["spans"]:
                        for c in s["chars"]:
                            if c["c"] in GE:
                                x0, y0, x1, y1 = c["bbox"]
                                under = any(min(x1, b1) - max(x0, a) > 0.6 * (x1 - x0) and y0 + 0.6 * (y1 - y0) < y < y1 + 1.5
                                            for a, b1, y in lines)
                                out.append(((x0 + x1) / 2, (y0 + y1) / 2, under))
        _cache[key] = out if any(u for *_, u in out) else []
    return _cache[key]


def _fix(page, s, box=None):
    s = s.translate(SYMBOL)
    signs = _signs(page)
    if not signs or ("<" not in s and ">" not in s):
        return s
    if box is not None:
        x0, y0, x1, y1 = box
        signs = [g for g in signs if x0 - 1 <= g[0] <= x1 + 1 and y0 - 1 <= g[1] <= y1 + 1]
    flags = [u for *_, u in signs]
    n = sum(ch in GE for ch in s)
    if n != len(flags):                       # порядок не восстановить: меняем, только если все знаки в этой области одинаковы
        if not flags or len(set(flags)) != 1:
            return s
        flags = flags[:1] * n
    it = iter(flags)
    return "".join((GE[ch] if next(it) else ch) if ch in GE else ch for ch in s)


def get_text(page, *args, **kw):
    res = _orig(page, *args, **kw)
    mode = args[0] if args else kw.get("option", "text")
    if isinstance(res, str):
        return _fix(page, res, kw.get("clip"))
    if mode in ("words", "blocks"):
        return [(*w[:4], _fix(page, w[4], w[:4]), *w[5:]) for w in res]
    if mode == "dict":
        for b in res["blocks"]:
            for ln in b.get("lines", []):
                for s in ln["spans"]:
                    s["text"] = _fix(page, s["text"], s["bbox"])
    return res


if pymupdf.Page.get_text is _orig:
    pymupdf.Page.get_text = get_text
