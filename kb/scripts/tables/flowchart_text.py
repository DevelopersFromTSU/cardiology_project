"""Нарисованная в PDF блок-схема -> блоки и переходы словами. Только код: текст и стрелки берутся из самого PDF.

Запуск (нужен pymupdf из CardiologyV2):
    /d/PythonProject/CardiologyV2/.venv/Scripts/python.exe scripts/tables/flowchart_text.py "книга.pdf" 91
Годится для схем из фигур PDF. Схему-картинку так не разобрать: в ней нет ни фигур, ни текста.

Как читается: блок — прямоугольник с текстом; жирная рамка с «этап» — название этапа; пунктирная — участник (МДРК);
пунктирная большая рамка — граница этапа; стрелка — залитый многоугольник, остриё на том конце, где одна вершина.
"""
import re
import sys
from pathlib import Path
import pymupdf

NEAR = 20          # на таком расстоянии конец стрелки считается касающимся блока
flat = lambda s: " ".join(s.split())


def dist(p, r):
    return ((max(r.x0 - p[0], 0, p[0] - r.x1)) ** 2 + (max(r.y0 - p[1], 0, p[1] - r.y1)) ** 2) ** 0.5


def ends(points):
    """(начало, остриё): вдоль длинной оси на конце острия одна вершина, на конце хвоста две."""
    best = None
    for a in points:
        for b in points:
            dx, dy = b[0] - a[0], b[1] - a[1]
            d = (dx * dx + dy * dy) ** 0.5
            if d and (best is None or d > best[0]):
                best = (d, dx / d, dy / d)
    _, ux, uy = best
    key = lambda p: p[0] * ux + p[1] * uy
    mean = lambda ps: (sum(p[0] for p in ps) / len(ps), sum(p[1] for p in ps) / len(ps))
    lo = [p for p in points if key(p) - min(map(key, points)) < 2.5]
    hi = [p for p in points if max(map(key, points)) - key(p) < 2.5]
    tail, tip = (lo, hi) if len(lo) > len(hi) else (hi, lo)
    return mean(tail), mean(tip)


def read(page):
    boxes, stages, actors, groups, arrows = [], [], [], [], []
    for d in page.get_drawings():
        r, kinds = d["rect"], "".join(i[0][0] for i in d["items"])
        text = flat(page.get_text(clip=r + (-1, -1, 1, 1)))
        dashed = d.get("dashes") not in (None, "[] 0")
        if "c" in kinds:
            groups.append(r)
        elif kinds == "r" and text:
            (actors if dashed else stages if "этап" in text else boxes).append((r, text))
        elif d.get("fill") == (0.0, 0.0, 0.0):
            points = []
            for item in d["items"]:
                if item[0] == "l":
                    points += [(item[1].x, item[1].y), (item[2].x, item[2].y)]
                elif item[0] == "re":
                    q = item[1]
                    points += [(q.x0, q.y0), (q.x1, q.y0), (q.x0, q.y1), (q.x1, q.y1)]
            points = list({(round(x, 1), round(y, 1)) for x, y in points})
            if len(points) >= 4:
                arrows.append((*ends(points), r))
    # стрелка из двух кусков (уголок): остриё первого упирается во второй, а не в блок
    everything = boxes + actors
    nearest = lambda p: min(range(len(everything)), key=lambda i: dist(p, everything[i][0]))
    touches = lambda p: dist(p, everything[nearest(p)][0]) <= NEAR
    edges, used = [], set()
    for k, (tail, tip, r) in enumerate(arrows):
        if not touches(tail):
            continue
        end, seen = tip, {k}
        while not touches(end):
            step = next((j for j, a in enumerate(arrows) if j not in seen and dist(end, a[2]) <= NEAR), None)
            if step is None:
                break
            seen.add(step)
            end = arrows[step][1]
        if touches(end):
            edges.append((nearest(tail), nearest(end)))
            used |= seen
    return boxes, stages, actors, groups, edges, len(arrows) - len(used)


def describe(page):
    boxes, stages, actors, groups, edges, lost = read(page)
    everything = boxes + actors
    middle = lambda r: (r.y0 + r.y1) / 2
    stage_of = {}
    for i, (r, _) in enumerate(boxes):
        for sr, name in stages:
            group = next((g for g in groups if g.contains(sr.tl)), None)
            if (group and group.contains(r.tl)) or (not group and abs(middle(sr) - middle(r)) < 30):
                stage_of[i] = name
    title = flat(" ".join(b[4] for b in page.get_text("blocks") if b[1] < min(r.y0 for r, _ in boxes) - 20 and b[4].strip()))
    out = [f"Схема. {title}", "", "Блоки:"]
    for i, (_, text) in sorted(enumerate(boxes), key=lambda x: (x[1][0].y0, x[1][0].x0)):
        out.append(f"- «{text}»" + (f" ({stage_of[i]})" if i in stage_of else ""))
    out += ["", "Переходы:"]
    for i, (_, text) in sorted(enumerate(boxes), key=lambda x: (x[1][0].y0, x[1][0].x0)):
        to = [everything[b][1] for a, b in edges if a == i]
        if to:
            out.append(f"- из «{text}» пациент переходит в " + " или в ".join(f"«{t}»" for t in to))
    helps = [(everything[a][1], everything[b][1]) for a, b in edges if a >= len(boxes)]
    if helps:
        out += ["", "Участие:"]
        for name in dict.fromkeys(a for a, _ in helps):
            out.append(f"- {name} участвует в работе блоков: " + ", ".join(f"«{b}»" for a, b in helps if a == name))
    body = flat(page.get_text())
    for name in dict.fromkeys(t for _, t in actors):             # расшифровка сокращения из примечания под схемой
        m = re.search(re.escape(name) + r"\s*[–—-]\s*([^;.]+)", body)
        if m:
            out += ["", f"{name} — {m[1].strip()}."]
    return "\n".join(out), lost


def main():
    pdf, number = Path(sys.argv[1]), int(sys.argv[2])
    text, lost = describe(pymupdf.open(pdf)[number - 1])
    out = Path(__file__).resolve().parents[2] / "work" / "model_check" / pdf.stem / "figures"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"p{number}.txt").write_text(text + "\n", encoding="utf-8-sig")
    print(text)
    print(f"\nстрелок, не привязанных к блокам: {lost}")


if __name__ == "__main__":
    main()
