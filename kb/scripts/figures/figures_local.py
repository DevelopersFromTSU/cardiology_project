"""Картинка -> описание полностью локально (CPU): тип — qwen3.5:4b (Ollama), текст — OCR, блок-схема — код (flowchart.py),
шкала из цветных кружков — код (matrix.py), таблица картинкой — код (table_image.py).

    describe(png_bytes) -> {"kind", "title", "text", "blocks", "doubts", "missing"}
blocks — строки OCR (по ним quality.py сверяет слова и числа описания с картинкой), doubts — связи схемы, которые не
подтвердил наконечник (пометка «проверить»). Модель ничего не пересказывает: текст описания целиком из OCR.

Формат блок-схемы тот же, что у прежнего описания моделью: блок, ниже «-> (условие) следующий блок», ветви с отступом,
повторный заход в блок — «-> (см. «первые слова»)»; блоки без связей — отдельными строками в конце.
"""
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flowchart  # noqa: E402
import matrix  # noqa: E402
import ocr  # noqa: E402
import table_image  # noqa: E402
import vlm  # noqa: E402

KINDS = ("flowchart", "table", "matrix", "chart", "infographic", "other")
KIND_PROMPT = ("Классифицируй картинку из клинических рекомендаций. Ответь одним словом из списка:\n"
               "flowchart — блок-схема/алгоритм: блоки текста, соединённые стрелками или линиями;\n"
               "table — таблица с текстом в ячейках;\n"
               "matrix — сетка цветных кружков или клеток с числами (шкала риска);\n"
               "chart — график, шкала-номограмма или временная диаграмма с осью;\n"
               "infographic — рисунок с фигурой человека, органами или круговой композицией и подписями;\n"
               "other — ЭКГ, кривая сигнала, фото или что-то иное.\nОтвет:")


def classify(im):
    """Тип картинки: qwen3.5:4b, картинка до 672 px (76 из 85 на книгах РКО, блок-схемы 59 из 59). Без Ollama — None."""
    import base64
    import urllib.request
    small = im.convert("RGB").copy()
    small.thumbnail((672, 672))
    buf = io.BytesIO()
    small.save(buf, "PNG")
    body = {"model": vlm.MODEL, "prompt": KIND_PROMPT, "images": [base64.b64encode(buf.getvalue()).decode()], "stream": False,
            "think": False, "options": {"temperature": 0, "num_predict": 8, "num_ctx": 4096}}
    ans = None
    for attempt in range(2):                         # разовый сбой Ollama (модель выгружалась) — повтор
        try:
            req = urllib.request.Request(vlm.HOST + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
            ans = json.load(urllib.request.urlopen(req, timeout=600))["response"].strip().lower()
            break
        except Exception as e:
            print(f"  тип картинки: Ollama не ответила ({type(e).__name__}: {str(e)[:120]})", file=sys.stderr)
            continue
    if ans is None:
        return None
    word = ans.split()[0].strip(".,:") if ans.split() else ""
    return word if word in KINDS else "other"


def one_line(t):
    return " ".join(t.split())


def tree_text(res):
    """Узлы и связи -> (заголовок, текст деревом). Заголовок — несвязанная надпись в верхней части картинки."""
    nodes = {n["id"]: n for n in res["nodes"] if n["kind"] != "label"}
    out = {i: [] for i in nodes}
    has_in = set()
    for e in res["edges"]:
        if e["src"] in nodes and e["dst"] in nodes:
            out[e["src"]].append(e)
            has_in.add(e["dst"])
    linked = has_in | {i for i, es in out.items() if es}
    h = res["size"][1]
    title = ""
    tops = [n for i, n in nodes.items() if i not in linked and n["box"][1] < 0.15 * h and n["kind"] == "free"]
    if tops:
        t = min(tops, key=lambda n: n["box"][1])
        title = one_line(t["text"])
        nodes.pop(t["id"])
    pos = lambda i: (nodes[i]["box"][1] // 40, nodes[i]["box"][0])          # ряд сверху вниз, в ряду слева направо
    done, lines = set(), []

    # где блок выписывается целиком: на самом мелком уровне, где он встречается (обход в ширину от начал)
    roots0 = sorted([i for i in nodes if i in linked and i not in has_in], key=pos)
    owner, queue, seen = {}, list(roots0), set(roots0)
    while queue:
        i = queue.pop(0)
        for e in sorted(out[i], key=lambda e: pos(e["dst"])):
            if e["dst"] not in seen:
                seen.add(e["dst"])
                owner[e["dst"]] = id(e)
                queue.append(e["dst"])

    def walk(i, depth, label="", via=None):
        pad = "  " * depth
        head = f"{pad}-> " + (f"({label}) " if label else "") if depth else ""
        if i in done or (via is not None and i in owner and owner[i] != via):
            lines.append(f"{head}(см. «{' '.join(one_line(nodes[i]['text']).split()[:3])}»)")
            return
        done.add(i)
        text = nodes[i]["text"].split("\n")
        lines.append(head + text[0])
        lines.extend(pad + ("   " if depth else "") + t for t in text[1:])
        for e in sorted(out[i], key=lambda e: pos(e["dst"])):
            walk(e["dst"], depth + 1, one_line(e["label"]), id(e))

    roots = sorted([i for i in nodes if i in linked and i not in has_in], key=pos)
    for r in roots:
        walk(r, 0)
    for i in sorted([i for i in nodes if i in linked and i not in done], key=pos):     # цикл без начала
        walk(i, 0)
    rest = [one_line(nodes[i]["text"]) for i in sorted(nodes, key=pos) if i not in linked]
    if rest:
        lines += [""] + rest
    return title, "\n".join(lines)


LOW_NUM = 0.9      # строка с числом и уверенностью OCR ниже — число могло прочитаться неверно. На 85 картинках
                   # (906 строк с числами): помечено 153, из них не совпали с эталоном 65 — почти половина всех таких
                   # ошибок (138). Строки без чисел не помечаются: ошибка в слове безопаснее, а пометок вышло бы втрое больше


def extra_doubts(kind, lines, flow, reading):
    """Сомнения, общие для всех картинок (пункт 3.6): неуверенное чтение OCR в строках с числами,
    блоки схемы без связей, картинка, описанная только текстом по порядку чтения."""
    out = []
    read = [l for n in flow["nodes"] for l in n.get("ocr", [])] if flow else lines      # строки OCR с уверенностью
    num = [l for l in read if l.get("score") is not None and l["score"] < LOW_NUM and any(ch.isdigit() for ch in l["text"])]
    if num:
        out.append({"kind": "ocr", "src": "; ".join(one_line(l["text"])[:30] for l in num[:4]), "dst": "",
                    "text": f"OCR не уверен в {len(num)} строках с числами"})
    if flow:
        linked = {i for e in flow["edges"] for i in (e["src"], e["dst"])}
        h = flow["size"][1]
        loose = [n for n in flow["nodes"] if n["kind"] == "box" and n["id"] not in linked and n["box"][1] > 0.12 * h]
        if loose and flow["edges"]:
            out.append({"kind": "loose", "src": "; ".join(one_line(n["text"])[:30] for n in loose[:4]), "dst": "",
                        "text": f"{len(loose)} блок(ов) в рамке без связей: стрелка могла потеряться"})
    if reading:
        out.append({"kind": "reading", "src": "", "dst": "", "text": f"тип «{kind or 'не определён'}»: описание — текст OCR по "
                    "порядку чтения, смысл рисунка (что с чем связано) не передан"})
    return out


def reading_text(lines):
    """Строки OCR -> текст по порядку чтения (сверху вниз, слева направо; строки одного ряда через « | »)."""
    rows = []
    for ln in sorted(lines, key=lambda l: (l["box"][1] + l["box"][3]) / 2):
        cy = (ln["box"][1] + ln["box"][3]) / 2
        hgt = ln["box"][3] - ln["box"][1]
        if rows and abs(rows[-1][0] - cy) < 0.5 * hgt:
            rows[-1][1].append(ln)
        else:
            rows.append([cy, [ln]])
    return "\n".join(" | ".join(l["text"] for l in sorted(r[1], key=lambda l: l["box"][0])) for r in rows)


def describe(png, kind=None):
    """kind — тип картинки, если он уже известен (оценка разбора при верном типе); иначе его определяет модель."""
    from PIL import Image
    reading = False
    im = Image.open(io.BytesIO(png)) if isinstance(png, (bytes, bytearray)) else Image.open(png)
    kind = kind or classify(im)
    if kind == "flowchart":
        res = flowchart.parse(im)
        title, text = tree_text(res)
        name = {n["id"]: one_line(n["text"])[:40] for n in res["nodes"]}
        doubts = [{"kind": "edge", "src": name[e["src"]], "dst": name[e["dst"]], "text": e["doubt"]}
                  for e in res["edges"] if e.get("doubt")]
        lines = [{"box": n["box"], "text": n["text"]} for n in res["nodes"]]
    elif kind in ("matrix", "table"):
        res = matrix.parse(im) if kind == "matrix" else None          # шкала из цветных кружков
        if res:
            title, text = matrix.text(res)
            doubts = []
            for b in res["blocks"]:                                   # одна пометка на строку группы с сомнительным числом
                for g, name in enumerate(res["groups"]):
                    bad = [c for rw in b["rows"] if g < len(rw["groups"]) for c in rw["groups"][g] if not c["sure"]]
                    if bad:
                        where = ", ".join(x for x in (b["label"], name) if x)
                        doubts.append({"kind": "cell", "src": where, "dst": "",
                                       "text": "; ".join(f"«{c['value'] or '?'}»: {c['doubt']}" for c in bad)})
            # строки OCR для сверки — только вошедшие в описание: цифры повёрнутых подписей OCR читает мусором
            lines = [{"box": l["box"], "text": l["text"]} for l in res["above"] + res["rest"] if l["text"] in text] + \
                    [{"box": c["box"], "text": c["value"]} for c in res["cells"] if c["value"]]
        else:
            res = table_image.parse(im)
            if res and res["rows"]:
                title, text = table_image.text(res)
                lines, doubts = res["lines"], []
            else:
                lines = ocr.lines(im)
                title, text, doubts, reading = "", reading_text(lines), [], True
    else:
        lines = ocr.lines(im)
        title, text, doubts, reading = "", reading_text(lines), [], True
    doubts += extra_doubts(kind, lines, res if kind == "flowchart" else None, reading)
    blocks = [{"id": k + 1, "box": [int(v) for v in b["box"]], "text": b["text"], "src": "ocr"} for k, b in enumerate(lines)]
    return {"kind": kind or "unknown", "title": title, "text": text, "blocks": blocks, "doubts": doubts, "missing": [],
            "error": None if kind else "Ollama недоступна: тип картинки не определён, описание — текст OCR"}
