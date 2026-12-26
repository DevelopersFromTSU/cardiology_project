"""Эталон связей блок-схем: черновик, наложения для проверки глазами и оценка кода (flowchart.py) по эталону.

    python flow_gold.py draft     черновики data/flow_edges/<схема>.txt (готовые файлы не трогает) и наложения
    python flow_gold.py overlay   перерисовать наложения work/flow_edges/<схема>.png по текущим файлам эталона
    python flow_gold.py eval      оценка кода: связи P/R/F1, направление, подписи, пометки «проверить»

Черновик сводит два независимых источника: узлы и связи, которые нашёл код, и проверенное глазами описание схемы
(figures.json, дерево «->»). Связь, которая есть в обоих, записана как есть; связь только из описания — тоже
(описание сверено с картинкой), с пометкой «код не нашёл»; связь только у кода — закомментирована с «?».
Человек сверяет файл с наложением и правит: удаляет неверные строки, раскомментирует верные, меняет направление.

Формат файла эталона:
    [узлы]
    3 | x0,y0,x1,y1 | текст узла          узел, найденный кодом (рамка нужна, чтобы найти его снова при оценке)
    +1 | | текст                          узел, которого код не нашёл (связи с ним всегда считаются пропущенными)
    [связи]
    3 -> 5 | Да                           связь с подписью; без подписи — «3 -> 5»
    # ...                                 комментарий
"""
import difflib
import glob
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
GOLD = ROOT / "data/flow_edges"
OUT = ROOT / "work/flow_edges"

# 15 схем из всех десяти книг: три проверенные целиком, шесть частично верных, остальные — по одной на книгу
CHARTS = [
    ("Наджелудочковые тахикардии", "p119_03"), ("Наджелудочковые тахикардии", "p117_01"),
    ("Артериальная гипертония", "p203_10"), ("Артериальная гипертония", "p188_07"),
    ("Фибрилляция предсердий", "p208_04"), ("Фибрилляция предсердий", "p211_07"),
    ("Брадиаритмии", "p161_03"), ("Ишемическая болезнь", "p145_03"),
    ("Желудочковые аритмии", "p191_01"), ("Желудочковые аритмии", "p198_05"), ("Желудочковые аритмии", "p196_03"),
    ("Инфаркт миокарда с подъемом", "p206_03"), ("Инфаркт миокарда без подъема", "p199_03"),
    ("Хроническая сердечная", "p223_02"), ("Нарушения липидного", "p089_01"),
]
SHORT = {"Наджелудочковые": "НЖТ", "Артериальная": "АГ", "Фибрилляция": "ФП", "Брадиаритмии": "Бради",
         "Ишемическая": "ИБС", "Желудочковые": "ЖА", "Хроническая": "ХСН", "Нарушения": "НЛО"}


def chart_name(book, fig):
    short = SHORT.get(book.split()[0]) or ("ИМпST" if "с подъемом" in book else "ИМбпST")
    return f"{short}_{fig}"


def find_png(book, fig):
    import unicodedata
    nfc = lambda t: unicodedata.normalize("NFC", t)       # «й» в именах папок бывает из двух символов
    folder = next(p for p in glob.glob(str(ROOT / "work/pipeline/*")) if nfc(Path(p).name).startswith(nfc(book)))
    png = next(Path(folder, "figures").glob(fig + "*.png"))
    return Path(folder), png


def norm(t):
    t = t.lower().replace("ё", "е")
    t = re.sub(r"-\s+", "", t)                         # перенос «восприни- маемая»
    return " ".join(re.findall(r"[a-zа-я0-9<>≥≤%.,+]+", t))


def similar(a, b):
    """Похожесть текста узла кода и узла описания: доля совпадения или вхождение (у описания бывают приписки «Шаг 1:»)."""
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    r = difflib.SequenceMatcher(None, a, b).ratio()
    if len(a) >= 5 and (a in b or b in a):
        r = max(r, 0.9 * min(len(a), len(b)) / max(len(a), len(b)) + 0.1)
    return r


def description_edges(text):
    """Дерево «->» проверенного описания -> [(текст начала, текст конца, подпись)]. Понимает и плоский формат
    («Узел» / «-> (Да) Следующий», блоки через пустую строку), и вложенный (ветви с отступом), и «(см. «…»)»."""
    nodes, edges, stack = [], [], []                  # stack: [(отступ, индекс узла)]
    cur, label_open = None, False
    for raw in text.split("\n"):
        if not raw.strip():
            cur, label_open = None, False
            continue
        ind = len(raw) - len(raw.lstrip())
        line = raw.strip()
        if line.startswith("->"):
            body = line[2:].strip()
            label = ""
            if body.startswith("("):
                close = body.find(")")
                if close < 0:
                    label, body, label_open = body[1:], "", True
                else:
                    label, body = body[1:close], body[close + 1:].strip()
            while stack and stack[-1][0] >= ind:
                stack.pop()
            parent = stack[-1][1] if stack else None
            nodes.append({"text": body, "label": label})
            k = len(nodes) - 1
            if parent is not None:
                edges.append([parent, k])
            stack.append((ind, k))
            cur = k
        elif cur is not None and label_open:           # подпись продолжается на следующей строке
            close = line.find(")")
            if close < 0:
                nodes[cur]["label"] += " " + line
            else:
                nodes[cur]["label"] += " " + line[:close]
                nodes[cur]["text"] = line[close + 1:].strip()
                label_open = False
        elif cur is not None and (stack and stack[-1][1] == cur):
            nodes[cur]["text"] += " " + line            # продолжение текста узла
        else:
            nodes.append({"text": line, "label": ""})   # новый узел-начало (плоский формат)
            k = len(nodes) - 1
            while stack and stack[-1][0] >= ind - 1:
                stack.pop()
            stack.append((ind - 1, k))
            cur = k
    out = []
    for a, b in edges:
        t = nodes[b]["text"]
        m = re.match(r"\(см\. «(.+?)»\)", t)
        if m:                                           # повторный заход: конец — узел с этими первыми словами
            ref = norm(m.group(1))
            hit = next((n["text"] for n in nodes if norm(n["text"]).startswith(ref) and not n["text"].startswith("(см.")), "")
            t = hit or m.group(1)
        out.append((nodes[a]["text"], t, nodes[b]["label"].strip()))
    return out


def flat_ambiguous(text):
    """Описание без отступов, где в одном абзаце больше трёх стрелок: по тексту не понять, от какого узла каждая
    стрелка (НЖТ стр. 119 записана цепочкой). Для такой схемы черновик строится только по коду."""
    for par in text.split("\n\n"):
        ls = par.split("\n")
        arrows = [l for l in ls if l.lstrip().startswith("->")]
        if len(arrows) > 3 and all(not l.startswith(" ") for l in arrows):
            return True
    return False


def to_ids(edges, nodes, cut=0.6):
    """Тексты описания -> номера узлов кода (лучшее совпадение не хуже cut)."""
    out = []
    for a, b, lab in edges:
        ia = max(nodes, key=lambda n: similar(n["text"], a))
        ib = max(nodes, key=lambda n: similar(n["text"], b))
        ok = similar(ia["text"], a) >= cut and similar(ib["text"], b) >= cut and ia["id"] != ib["id"]
        out.append((ia["id"] if ok else None, ib["id"] if ok else None, lab, a, b))
    return out


def one(t):
    return " ".join(t.split())


def draft(force=False):
    import flowchart
    GOLD.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for book, fig in CHARTS:
        name = chart_name(book, fig)
        path = GOLD / f"{name}.txt"
        folder, png = find_png(book, fig)
        res = flowchart.parse(str(png))
        (OUT / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, default=int), encoding="utf-8")
        if path.exists() and not force:
            print(f"{name}: эталон уже есть, не трогаю")
            continue
        fig_rec = next(x for x in json.load(open(folder / "figures.json", encoding="utf-8")) if x["file"].endswith(png.name))
        nodes = [n for n in res["nodes"] if n["kind"] != "label"]
        flat = flat_ambiguous(fig_rec["text"])
        desc = [] if flat else to_ids(description_edges(fig_rec["text"]), nodes)
        code = {(e["src"], e["dst"]): e for e in res["edges"]}
        lines = [f"# Эталон связей: {folder.name}, {png.name}",
                 f"# Наложение: work/flow_edges/{name}.png (зелёные — в черновике эталона, красные пунктиром — только у кода).",
                 "# Сверьте с картинкой: неверную связь удалите, верную закомментированную раскомментируйте,",
                 "# направление меняйте местами номеров. Узел, которого нет в списке: строка «+1 | | текст».", "",
                 "[узлы]"]
        for n in nodes:
            lines.append(f"{n['id']} | {','.join(str(int(v)) for v in n['box'])} | {one(n['text'])}")
        extra, k = {}, 0
        lines += ["", "[связи]"]
        done = set()
        for ia, ib, lab, ta, tb in desc:
            if ia is None:                              # узел описания не нашёлся среди узлов кода
                for t in (ta, tb):
                    if not any(similar(n["text"], t) >= 0.6 for n in nodes) and norm(t) not in extra:
                        k += 1
                        extra[norm(t)] = f"+{k}"
                sa = next((n["id"] for n in nodes if similar(n["text"], ta) >= 0.6), None) or extra.get(norm(ta))
                sb = next((n["id"] for n in nodes if similar(n["text"], tb) >= 0.6), None) or extra.get(norm(tb))
                if sa and sb and sa != sb:
                    lines.append(f"{sa} -> {sb}" + (f" | {one(lab)}" if lab else "") + "   # код не нашёл узел")
                continue
            if (ia, ib) in done:
                continue
            done.add((ia, ib))
            e = code.get((ia, ib))
            rev = code.get((ib, ia))
            note = "" if e and (e["sure"]) else "   # у кода без наконечника" if e else \
                "   # у кода обратное направление" if rev else "   # код не нашёл"
            lines.append(f"{ia} -> {ib}" + (f" | {one(lab)}" if lab else "") + note)
        for (a, b), e in code.items():
            if (a, b) not in done and (b, a) not in done and a in {n["id"] for n in nodes} and b in {n["id"] for n in nodes}:
                if flat:                                # описание не помогает: связи кода — в черновик, все на проверку
                    lines.append(f"{a} -> {b}" + (f" | {one(e['label'])}" if e["label"] else "") +
                                 ("   # проверить: в описании нет отступов" + ("" if e["sure"] else ", у кода без наконечника")))
                else:
                    lines.append(f"# {a} -> {b}" + (f" | {one(e['label'])}" if e["label"] else "") + "   # ? только у кода")
        if extra:
            lines.insert(lines.index("[связи]") - 1, "\n".join(f"{v} | | {t}" for t, v in extra.items()))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{name}: узлов {len(nodes)}, связей у кода {len(code)}, в описании {len(desc)}")
    overlay()


def read_gold(path):
    nodes, edges, part = {}, [], None
    for raw in path.read_text(encoding="utf-8").split("\n"):
        # комментарий — строка с «#» в начале или « # » после данных; «#Верапамил» в тексте узла — не комментарий
        line = re.split(r"\s#(?:\s|$)", raw)[0].strip() if not raw.strip().startswith("#") else ""
        if raw.strip() in ("[узлы]", "[связи]"):
            part = raw.strip()
            continue
        if not line:
            continue
        if part == "[узлы]":
            i, box, text = [x.strip() for x in line.split("|", 2)]
            nodes[i] = {"id": i, "box": [int(v) for v in box.split(",")] if box else None, "text": text}
        elif part == "[связи]":
            m = re.match(r"(\+?\d+)\s*->\s*(\+?\d+)\s*(?:\|\s*(.*))?$", line)
            if not m:
                raise ValueError(f"{path.name}: не понял строку связи «{raw}»")
            edges.append((m.group(1), m.group(2), (m.group(3) or "").strip()))
    return nodes, edges


def overlay():
    """Наложение: крупные номера узлов, связи эталона зелёными стрелками, связи только у кода — красным пунктиром."""
    from PIL import Image, ImageDraw, ImageFont
    import flowchart
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
        small = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = small = None
    for book, fig in CHARTS:
        name = chart_name(book, fig)
        path = GOLD / f"{name}.txt"
        if not path.exists():
            continue
        _, png = find_png(book, fig)
        nodes, edges = read_gold(path)
        cache = OUT / f"{name}.json"
        res = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else flowchart.parse(str(png))
        im = Image.open(png).convert("RGB")
        pad = 0
        dr = ImageDraw.Draw(im, "RGBA")
        gold = {(a, b) for a, b, _ in edges}

        def arrow(a, b, col, dash=False, label=""):
            A, B = nodes[a]["box"], nodes[b]["box"]
            p, q = flowchart.center(A), flowchart.center(B)
            # конец стрелки — на краю рамки конца, а не в центре
            import math
            dx, dy = q[0] - p[0], q[1] - p[1]
            L = math.hypot(dx, dy) or 1
            hw, hh = (B[2] - B[0]) / 2, (B[3] - B[1]) / 2
            t = min(hw / abs(dx) if dx else 1e9, hh / abs(dy) if dy else 1e9)
            q2 = (q[0] - dx * t, q[1] - dy * t)
            steps = 1 if not dash else max(1, int(L // 14))
            for s in range(steps):
                if dash and s % 2:
                    continue
                f0, f1 = s / steps, (s + 1) / steps
                dr.line([p[0] + (q2[0] - p[0]) * f0, p[1] + (q2[1] - p[1]) * f0,
                         p[0] + (q2[0] - p[0]) * f1, p[1] + (q2[1] - p[1]) * f1], fill=col, width=4)
            ux, uy = dx / L, dy / L
            h = [(q2[0], q2[1]), (q2[0] - 16 * ux + 8 * uy, q2[1] - 16 * uy - 8 * ux), (q2[0] - 16 * ux - 8 * uy, q2[1] - 16 * uy + 8 * ux)]
            dr.polygon(h, fill=col)
            if label:
                mx, my = (p[0] + q2[0]) / 2, (p[1] + q2[1]) / 2
                dr.rectangle([mx - 2, my - 9, mx + 8 * len(label) + 4, my + 10], fill=(255, 255, 255, 220))
                dr.text((mx + 1, my - 8), label, fill=col, font=small)

        for n in nodes.values():
            if n["box"]:
                dr.rectangle(n["box"], outline=(0, 90, 255, 255), width=2)
        for a, b, lab in edges:
            if nodes.get(a, {}).get("box") and nodes.get(b, {}).get("box"):
                arrow(a, b, (0, 160, 60, 230), label=lab)
        for e in res["edges"]:
            a, b = str(e["src"]), str(e["dst"])
            if (a, b) not in gold and a in nodes and b in nodes and nodes[a]["box"] and nodes[b]["box"]:
                arrow(a, b, (230, 0, 0, 200), dash=True)
        for n in nodes.values():
            if n["box"]:
                x, y = n["box"][0], n["box"][1]
                dr.ellipse([x - 15, y - 15, x + 15, y + 15], fill=(0, 90, 255, 235))
                dr.text((x, y), n["id"], fill="white", font=font, anchor="mm")
        missing = [f"{i}: {n['text']}" for i, n in nodes.items() if not n["box"]]
        if missing:
            dr.text((10, im.height - 20 * len(missing) - 5), "\n".join("нет у кода " + m for m in missing),
                    fill=(200, 0, 0), font=small)
        im.save(OUT / f"{name}.png")
    print(f"наложения: {OUT}")


def center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def inside_part(a, b):
    """Доля рамки a внутри рамки b."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1, (a[2] - a[0]) * (a[3] - a[1]))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def evaluate(paths=None, verbose=False):
    """Код сейчас против эталона. Узлы сопоставляются по рамке (IoU ≥ 0,5), поэтому номера узлов могут меняться."""
    import flowchart
    tot = {"gold": 0, "code": 0, "hit": 0, "reversed": 0, "label_ok": 0, "label_gold": 0,
           "wrong": 0, "wrong_flagged": 0, "wrong_node": 0, "flagged": 0, "nodes_gold": 0, "nodes_found": 0}
    rows = []
    for book, fig in CHARTS:
        name = chart_name(book, fig)
        path = GOLD / f"{name}.txt"
        if not path.exists() or (paths and name not in paths):
            continue
        _, png = find_png(book, fig)
        gnodes, gedges = read_gold(path)
        res = flowchart.parse(str(png))
        cnodes = [n for n in res["nodes"] if n["kind"] != "label"]
        match = {}                                     # узел кода -> узел эталона (несколько узлов кода могут
        for c in cnodes:                               # попасть в один: текст ромба отдельно от самого ромба)
            best, score = None, 0.0
            for i, n in gnodes.items():
                if not n["box"]:
                    continue
                sc = iou(c["box"], n["box"])
                cx, cy = center(c["box"])
                if n["box"][0] <= cx <= n["box"][2] and n["box"][1] <= cy <= n["box"][3]:
                    sc = max(sc, inside_part(c["box"], n["box"]))
                if sc > score:
                    best, score = i, sc
            if score >= 0.6:
                match[c["id"]] = best
        gset = {(a, b): lab for a, b, lab in gedges}
        cset = {}
        for e in res["edges"]:
            a, b = match.get(e["src"]), match.get(e["dst"])
            k = (a or f"c{e['src']}", b or f"c{e['dst']}")
            if k[0] == k[1]:
                continue                               # связь между частями одного узла (текст ромба и ромб)
            if k not in cset or (cset[k]["sure"] is False and e["sure"]):
                cset[k] = e
        hit = [k for k in cset if k in gset]
        rev = [k for k in cset if k not in gset and (k[1], k[0]) in gset]
        wrong = [k for k in cset if k not in gset]
        flagged = [k for k in cset if not cset[k]["sure"]]
        lab_g = [k for k in hit if gset[k]]
        lab_ok = [k for k in lab_g if norm(cset[k]["label"]) == norm(gset[k])]
        r = {"name": name, "gold": len(gset), "code": len(cset), "hit": len(hit), "reversed": len(rev),
             "label_gold": len(lab_g), "label_ok": len(lab_ok), "wrong": len(wrong),
             "wrong_flagged": sum(1 for k in wrong if not cset[k]["sure"]), "flagged": len(flagged),
             # конец связи — не узел эталона (подпись «да/нет», строка надписи дорожки, кусок текста узла)
             "wrong_node": sum(1 for k in wrong if str(k[0]).startswith("c") or str(k[1]).startswith("c")),
             "nodes_gold": len(gnodes), "nodes_found": len(set(match.values()))}
        r["wrong_list"] = [(k, cset[k]) for k in wrong]
        r["missed"] = [k for k in gset if k not in cset]
        r["cnodes"] = {n["id"]: n for n in res["nodes"]}
        rows.append(r)
        if verbose:
            txt = lambda i: (gnodes[i]["text"] if not str(i).startswith("c")
                             else "[код] " + r["cnodes"][int(i[1:])]["text"].replace("\n", " "))[:40]
            print(f"--- {name}")
            for k, e in r["wrong_list"]:
                print(f"  лишняя  {k[0]:>5} -> {k[1]:<5} {'' if e['sure'] else '(помечена) '}{txt(k[0])} -> {txt(k[1])}")
            for k in r["missed"]:
                print(f"  нет     {k[0]:>5} -> {k[1]:<5} {txt(k[0])} -> {txt(k[1])}")
        for k in tot:
            tot[k] += r[k]
    f = lambda a, b: a / b if b else 0.0
    print(f"{'схема':16} {'эталон':>6} {'код':>4} {'верно':>5} {'обратн':>6} {'лишних':>6} {'из них помечено':>15} {'подписи':>8}")
    for r in rows + [dict(tot, name="ВСЕГО")]:
        print(f"{r['name']:16} {r['gold']:>6} {r['code']:>4} {r['hit']:>5} {r['reversed']:>6} {r['wrong']:>6} "
              f"{r['wrong_flagged']:>15} {r['label_ok']:>3}/{r['label_gold']:<4}")
    P, R = f(tot["hit"], tot["code"]), f(tot["hit"], tot["gold"])
    print(f"\nсвязи: точность {P:.2f}, полнота {R:.2f}, F1 {f(2 * P * R, P + R):.2f}; "
          f"узлы найдены {tot['nodes_found']} из {tot['nodes_gold']}")
    print(f"неверных связей {tot['wrong']}, помечено «проверить» {tot['wrong_flagged']} "
          f"(скрытых ошибок {tot['wrong'] - tot['wrong_flagged']}); всего пометок {tot['flagged']}, "
          f"из них лишних {tot['flagged'] - tot['wrong_flagged']}")
    print(f"из неверных {tot['wrong_node']} — к «узлу», которого нет в эталоне (подпись «да/нет», надпись дорожки, "
          f"кусок текста), {tot['reversed']} — обратное направление, "
          f"{tot['wrong'] - tot['wrong_node'] - tot['reversed']} — не те узлы")
    print(f"подписи верны у {tot['label_ok']} из {tot['label_gold']} найденных связей с подписью")
    return tot, rows


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "eval"
    if cmd == "draft":
        draft(force="--force" in sys.argv)
    elif cmd == "overlay":
        overlay()
    else:
        names = [a for a in sys.argv[2:] if not a.startswith("-")]
        evaluate(names or None, verbose="-v" in sys.argv)
