"""Рисунок -> текст за три шага.
1. Детектор RF-DETR находит текстовые блоки (рамки), из рамок вырезаются кропы.
2. Кропы читаются моделью дословно (одним запросом на пачку кропов).
3. Модель получает целую картинку, пронумерованные блоки с прочитанным текстом и координатами, определяет тип рисунка
   и пишет содержимое в формате, который зависит от типа (цепочка переходов, состав матрицы, плашки и т.д.).
Модель (vision) — 'qwen' (облако DashScope), 'gemini', 'local' (модель университета, .env.local-llm) или 'ollama:<имя>'. Детектор — models/<тег>/checkpoint_best_total.pth.
"""
import base64, io, json, os, re, sys
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/pipeline"))

_detector = {}


def detect(img, tag="v7", thr=0.15):
    """Рамки блоков [x1,y1,x2,y2] в порядке чтения."""
    from common.paths import ckpt, num_classes
    from common.refine import merge_side_overlaps, refine
    from common.tiling import predict_tiled
    if tag not in _detector:
        from rfdetr import RFDETRNano
        _detector[tag] = RFDETRNano(pretrain_weights=str(ckpt(tag)), resolution=512, num_classes=num_classes(ckpt(tag)))
    det = refine(predict_tiled(_detector[tag], img, threshold=thr), img.size)
    boxes = [[int(round(v)) for v in b] for b in det.xyxy]
    merged = [[min(boxes[i][0] for i in g), min(boxes[i][1] for i in g), max(boxes[i][2] for i in g), max(boxes[i][3] for i in g)]
              for g in merge_side_overlaps(boxes)]
    return reading_order(merged)


def reading_order(boxes):
    rows = []
    for b in sorted(boxes, key=lambda b: b[1]):
        for r in rows:
            if min(b[3], r["y2"]) - max(b[1], r["y1"]) > 0.5 * min(b[3] - b[1], r["y2"] - r["y1"]):
                r["items"].append(b); r["y1"] = min(r["y1"], b[1]); r["y2"] = max(r["y2"], b[3]); break
        else:
            rows.append({"y1": b[1], "y2": b[3], "items": [b]})
    return [b for r in sorted(rows, key=lambda r: r["y1"]) for b in sorted(r["items"], key=lambda b: b[0])]


def crop(img, box, pad=3, min_h=240):
    c = img.crop((max(0, box[0] - pad), max(0, box[1] - pad), min(img.width, box[2] + pad), min(img.height, box[3] + pad)))
    if c.height < min_h:
        k = min_h / c.height
        c = c.resize((max(1, round(c.width * k)), min_h), Image.LANCZOS)
    return c


def has_ink(img, box, thr=0.01):
    """В вырезе есть тёмные или цветные пиксели (доля > 1%): это не пустая стрелка и не фон."""
    c = img.crop(tuple(box)).convert("L").resize((64, 64))
    px = list(c.getdata()); bg = max(set(px), key=px.count)
    return sum(abs(v - bg) > 60 for v in px) / len(px) > thr


def png(im):
    b = io.BytesIO(); im.save(b, "PNG"); return b.getvalue()


CALLS = [0]   # число запросов к модели (для замера по проходам)


def log(msg):
    print(f"[{__import__('time').strftime('%H:%M:%S')}] {msg}", flush=True)


def call(vision, prompt, images, json_mode=True, tokens=4000):
    CALLS[0] += 1
    if vision.startswith("ollama:"):
        import urllib.request
        body = {"model": vision[7:], "stream": False, "think": False, **({"format": "json"} if json_mode else {}),
                "options": {"temperature": 0, "num_ctx": 12288, "num_predict": tokens},
                "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(i).decode() for i in images]}]}
        req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=1200).read())["message"]["content"]
    if vision.startswith("openrouter:"):                        # любая vision-модель OpenRouter, например openrouter:nvidia/nemotron-3.5-super-vl:free
        from openrouter_client import ask
        return ask(vision[11:], prompt, images, max_tokens=tokens)
    if vision == "qwen":                                       # облако Alibaba (DashScope), см. qwen_cloud.py
        from qwen_cloud import ask
        return ask(prompt, images, json_mode=json_mode, max_tokens=tokens)
    if vision == "local":                                      # модель в контуре университета (OpenAI-совместимый адрес)
        from localllm import ask
        return ask(prompt, images, json_mode=json_mode, max_tokens=tokens)
    from gemini import ask
    return ask(prompt, images, json_mode=json_mode, max_tokens=tokens)


def jparse(text):
    try:
        return json.loads(text[text.index("{"):text.rindex("}") + 1])
    except Exception:
        return None


READ_PROMPT = """Приложено {n} вырезов из одного рисунка клинических рекомендаций на русском языке, по порядку с 1 по {n}.
Для каждого перепиши текст дословно, ничего не исправляя, не переводя и не добавляя; соседние вырезы не объединяй. Числа, дозы и сокращения сохраняй как есть. Слово, перенесённое на следующую строку внутри выреза без дефиса (например «Каче ство сна», «Энд отел ины»), записывай одним целым словом.
Если в вырезе несколько чисел (в кружках, ячейках, колонках) — перепиши их все по строкам: строки раздели знаком « / », числа в строке — пробелом. Пустая строка только если в вырезе совсем нет знаков (чистая стрелка, линия). Если слово или число не разобрать — знак [?].
Ответь только JSON вида {{"1": "...", "2": "..."}}."""

VERSION = "7"   # версия промптов: входит в ключ кэша ответов (run_book.describe)

REVIEW_PROMPT = """Это рисунок из клинических рекомендаций по кардиологии (на русском языке). Его текстовые блоки уже прочитаны по вырезам, список ниже: id и текст. Сверь список с целой картинкой.
1) Исправь ошибки чтения, только если ты их видишь на картинке. Слова, разорванные переносом на слоги внутри блока («Каче ство», «Пита ние»), склей в целое слово.
2) Убери блоки, которые не являются текстом рисунка: значок, стрелка, штрих, обрывок, дубль другого блока, а также текст, которого на картинке нет (его нельзя придумывать по рисунку: подпись должна быть напечатана).
3) Добавь текст, который есть на картинке, но не вошёл в список (подписи у стрелок и осей, числа, сноски, легенда, названия строк и колонок).
Текст переписывай дословно: ничего не перефразируй, не переводи, не сокращай, числа, дозы и сокращения оставляй как на картинке. Если сомневаешься — оставь блок как есть.
Ответь JSON: {{"blocks": [{{"id": <номер из списка или null у добавленного блока>, "text": "..."}}], "changes": "кратко: что исправлено, убрано, добавлено"}}.
Блоки перечисли в порядке чтения. Блок, которого нет в твоём ответе, считается убранным.
У блока есть рамка box=[x1,y1,x2,y2] в координатах 0-1000: по ней найди его место на картинке. Блок с текстом (в том числе с числами в кружках и ячейках) не убирай; блок с пустым текстом: если в его рамке на картинке есть знаки, прочитай их, если нет — убери.

Блоки:
{blocks}"""

ASSEMBLE_PROMPT = """Это рисунок из клинических рекомендаций по кардиологии. Его текстовые блоки сверены с картинкой, список ниже: id, текст и рамка box=[x1,y1,x2,y2] в относительных координатах 0-1000 (0,0 — левый верхний угол). Тексты считай верными.
Задача: записать рисунок текстом так, чтобы по тексту можно было понять, что и с чем связано.
Главное правило: весь текст блоков сохраняется дословно, каждый блок ровно один раз; ничего не пересказывай, не объясняй, не делай выводов, не добавляй ничего от себя. Разрешено добавлять только короткие связки, которые видны на картинке: стрелки «->» с условием в скобках, названия групп и колонок, подписи значений, указание цвета у метки.
Сначала определи тип: flowchart (блок-схема, алгоритм, дерево решений), matrix (матрица, шкала риска, цветная таблица), table (таблица картинкой), chart (круговая, столбчатая диаграмма, график, шкала с осями), infographic (плашки, схема без порядка, циклы), legend (только легенда цветов), other.
Затем запиши в поле text по типу:
- flowchart: пиши деревом сверху вниз, каждый блок ОДИН раз, полностью. Следующий за ним блок — на новой строке, начиная с «-> », условие стрелки («Да», «Нет», срок) — в скобках перед блоком. Ветви — с отступом. Если стрелка ведёт в блок, уже записанный выше, не повторяй его текст: пиши «-> (см. «первые 2-3 слова блока»)». Блоки, между которыми на картинке нет стрелки или линии, записывай отдельными группами без «->»; связь пиши только там, где она нарисована, при сомнении не пиши.
- matrix: заголовок, названия строк и колонок, смысл цветов и обозначений; затем все значения: каждая группа чисел — одной записью «<подпись строки или колонки, к которой она относится>: строки чисел через « / »». Числа из блоков не пропускай и не меняй. Если над или рядом с колонками есть подписи (диапазоны, названия), укажи, какая подпись относится к какой колонке чисел (по порядку слева направо).
- table: строки, ячейки через « | ».
- chart: название, оси и единицы; для круговой — «<сегмент>: <подпись> — <значение>» по одному на строку; для остальных — ряды и значения, как подписаны на картинке (значений, которых нет на картинке, не оценивай на глаз).
- infographic: без цепочек и без повторов текста. Группы по заголовкам: «<заголовок группы>: элемент1, элемент2, …» по порядку сверху вниз и слева направо. Связь между элементами — одной короткой фразой («А -> Б»), только если она явно нарисована стрелкой или линией.
- legend: что означает каждый цвет или значок.
- other: текст блоков по порядку.
Вместо стрелок и символов в тексте используй слова или «->».
Три правила для любого типа:
Анатомические рисунки, значки и стрелки от них к плашкам не описывай — только надписи и связи между надписями.
а) «->» означает только нарисованную стрелку или линию между этими двумя элементами. Плашки, расположенные рядом или друг под другом без стрелки, в цепочку не соединяй. Каждую связь, выходящую из одного узла, пиши отдельной строкой; не склеивай много связей в одну длинную цепочку.
б) Если смысл передан цветом, положением или дугой с подписью (например, красные кружки под дугой «АД ↑», зелёные под «АД ↓»), группируй элементы по этому смыслу и называй группу её подписью: «Повышают АД: …», «Понижают АД: …». Элементы разных групп в один список не своди. Если принадлежность элемента не ясна, так и напиши.
в) Слова не заменяй и не «исправляй»: «зависимый» и «независимый», «>» и «≥», наличие «не» должны быть ровно как на картинке.
Ответь JSON: {{"kind": "...", "title": "заголовок рисунка или пусто", "text": "..."}}.

Блоки:
{blocks}"""


WHOLE_PROMPT = ("На картинке рисунок из медицинских клинических рекомендаций. Перепиши весь текст с картинки дословно, на том языке, на котором он написан. "
                "Ничего не исправляй, не переводи и не добавляй. Числа, дозы, знаки и сокращения сохраняй как есть. Каждый блок текста пиши с новой строки. "
                "Если слово или число не разобрать — знак [?].")
ONE_PROMPT = ("Перепиши весь текст с картинки дословно. Ничего не исправляй, не переводи и не добавляй пояснений. "
              "Числа, знаки и сокращения сохраняй как есть. Если есть несколько чисел (в кружках, ячейках), перепиши их построчно, числа в строке через пробел. Если знаков нет — пустая строка.")


def read_whole(png_bytes, vision):
    """Базовый способ: вся картинка одним запросом, модель сама перечисляет текст."""
    return call(vision, WHOLE_PROMPT, [png_bytes], json_mode=False, tokens=6000).strip()


def read_crops(img, boxes, vision):
    """Шаг 2: тексты кропов. облачные модели — пачками по 12 кропов в запросе; Ollama — по одному кропу (маленькие модели путаются в пачке)."""
    texts = []
    if vision.startswith("ollama:") or vision == "local":
        for b in boxes:
            texts.append(re.sub(r"\s*\n\s*", " ", call(vision, ONE_PROMPT, [png(crop(img, b))], json_mode=False, tokens=500)).strip())
        return texts
    step = 12   # вырезов в одном запросе (было 24 только для Gemini)
    nb = (len(boxes) + step - 1) // step
    for s in range(0, len(boxes), step):
        part = boxes[s:s + step]
        log(f"  проход 1: пачка {s // step + 1} из {nb} ({len(part)} вырезов) отправлена")
        ans = jparse(call(vision, READ_PROMPT.format(n=len(part)), [png(crop(img, b)) for b in part])) or {}
        got = [str(ans.get(str(k + 1), "[?]")).strip() for k in range(len(part))]
        for k, b in enumerate(part):                     # пустой ответ на вырез с содержимым: повторный запрос по одному вырезу
            if (not got[k] or got[k] == "[?]") and has_ink(img, b):
                log(f"  проход 1: вырез {s + k + 1} пришёл пустым, перечитываю отдельно")
                got[k] = re.sub(r"\s*\n\s*", " / ", call(vision, ONE_PROMPT, [png(crop(img, b))], json_mode=False, tokens=400)).strip()
        texts += got
        log(f"  проход 1: пачка {s // step + 1} из {nb} готова")
    return texts


def _listing(blocks, W=None, H=None):
    rows = []
    for b in blocks:
        d = {"id": b["id"], "text": b["text"]}
        if W:
            d["box"] = [round(b["box"][0] * 1000 / W), round(b["box"][1] * 1000 / H), round(b["box"][2] * 1000 / W), round(b["box"][3] * 1000 / H)]
        rows.append(json.dumps(d, ensure_ascii=False))
    return "\n".join(rows)


def review(png_bytes, img, blocks, vision):
    """Проход 2: целая картинка + прочитанные блоки -> исправленный список (убрать лишнее, добавить пропущенное).
    Защита: если ответ не разобрался или потерял больше половины блоков — остаются блоки первого прохода."""
    d = jparse(call(vision, REVIEW_PROMPT.format(blocks=_listing(blocks, *img.size)), [png_bytes]))
    items = d.get("blocks") if isinstance(d, dict) else None
    if not isinstance(items, list) or not items or len(items) < 0.5 * len(blocks):
        return blocks, {"ok": False, "note": "сверка не принята, оставлено чтение по вырезам"}
    old = {b["id"]: b for b in blocks}
    out, kept = [], set()
    for it in items:
        if not isinstance(it, dict) or not str(it.get("text", "")).strip():
            continue
        i = it.get("id")
        base = old.get(i)
        out.append({"id": len(out) + 1, "box": base["box"] if base else None, "text": str(it["text"]).strip(),
                    "src": "crop" if base else "added", "changed": bool(base and base["text"] != str(it["text"]).strip())})
        if base:
            kept.add(i)
    have = " ".join(_flat(b["text"]) for b in out)
    restored = [i for i in sorted(set(old) - kept)
                if len(_flat(old[i]["text"])) >= 2 and _flat(old[i]["text"]) not in have]   # защита: прочитанный блок сверка не удаляет, если он не вошёл в другой блок целиком (обрезанный кусок)
    for i in restored:
        out.append({**old[i], "id": len(out) + 1, "src": "restored", "changed": False})
    return out, {"ok": True, "restored": restored, "removed": sorted(set(old) - kept - set(restored)), "added": sum(b["src"] == "added" for b in out),
                 "changed": sum(b["changed"] for b in out if b["src"] == "crop"), "note": str(d.get("changes", ""))[:300]}


def _flat(s):
    return re.sub(r"[\W_]+", "", s.lower().replace("ё", "е"))


def coverage(text, blocks):
    """Блоки (>= 3 знаков), текста которых нет в описании; их добавляет код, чтобы ничего не терялось."""
    t = _flat(text)
    miss = []
    for b in blocks:
        whole = _flat(b["text"])
        if len(whole) < 3 or whole in t:
            continue
        toks = [x for x in (_flat(w) for w in re.split(r"[\s/|]+", b["text"])) if len(x) >= 3]   # длинные слова и диапазоны по отдельности
        if toks and sum(x in t for x in toks) / len(toks) >= 0.8:
            continue                                                                          # содержимое есть, модель лишь переставила части
        miss.append(b["text"])
    return miss


def assemble(png_bytes, img, blocks, vision):
    """Проход 3: целая картинка + сверенные блоки -> тип и описание (весь текст блоков остаётся, добавляются только связки)."""
    W, H = img.size
    sized = [{**b, "box": b["box"] or [0, 0, W, H]} for b in blocks]   # у добавленных блоков рамки нет
    raw = call(vision, ASSEMBLE_PROMPT.format(blocks=_listing(sized, W, H)), [png_bytes])
    d = jparse(raw)
    if not d:
        return {"kind": "unparsed", "title": "", "text": raw, "missing": []}
    text = d.get("text", "")
    text = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False)
    miss = coverage(text, blocks)
    if miss:
        text += "\n\nТекст на картинке, не вошедший в описание: " + "; ".join(miss)
    return {"kind": d.get("kind"), "title": d.get("title", ""), "text": text, "missing": miss}


CHECK_PROMPT = """Это рисунок из клинических рекомендаций по кардиологии и его черновое текстовое описание. Описание будет использовать врач, ошибка меняет лечение. Проверь описание по картинке:
1) Каждую связь «->» и вложенность: есть ли на картинке стрелка или линия именно от этого элемента именно к тому и в эту сторону? Для блок-схемы проследи каждую стрелку от начала до конца и убедись, что она есть в описании и ведёт в тот же блок. Лишние связи убери, неверные исправь, пропущенные добавь.
2) Каждую группу: все ли элементы в своей группе (цвет, колонка, дуга, сторона), не слиты ли противоположные по смыслу?
3) Слова и числа побуквенно там, где это меняет смысл: «не», «зависимый/независимый», «>/≥», «</≤», дозы, единицы.
4) Для матриц: каждой паре «строка — колонка» соответствует ровно одна запись; лишние строки убери.
Правь только то, что неверно; текст блоков не сокращай и не пересказывай.
Ответь JSON: {{"text": "исправленное описание целиком", "fixes": "кратко, что исправлено, или пусто"}}.

Описание:
{text}"""


def check(png_bytes, res, vision):
    """Проход 4: готовое описание сверяется с картинкой (связи, группы, слова). Ответ принимается, если он не потерял текст."""
    d = jparse(call(vision, CHECK_PROMPT.format(text=res["text"]), [png_bytes]))
    new = d.get("text") if isinstance(d, dict) else None
    if not isinstance(new, str) or len(_flat(new)) < 0.85 * len(_flat(res["text"])):
        return {**res, "check": "не принята"}
    if res.get("kind") == "flowchart":      # на блок-схемах проверка чаще портит стрелки и ветки, чем чинит: только подсказка для глаз
        return {**res, "suggested": new, "check": str(d.get("fixes", ""))[:400]}
    return {**res, "text": new, "draft": res["text"], "check": str(d.get("fixes", ""))[:400]}


def read_figure(png_bytes, vision, detector_tag="v7", boxes=None, with_assemble=True, with_review=True, reader=None):
    """reader (или KB_READER в окружении) — чтение вырезов местной моделью: "paddlevl" или "paddlevl:<папка дообучения>"; пусто — читает vision.
    Тогда в результате есть check_blocks: номера блоков, которые нужно сверить глазами, и почему.
    Три прохода. boxes — готовые рамки (для проверки чтения без ошибок детектора); иначе рамки находит детектор.
    1) вырезы читаются пачками; 2) сверка с целой картинкой; 3) описание. Результат: kind, title, text, blocks (после сверки), review."""
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    boxes = boxes if boxes is not None else detect(img, detector_tag)
    import time
    tm, c0, t0 = {}, CALLS[0], time.time()
    log(f"ПРОХОД 1 (чтение вырезов): начинаю, блоков {len(boxes)}")
    reader = reader or os.environ.get("KB_READER") or None; marks = {}
    if reader:                                          # местное чтение: вторая модель и слова из книг отмечают сомнительные блоки
        from readers import read_checked
        got = read_checked([img.crop((max(0, b[0] - 3), max(0, b[1] - 3), b[2] + 3, b[3] + 3)) for b in boxes], reader) if boxes else []
        texts = [g["text"] for g in got]; marks = {i + 1: g["doubts"] for i, g in enumerate(got) if g["doubts"]}
        log(f"  прочитано местной моделью, на проверку блоков: {len(marks)}")
    else:
        texts = read_crops(img, boxes, vision)
    tm["1 чтение вырезов"] = (round(time.time() - t0, 1), CALLS[0] - c0); c0, t0 = CALLS[0], time.time()
    log(f"ПРОХОД 1 ГОТОВ: {tm['1 чтение вырезов'][0]} с, запросов {tm['1 чтение вырезов'][1]}, прочитано с текстом {sum(bool(x.strip()) for x in texts)} из {len(texts)}")
    blocks = [{"id": i + 1, "box": b, "text": t} for i, (b, t) in enumerate(zip(boxes, texts))]
    rev = None
    if with_review and with_assemble:
        log("ПРОХОД 2 (сверка с целой картинкой): отправляю")
        blocks, rev = review(png_bytes, img, blocks, vision)
    tm["2 сверка"] = (round(time.time() - t0, 1), CALLS[0] - c0); c0, t0 = CALLS[0], time.time()
    log(f"ПРОХОД 2 ГОТОВ: {tm['2 сверка'][0]} с, запросов {tm['2 сверка'][1]}, блоков после сверки {len(blocks)}, {rev.get('note', '') if rev else ''}")
    log("ПРОХОД 3 (описание): отправляю")
    res = assemble(png_bytes, img, blocks, vision) if with_assemble else {"kind": None, "title": "", "text": " ".join(texts)}
    tm["3 описание"] = (round(time.time() - t0, 1), CALLS[0] - c0); c0, t0 = CALLS[0], time.time()
    if with_assemble and res.get("kind") not in ("unparsed", "legend"):
        res = check(png_bytes, res, vision)
        tm["4 проверка"] = (round(time.time() - t0, 1), CALLS[0] - c0)
        log(f"ПРОХОД 4 ГОТОВ: {tm['4 проверка'][0]} с, исправлено: {res.get('check') or 'ничего'}")
    log(f"ПРОХОД 3 ГОТОВ: {tm['3 описание'][0]} с, запросов {tm['3 описание'][1]}, тип {res.get('kind')}, не вошло в описание блоков: {len(res.get('missing', []))}")
    return {**res, "blocks": blocks, "read": texts, "review": rev, "timing": tm, **({"check_blocks": [{"id": i, "box": boxes[i - 1], "text": texts[i - 1], "doubts": d} for i, d in marks.items()], "reader": reader} if reader else {})}
