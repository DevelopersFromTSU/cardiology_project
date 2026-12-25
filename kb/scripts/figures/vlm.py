"""Локальная VLM (Ollama, CPU) как второе мнение по связям блок-схемы, которые код не смог подтвердить наконечником.

Модель не пересказывает текст: на картинке нарисованы номера узлов, модель отвечает только про пары номеров —
есть ли между ними стрелка и куда. Текст узлов в описании остаётся из OCR.

    check_edges(img, res) -> res с полями у неуверенных связей: "vlm" (src_dst | dst_src | none | ?) и "doubt" (пояснение)
Настройка: KB_VLM_MODEL (по умолчанию qwen3.5:4b), OLLAMA_HOST (по умолчанию http://localhost:11434).
num_ctx задаётся явно: с контекстом по умолчанию Ollama на 14 ГБ ОЗУ убивается OOM.
"""
import base64
import io
import json
import os
import re
import urllib.request

MODEL = os.environ.get("KB_VLM_MODEL", "qwen3.5:4b")
HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
SIDE = 1024          # длинная сторона картинки для модели
BATCH = 8            # вопросов за один запрос

PROMPT = """Это блок-схема из клинических рекомендаций. Красными номерами в кружках отмечены её блоки.
Для каждой пары номеров ниже посмотри на картинку и ответь, соединены ли эти два блока нарисованной стрелкой или линией напрямую (не через другие блоки) и куда смотрит стрелка.
Ответ для пары «A B»: «A>B» — стрелка от A к B; «B>A» — стрелка от B к A; «нет» — прямой линии между ними нет.
Пары:
{pairs}
Ответь только JSON вида {{"1": "3>5", "2": "нет"}} — по номеру пары."""


def marked(img, nodes):
    """Картинка с номерами узлов (красные кружки у левого верхнего угла рамки), уменьшенная до SIDE."""
    from PIL import Image, ImageDraw, ImageFont
    im = img.convert("RGB").copy()
    k = max(im.size) / SIDE
    r = max(9, int(11 * k))
    d = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("DejaVuSans-Bold.ttf", int(r * 1.3))
    except OSError:
        f = None
    for n in nodes:
        x, y = n["box"][0], n["box"][1]
        d.ellipse([x - r, y - r, x + r, y + r], fill=(220, 0, 0))
        d.text((x, y), str(n["id"]), fill="white", font=f, anchor="mm")
    if k > 1:
        im = im.resize((round(im.width / k), round(im.height / k)), Image.LANCZOS)
    return im


def ask(image, prompt, tokens=300):
    buf = io.BytesIO()
    image.save(buf, "PNG")
    body = {"model": MODEL, "prompt": prompt, "images": [base64.b64encode(buf.getvalue()).decode()], "stream": False,
            "think": False, "format": "json", "options": {"temperature": 0, "num_predict": tokens, "num_ctx": 4096}}
    req = urllib.request.Request(HOST + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))["response"]


def verdict(text, a, b):
    t = str(text).replace(" ", "").replace("→", ">").replace("->", ">").lower()
    if t.startswith("нет") or t in ("none", "no", ""):
        return "none"
    if t == f"{a}>{b}":
        return "src_dst"
    if t == f"{b}>{a}":
        return "dst_src"
    return "?"


def check_edges(img, res, model=None):
    """Неуверенные связи (без наконечника) -> вопрос модели. Ответ только дописывается в пояснение «проверить»:
    связи модель не переворачивает и не удаляет. Проверка на НЖТ стр. 119 и ФП стр. 208 (16 пар, из них 8 перевёрнутых
    или несуществующих): qwen3.5:4b — 9 из 16, qwen3.5:9b — 11 из 16; обе повторяют порядок пары из вопроса и не
    распознают перевёрнутую стрелку, 4b ещё и соединяет соседние блоки."""
    global MODEL
    if model:
        MODEL = model
    from PIL import Image
    im = Image.open(img) if isinstance(img, (str, os.PathLike)) else img
    todo = [e for e in res["edges"] if not e["sure"]]
    if not todo:
        return res
    pic = marked(im, res["nodes"])
    for i in range(0, len(todo), BATCH):
        part = todo[i:i + BATCH]
        pairs = "\n".join(f"{k + 1}) {e['src']} {e['dst']}" for k, e in enumerate(part))
        try:
            raw = ask(pic, PROMPT.format(pairs=pairs))
            ans = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
        except Exception:                          # модель недоступна или ответила не JSON: пояснение без её мнения
            ans = {}
        for k, e in enumerate(part):
            v = verdict(ans.get(str(k + 1), ""), e["src"], e["dst"]) if ans else "?"
            e["vlm"] = v
            note = {"src_dst": "модель видит стрелку в ту же сторону", "dst_src": "модель видит стрелку в обратную сторону",
                    "none": "модель связи не видит", "?": "модель не ответила"}[v]
            e["doubt"] = (e.get("doubt") or "наконечника не видно, направление по расположению") + f"; {note}"
    return res
