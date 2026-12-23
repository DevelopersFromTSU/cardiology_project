"""Детектор блоков (RF-DETR) -> вырезы -> локальная VLM в Ollama читает каждый вырез.

Запуск (Ollama должна быть запущена, модель скачана: ollama pull qwen3-vl:8b):
    python scripts/infer/read_blocks_ollama.py data/test_images/flowchart
    python scripts/infer/read_blocks_ollama.py картинка.jpg --thr 0.4 --model qwen3-vl:8b --ckpt v5

Аргументы: файлы и/или папки с .png/.jpg/.jpeg.
Результат: папка work/read_out/<имя картинки>/
    crops/NN_block.png   вырезы в порядке чтения (номер = id блока)
    overlay.png          картинка с пронумерованными рамками (зелёные)
    result.json          для каждого блока: id, класс, уверенность, рамка, текст модели
    result.txt           тексты блоков подряд в порядке чтения
    assembled.txt        (с --assemble) описание всей схемы связным текстом: модель получает
                         целую картинку + список блоков с текстом и координатами 0-1000

    python scripts/infer/read_blocks_ollama.py картинка.jpg --openrouter
    python scripts/infer/read_blocks_ollama.py картинка.jpg --assemble
    python scripts/infer/read_blocks_ollama.py картинка.jpg --assemble --assemble-model qwen3-vl:8b
"""
import argparse, base64, io, json, re, sys, time, urllib.error, urllib.request
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import WORK, DEFAULT_MODEL, ckpt, num_classes
from common.tiling import predict_tiled
from common.refine import refine, merge_side_overlaps
from rfdetr import RFDETRNano
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tables"))
from restore_llm import MODELS, call_openrouter, parse   # только стандартная библиотека

HERE = Path(__file__).parent
COL = (0, 170, 0)

PROMPT = (
    "На картинке фрагмент схемы из медицинских клинических рекомендаций. "
    "Перепиши весь текст с картинки дословно, на том языке, на котором он написан. "
    "Ничего не исправляй, не переводи и не добавляй пояснений. "
    "Сохраняй числа, знаки и сокращения как есть. Сохраняй переносы строк. "
    "Если текста нет, ответь пустой строкой."
)

ap = argparse.ArgumentParser()
ap.add_argument("inputs", nargs="+", help="файлы или папки с картинками")
ap.add_argument("--thr", type=float, default=0.15, help="порог уверенности детектора (низкий, чтобы не терять мелкие подписи и цифры; слабые дубли на стыке подписей убирает refine.py)")
ap.add_argument("--model", default="qwen3-vl:8b", help="модель в Ollama")
ap.add_argument("--host", default="http://localhost:11434", help="адрес Ollama")
ap.add_argument("--pad", type=int, default=2, help="доп. запас при вырезке, px (основной запас уже добавлен refine.py с учётом соседей)")
ap.add_argument("--min-h", type=int, default=240, help="увеличить вырез, если он ниже этой высоты, px (240: на схеме с подкастами это исправило потерянный знак «?»)")
ap.add_argument("--assemble", action="store_true", help="второй этап: собрать схему целиком")
ap.add_argument("--assemble-model", default=None, help="модель для сборки (по умолчанию та же, что --model)")
ap.add_argument("--ckpt", default=DEFAULT_MODEL, help="тег модели в models/ (v5, v6) или путь к .pth")
ap.add_argument("--out", default=str(WORK / "read_out"))
ap.add_argument("--split", action="store_true", help="резать картинку на 2 части всегда (матрицы риска); иначе только длиннее 2200 px")
ap.add_argument("--openrouter", nargs="?", const=MODELS["openrouter"], help="читать вырезы моделью OpenRouter (ключ в .env), а не Ollama")
ap.add_argument("--batch", type=int, default=10, help="вырезов в одном запросе OpenRouter (у бесплатных моделей лимит запросов)")
a = ap.parse_args()


def collect(inputs):
    imgs = []
    for s in inputs:
        p = Path(s)
        if p.is_dir():
            imgs += [f for f in sorted(p.iterdir()) if f.suffix.lower() in (".png", ".jpg", ".jpeg")]
        elif p.is_file():
            imgs.append(p)
        else:
            print("не найдено:", s)
    return imgs


def reading_order(dets):
    """Сверху вниз, в одной строке слева направо. Строка = блоки, перекрытые по вертикали больше чем наполовину."""
    dets = sorted(dets, key=lambda d: d["box"][1])
    rows = []
    for d in dets:
        y1, y2 = d["box"][1], d["box"][3]
        for row in rows:
            ry1, ry2 = row["y1"], row["y2"]
            inter = min(y2, ry2) - max(y1, ry1)
            if inter > 0.5 * min(y2 - y1, ry2 - ry1):
                row["items"].append(d); row["y1"] = min(ry1, y1); row["y2"] = max(ry2, y2)
                break
        else:
            rows.append({"y1": y1, "y2": y2, "items": [d]})
    out = []
    for row in sorted(rows, key=lambda r: r["y1"]):
        out += sorted(row["items"], key=lambda d: d["box"][0])
    return out


def crop(img, box, pad, min_h):
    x1, y1, x2, y2 = box
    c = img.crop((max(0, x1 - pad), max(0, y1 - pad), min(img.width, x2 + pad), min(img.height, y2 + pad)))
    if c.height < min_h:  # мелкий текст VLM читает хуже: увеличиваем
        k = min_h / c.height
        c = c.resize((max(1, round(c.width * k)), min_h), Image.LANCZOS)
    return c


ASSEMBLE_PROMPT = (
    "На картинке схема из медицинских клинических рекомендаций. Её текстовые блоки уже прочитаны, "
    "ниже их список в формате JSON: id, текст и рамка box = [x1, y1, x2, y2] в относительных координатах "
    "от 0 до 1000 (0,0 — левый верхний угол). Тексты блоков считай верными, не переписывай их.\n\n"
    "Опиши схему связным текстом на русском для базы знаний: что она показывает, как блоки связаны "
    "(порядок, вложенность, стрелки, оси, что под чем), какие выводы из неё следуют. "
    "Используй только то, что есть на картинке и в блоках, ничего не добавляй от себя. "
    "Вместо стрелок и символов пиши словами: «если ..., то ...», «затем», «приводит к». "
    "Без вступлений, списков и markdown, только текст.\n\nБлоки:\n"
)


def ask_ollama(c, prompt=PROMPT, model_name=None, limit=500):
    buf = io.BytesIO(); c.save(buf, "PNG")
    body = {"model": model_name or a.model, "stream": False, "think": False,
            "options": {"temperature": 0, "num_predict": limit},     # без предела модель на части вырезов зацикливается
            "messages": [{"role": "user", "content": prompt,
                          "images": [base64.b64encode(buf.getvalue()).decode()]}]}

    def post(b):
        req = urllib.request.Request(a.host.rstrip("/") + "/api/chat", data=json.dumps(b).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())

    try:
        resp = post(body)
    except urllib.error.HTTPError as e:  # модель без режима рассуждений может не принять "think"
        if e.code == 400 and "think" in e.read().decode(errors="replace").lower():
            body.pop("think"); resp = post(body)
        else:
            raise
    text = resp.get("message", {}).get("content", "")
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    return text


def read_openrouter(crops):
    """Все вырезы пачками: {номер: текст}. Что модель не вернула, остаётся «?»."""
    texts = {}
    for start in range(0, len(crops), a.batch):
        part = crops[start:start + a.batch]
        prompt = (f"Приложено {len(part)} вырезов из одной схемы клинических рекомендаций на русском языке, по порядку с 1 по {len(part)}. "
                  "Для каждого перепиши его текст дословно, ничего не исправляя и не добавляя; соседние вырезы между собой не объединяй. "
                  "Если текста в вырезе нет (стрелка, рисунок) — пустая строка. Если разобрать текст нельзя — знак ?. "
                  'Ответь только JSON вида {"1": "...", "2": "..."}.')
        images = []
        for c in part:
            buf = io.BytesIO(); c.save(buf, "PNG"); images.append(base64.b64encode(buf.getvalue()).decode())
        answer = parse(call_openrouter(a.openrouter, prompt, images)) or {}
        for k in range(len(part)):
            texts[start + k + 1] = str(answer.get(str(k + 1), "?"))
        print(f"  OpenRouter: прочитано {start + len(part)} из {len(crops)}", flush=True)
    return texts


def joined(t):
    """Склеить перенос по слогам: «Потенци-\\nальная» -> «Потенциальная»; остальные переводы строк -> пробел.
    Дефис сохраняем, если после переноса стоит ЗАГЛАВНАЯ буква или цифра («Self-\\nHelp» -> «Self-Help»,
    «COVID-\\n19» -> «COVID-19»): перенос слога даёт строчную. Составные слова со строчной («желудочно-\\nкишечном») по-прежнему склеиваются без дефиса;
    исходный текст с переносами лежит в поле text, ничего не теряется."""
    t = re.sub(r"(\w)-[ \t]*\n[ \t]*(?=[A-ZА-ЯЁ0-9])", r"\1-", t)
    t = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", t)
    return re.sub(r"\s*\n\s*", " ", t).strip()


imgs = collect(a.inputs)
if not imgs:
    sys.exit("Нет картинок")
try:
    if not a.openrouter:
        urllib.request.urlopen(a.host.rstrip("/") + "/api/tags", timeout=5)
except Exception as e:
    sys.exit(f"Ollama не отвечает на {a.host}: {e}\nЗапусти Ollama и проверь: ollama pull {a.model}")

model = RFDETRNano(pretrain_weights=str(ckpt(a.ckpt)), resolution=512, num_classes=num_classes(ckpt(a.ckpt)))
try:
    font = ImageFont.truetype("arial.ttf", 16)
except OSError:
    font = ImageFont.load_default()

for f in imgs:
    img = Image.open(f).convert("RGB")
    det = predict_tiled(model, img, threshold=a.thr, force=a.split)
    det = refine(det, img.size)
    dets = [{"box": [int(round(v)) for v in xyxy], "conf": float(s)}
            for xyxy, s in zip(det.xyxy, det.confidence)]
    merged = []   # рамки, налезающие друг на друга сбоку, читаем одним вырезом
    for g in merge_side_overlaps([d["box"] for d in dets]):
        bs = [dets[i]["box"] for i in g]
        merged.append({"box": [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)],
                       "conf": max(dets[i]["conf"] for i in g), "n": len(g)})
        if len(g) > 1:
            print(f"  склеено {len(g)} рамок -> {merged[-1]['box']}")
    dets = reading_order(merged)

    od = Path(a.out) / f.stem; (od / "crops").mkdir(parents=True, exist_ok=True)
    over = img.copy(); dr = ImageDraw.Draw(over); w = max(2, img.width // 600)
    results = []
    print(f"\n{f.name}: найдено {len(dets)} блоков")
    remote = read_openrouter([crop(img, d["box"], a.pad, a.min_h) for d in dets]) if a.openrouter else None
    for i, d in enumerate(dets, 1):
        c = crop(img, d["box"], a.pad, a.min_h)
        name = f"{i:02d}.png"
        c.save(od / "crops" / name)
        t0 = time.time()
        try:
            text = remote[i] if remote else ask_ollama(c)
        except Exception as e:
            text = ""; print(f"  [{i}] ошибка Ollama: {e}")
        x1, y1, x2, y2 = d["box"]
        norm = [round(x1 / img.width * 1000), round(y1 / img.height * 1000),
                round(x2 / img.width * 1000), round(y2 / img.height * 1000)]
        results.append({"id": i, "conf": round(d["conf"], 3),
                        "box": d["box"], "box_norm": norm, "crop": f"crops/{name}", "text": text, "text_joined": joined(text),
                        "sec": round(time.time() - t0, 1)})
        x1, y1, x2, y2 = d["box"]
        dr.rectangle([x1, y1, x2, y2], outline=COL, width=w)
        dr.text((x1 + 2, max(0, y1 - 18)), f"{i}", fill=COL, font=font)
        print(f"  [{i}] {d['conf']:.2f} box {d['box']} norm {norm} ({results[-1]['sec']} с): {joined(text)}")

    over.save(od / "overlay.png")
    assembled = None
    if a.assemble:
        blocks = [{"id": r["id"], "text": r["text_joined"], "box": r["box_norm"]} for r in results]
        m = a.assemble_model or a.model
        t0 = time.time()
        try:
            assembled = ask_ollama(img, ASSEMBLE_PROMPT + json.dumps(blocks, ensure_ascii=False, indent=1), m, limit=3000)
            (od / "assembled.txt").write_text(assembled, encoding="utf-8")
            print(f"\n  Сборка ({m}, {time.time() - t0:.1f} с):\n  {assembled}")
        except Exception as e:
            print(f"  сборка: ошибка Ollama: {e}")
    json.dump({"image": str(f), "size": [img.width, img.height], "model": a.openrouter or a.model, "thr": a.thr,
               "blocks": results, "assembled": assembled},
              open(od / "result.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    (od / "result.txt").write_text("\n".join(f"[{r['id']}] {r['text_joined']}" for r in results), encoding="utf-8")
    print("  ->", od)
