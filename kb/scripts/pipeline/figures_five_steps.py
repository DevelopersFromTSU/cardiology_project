"""Рисунок -> проверенный текст и описание за пять шагов.
  1. RF-DETR находит текстовые блоки, из рамок вырезаются кусочки.
  2. Каждый блок читают две местные модели: PaddleOCR-VL (дообученная, вариант А) и Qwen (вариант Б).
  3. Код сравнивает ответы. Совпали, и слова есть в книгах — текст принят. Иначе блок спорный.
  4. Сильная модель получает весь рисунок, вырезы спорных блоков и оба варианта, выбирает текст и пишет описание (один запрос).
  5. Пометка для человека остаётся, если варианты разошлись в числах или сильная модель не выбрала ни один из них.
    python scripts/pipeline/figures_five_steps.py <картинка.png> [ещё картинки] [--strong gemini|qwen|openrouter:<модель>]
Результат: work/reading/five_steps/<имя>.json и .txt. В конвейер (run_book.py) не включено."""
import argparse, io, json, sys
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/pipeline")]
import figures_read as fr
import text_repair as tr

READER_A, READER_B = "models/reading/v1", "Qwen/Qwen3.5-0.8B"
OUT = ROOT / "work/reading/five_steps"
SHORT = 3        # «на вырезе нет текста» принимаем без пометки, только если и модель А прочитала не больше трёх знаков

PROMPT = """Это рисунок из клинических рекомендаций по кардиологии (первая картинка). Его текстовые блоки уже прочитаны, список ниже: id, текст и рамка box=[x1,y1,x2,y2] в координатах 0-1000 (0,0 — левый верхний угол).
Сделай две вещи.

ЧАСТЬ 1. Спорные блоки. Их прочитали две программы, ответы разные или сомнительные. После рисунка приложены вырезы этих блоков в таком порядке: {order}.
Для каждого посмотри на вырез и перепиши, что на нём напечатано, буква в букву: ничего не исправляй по смыслу, числа, знаки < > ≤ ≥ и сокращения — ровно как на картинке. Варианты А и Б — подсказки, оба могут быть неверны.
Если текст не разобрать, поставь text = "[?]". Если на вырезе нет букв и цифр (только стрелка, линия, значок, рисунок), поставь text = "".
{disputed}

ЧАСТЬ 2. Описание рисунка. """ + fr.ASSEMBLE_PROMPT.split("Задача: ", 1)[1].split("Ответь JSON", 1)[0].replace("{{", "{").replace("}}", "}").replace("{", "{{").replace("}", "}}") + """
Для спорных блоков бери в описание текст, который ты выбрал в части 1. Если на рисунке есть текст, которого нет ни в одном блоке (подпись у стрелки, строка таблицы), включи его в описание и перечисли в поле added.
Ответь JSON: {{"disputed": [{{"id": <номер>, "choice": "А" | "Б" | "нет", "text": "что напечатано на вырезе"}}], "added": ["..."], "kind": "...", "title": "заголовок рисунка или пусто", "text": "описание"}}.

Блоки (у спорных вместо текста пометка):
{blocks}"""


def step1(img, detector="v7"):
    boxes = fr.detect(img, detector)
    return boxes, [img.crop((max(0, b[0] - 3), max(0, b[1] - 3), b[2] + 3, b[3] + 3)) for b in boxes]


def step2(crops, a=READER_A, b=READER_B):
    """-> [(текст А, уверенность по знакам)], [текст Б]. Модели работают по очереди: вместе в 4 ГБ не помещаются."""
    import readers
    conf = []; lora = str(ROOT / a); key = ("paddlevl", lora)
    readers.paddlevl_load(lora); readers._alone(key)
    A = readers.paddlevl(crops, lora, conf=conf)
    readers._alone(b)
    return list(zip(A, conf)), readers.vlm(crops, b)


def numbers(t):
    return tr.re.findall(r"\d+(?:[.,]\d+)?|[<>≤≥%]", tr.bare(t))


def step3(a, conf, b):
    """-> {a, b, text, doubts}: пустой doubts — текст принят."""
    r = tr.repair(a, conf, b)
    return {"a": r["text"], "b": tr.repair(b)["text"], "text": r["text"], "doubts": [d["why"] for d in r["doubts"]]}


def step4(png, img, boxes, blocks, strong="gemini"):
    """Один запрос к сильной модели. -> разобранный ответ или None."""
    W, H = img.size; ask = [i for i, x in enumerate(blocks) if x["doubts"]]
    rows = [json.dumps({"id": i + 1, "text": "(спорный, см. часть 1)" if x["doubts"] else x["text"],
                        "box": [round(b[0] * 1000 / W), round(b[1] * 1000 / H), round(b[2] * 1000 / W), round(b[3] * 1000 / H)]}, ensure_ascii=False)
            for i, (x, b) in enumerate(zip(blocks, boxes))]
    dis = [json.dumps({"id": i + 1, "А": blocks[i]["a"], "Б": blocks[i]["b"]}, ensure_ascii=False) for i in ask]
    p = PROMPT.format(order=", ".join(f"id {i + 1}" for i in ask) or "спорных нет", disputed="\n".join(dis) or "Спорных блоков нет: верни пустой список.", blocks="\n".join(rows))
    return fr.jparse(fr.call(strong, p, [png] + [fr.png(fr.crop(img, boxes[i])) for i in ask], tokens=8000))


def step5(blocks, ans):
    """Выбор сильной модели -> итоговый текст и пометки. Сравнение без пробелов, переносов и маркеров списка."""
    got = {d.get("id"): d for d in (ans or {}).get("disputed") or [] if isinstance(d, dict)}
    out = []
    for i, x in enumerate(blocks, 1):
        r = {**x, "id": i, "chosen": None, "mark": []}
        if x["doubts"]:
            t = got.get(i, {}).get("text"); t = t.strip() if isinstance(t, str) else None; r["strong"] = t
            if t == "" and len(tr.re.findall(r"\w", x["a"])) <= SHORT:      # стрелка, линия или рисунок: местные модели видят в них «I», «-», «Ж»
                r["chosen"], r["text"] = "не текст", ""; out.append(r); continue
            if not t or "[?]" in t:
                r["mark"].append("сильная модель не прочитала блок")
            else:                                                          # текст всегда её: в вариантах бывают чужой регистр и запись формулой
                r["chosen"] = "А" if tr.bare(t) == tr.bare(x["a"]) else "Б" if tr.bare(t) == tr.bare(x["b"]) else "нет"; r["text"] = t
                if r["chosen"] == "нет":
                    r["mark"].append("не подошёл ни один вариант, текст взят у сильной модели")
            if numbers(x["a"]) != numbers(x["b"]):
                r["mark"].append("числа прочитаны по-разному")
        out.append(r)
    return out


def finish(png, boxes, blocks, strong="gemini"):
    """Шаги 4–5. blocks — ответы step3 по блокам рисунка."""
    img = Image.open(io.BytesIO(png)).convert("RGB")
    ans = step4(png, img, boxes, blocks, strong)
    res = [{**r, "box": b} for r, b in zip(step5(blocks, ans), boxes)]; text = (ans or {}).get("text") or ""
    text = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False)
    return {"kind": (ans or {}).get("kind"), "title": (ans or {}).get("title") or "", "text": text, "blocks": res,
            "added": [str(t) for t in (ans or {}).get("added") or []], "missing": lost(str((ans or {}).get("title") or "") + "\n" + text, res), "ok": bool(ans)}


def lost(text, blocks):
    """Блоки, которых нет в описании. Каждая строка блока ищется отдельно (ряды чисел в матрице), без учёта пробелов, регистра и верхних индексов."""
    t = tr.bare(text)
    return [m for m in fr.coverage(text, blocks) if not all(tr.bare(x) in t for x in m.split("\n"))]


def report(name, r):
    B = r["blocks"]; bad = [b for b in B if b["mark"]]
    return (f"{name}: блоков {len(B)}, спорных {sum(bool(b['doubts']) for b in B)}, на проверку человеку {len(bad)}\n"
            + "".join(f"  {b['id']}. {b['text']!r} — {'; '.join(b['mark'])} (А: {b['a']!r}, Б: {b['b']!r})\n" for b in bad)
            + (f"  в описание не вошло: {r['missing']}\n" if r["missing"] else "") + (f"  добавлено сильной моделью: {r['added']}\n" if r["added"] else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--strong", default="gemini"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); P = [Path(f).read_bytes() for f in a.files]
    cut = [step1(Image.open(io.BytesIO(p)).convert("RGB")) for p in P]
    import torch
    fr._detector.clear(); torch.cuda.empty_cache()
    A, B = step2([c for _, cs in cut for c in cs]); k = 0
    for f, p, (boxes, crops) in zip(a.files, P, cut):
        r = finish(p, boxes, [step3(*A[j], B[j]) for j in range(k, k + len(boxes))], a.strong); k += len(boxes); n = Path(f).stem
        (OUT / f"{n}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8"); (OUT / f"{n}.txt").write_text(r["text"], encoding="utf-8")
        print(report(n, r))
