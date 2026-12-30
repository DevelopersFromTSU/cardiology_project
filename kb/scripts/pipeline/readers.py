"""Чтение текста с вырезов местными моделями (без облака). Одна функция: read(имя, [PIL.Image]) -> [текст].
  eslav          PP-OCRv5 для русского, украинского, белорусского (8 МБ, onnxruntime, процессор). Читает по одной строке, поэтому строки в вырезе сначала находит детектор строк.
  paddlevl       PaddleOCR-VL 1.8 (0,9 млрд параметров, transformers). Читает вырез целиком.
  ollama:<имя>   любая модель с картинками в Ollama, например ollama:qwen3.5:2b.
  vlm:<имя>      модель с картинками с Hugging Face, например vlm:Qwen/Qwen3.5-0.8B.
paddlevl:<папка> — та же модель с дообученной добавкой (LoRA) из папки."""
import base64, io, json, os, re, sys, urllib.request
import numpy as np
from PIL import Image

ESLAV, PVL = "PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx", "PaddlePaddle/PaddleOCR-VL-1.8"
PROMPT = ("Перепиши весь текст с картинки дословно, на том языке, на котором он написан. Ничего не исправляй, не переводи и не добавляй пояснений. "
          "Числа, знаки и сокращения сохраняй как есть. Если несколько строк, пиши их с новой строки.")
DET_SIDE = 320   # до скольких точек увеличивать меньшую сторону выреза при поиске строк
_m = {}


FILES = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.yml", "*.onnx"]   # что качаем с Hugging Face (без картинок и описаний)


def _snap(repo):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, allow_patterns=FILES, local_files_only=True)


def _up(im, min_h):
    return im if im.height >= min_h else im.resize((max(1, round(im.width * min_h / im.height)), min_h), Image.LANCZOS)


# ---------- PP-OCRv5 (строки) ----------
def _eslav_load():
    if "eslav" not in _m:
        import onnxruntime as ort, yaml
        ort.set_default_logger_severity(3)
        from pathlib import Path
        from rapidocr_onnxruntime import RapidOCR
        d = Path(_snap(ESLAV)); chars = yaml.safe_load((d / "inference.yml").read_text(encoding="utf-8"))["PostProcess"]["character_dict"]
        ocr = RapidOCR(); r = ocr.text_detector.preprocess_op[0]; r.limit_side_len, r.limit_type = DET_SIDE, "min"   # по умолчанию 736: вчетверо медленнее
        _m["eslav"] = (ocr, ort.InferenceSession(str(d / "inference.onnx"), providers=["CPUExecutionProvider"]), [""] + [str(c) for c in chars] + [" "])
    return _m["eslav"]


def eslav_line(im):
    """Одна строка -> (текст, уверенность по каждому знаку)."""
    _, ses, chars = _eslav_load()
    w = max(16, round(im.width * 48 / im.height))
    a = np.asarray(im.convert("RGB").resize((w, 48), Image.BICUBIC))[:, :, ::-1].astype("float32") / 127.5 - 1
    p = ses.run(None, {ses.get_inputs()[0].name: a.transpose(2, 0, 1)[None]})[0][0]
    ids = p.argmax(1); keep = [i for i in range(len(ids)) if ids[i] and (i == 0 or ids[i] != ids[i - 1])]
    return "".join(chars[ids[i]] for i in keep), [float(p[i].max()) for i in keep]


def _find(im, side):
    ocr = _eslav_load()[0]; r0 = ocr.text_detector.preprocess_op[0]
    z = _up(im, 96); k = z.height / im.height; pad = 24
    c = Image.new("RGB", (z.width + 2 * pad, z.height + 2 * pad), z.getpixel((1, 1))); c.paste(z, (pad, pad))
    if side != r0.limit_side_len:                      # крупнее и медленнее: вторая попытка, когда часть букв осталась вне строк
        k2 = max(1, side / min(c.size)); c = c.resize((round(c.width * k2), round(c.height * k2)), Image.BICUBIC)
    else:
        k2 = 1
    r = ocr.text_detector(np.asarray(c)[:, :, ::-1]); r = r[0] if isinstance(r, tuple) else r
    bs = [] if r is None else [(b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()) for b in np.asarray(r)]
    return [[max(0, (v / k2 - pad) / k) for v in b] for b in bs]


def letters(im):
    """Рамки пятен, похожих на буквы: не рамка блока, не линия, не пыль."""
    import cv2
    g = np.asarray(im.convert("L")); z = max(1, round(64 / max(1, im.height))) if im.height < 64 else 1
    g = cv2.resize(g, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC) if z > 1 else g
    bg = np.bincount(g.ravel(), minlength=256).argmax(); m = (np.abs(g.astype(int) - int(bg)) > 70).astype("uint8"); H, W = g.shape; out = []
    for x, y, w, h, n in cv2.connectedComponentsWithStats(m, connectivity=8)[2][1:]:
        if x > 1 and y > 1 and x + w < W - 1 and y + h < H - 1 and h >= 8 * z and w >= 3 * z and h < 0.9 * H and w < 0.6 * W and w < 12 * h and n > 0.12 * w * h:
            out.append([x / z, y / z, (x + w) / z, (y + h) / z])
    return out


def uncovered(im, bs):
    """Сколько букв осталось вне найденных строк."""
    return sum(not any(b[0] - 3 <= (l[0] + l[2]) / 2 <= b[2] + 3 and b[1] - 3 <= (l[1] + l[3]) / 2 <= b[3] + 3 for b in bs) for l in letters(im))


def _lines(im, info=None):
    """Строки выреза сверху вниз, внутри строки слева направо. Ничего не найдено — весь вырез. info["lost"] — букв вне строк."""
    bs = _find(im, DET_SIDE); lost = uncovered(im, bs)
    if not bs or lost >= 2:
        b2 = _find(im, 736); l2 = uncovered(im, b2)
        if b2 and (not bs or l2 < lost):
            bs, lost = b2, l2
    if info is not None:
        info["lost"] = lost
    rows = []
    for b in sorted(bs, key=lambda b: -(b[3] - b[1])):          # сначала высокие: звёздочки и индексы присоединяются к своей строке
        for r in rows:
            if min(b[3], r[0][3]) - max(b[1], r[0][1]) > 0.5 * (b[3] - b[1]):
                r.append(b); break
        else:
            rows.append([b])
    return [sorted(r) for r in sorted(rows, key=lambda r: r[0][1] + r[0][3])] or [[[0, 0, im.width, im.height]]]


def eslav_full(im, info=None):
    """Вырез -> (текст, уверенность по каждому знаку текста; у переноса строки и вставленного пробела она равна 1)."""
    im = im.convert("RGB"); text, conf = "", []
    for row in _lines(im, info):
        if text:
            text += "\n"; conf.append(1.0)
        first = True
        for b in row:
            if b[3] - b[1] <= 3 or b[2] - b[0] <= 3:
                continue
            t, c = eslav_line(im.crop((int(b[0]), int(b[1]), min(im.width, int(b[2]) + 1), min(im.height, int(b[3]) + 1))))
            if not first:
                text += " "; conf.append(1.0)
            text += t; conf += c; first = False
    return text, conf


def eslav(ims):
    from concurrent.futures import ThreadPoolExecutor
    _eslav_load()
    with ThreadPoolExecutor(3) as ex:
        return [t for t, _ in ex.map(eslav_full, ims)]


# ---------- PaddleOCR-VL ----------
def paddlevl_load(lora=None):
    key = ("paddlevl", lora)
    if key not in _m:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        d = _snap(PVL); cuda = torch.cuda.is_available()
        m = AutoModelForImageTextToText.from_pretrained(d, dtype=torch.bfloat16 if cuda else torch.float32)
        if lora:
            from peft import PeftModel
            m = PeftModel.from_pretrained(m, lora).merge_and_unload()
        _m[key] = (AutoProcessor.from_pretrained(d), m.to("cuda" if cuda else "cpu").eval())
    return _m[key]


TEX = {r"\\geq(?:slant)?|\\ge(?![a-z])": "≥", r"\\leq(?:slant)?|\\le(?![a-z])": "≤", r"\\pm": "±", r"\\times": "×", r"\\beta": "β", r"\\alpha": "α", r"\\(?:right|down|se)arrow": "->", r"\\%": "%", r"\\(?:text|mathrm|mathbf)": "", r"\\[()\[\]]|\$": ""}


def plain(t):
    """Запись формулой -> обычный текст: \\(\\geq 10\\%\\) -> ≥ 10%, P2Y_{12} -> P2Y12."""
    for a, b in TEX.items():
        t = re.sub(a, b, t)
    return re.sub(r"[\^_]\{([^{}]*)\}|[\^_](?=\w)", lambda m: m[1] or "", t).strip()


def room(im):
    """Предел длины ответа по площади выреза: больше знаков там не поместится, а зациклившаяся модель не пишет до конца."""
    return max(24, min(400, im.width * im.height // 110 + 16))


def _carry(raw, conf, text):
    """Уверенность по знакам raw -> по знакам text (после очистки формул)."""
    import difflib
    out = [1.0] * len(text)
    for tag, a, b, c, d in difflib.SequenceMatcher(None, raw, text, autojunk=False).get_opcodes():
        for k in range(c, d):
            out[k] = conf[a + k - c] if tag == "equal" else min(conf[a:b] or [1.0])
    return out


def paddlevl(ims, lora=None, batch=8, say=None, conf=None):
    """conf — пустой список: в него кладётся уверенность по каждому знаку каждого ответа."""
    import torch
    from transformers import LogitsProcessor

    class Sure(LogitsProcessor):                      # вероятность выбранного знака на каждом шаге
        def __init__(self): self.p = []
        def __call__(self, ids, z): self.p.append(z.float().softmax(-1).max(-1).values); return z
    if conf is not None:
        conf[:] = [[] for _ in ims]
    pr, m = paddlevl_load(lora); pr.tokenizer.padding_side = "left"
    order = sorted(range(len(ims)), key=lambda i: ims[i].width * ims[i].height); out = [""] * len(ims)
    for s in range(0, len(order), batch):
        ix = order[s:s + batch]
        msgs = [[{"role": "user", "content": [{"type": "image", "image": _up(ims[i].convert("RGB"), 96)}, {"type": "text", "text": "OCR:"}]}] for i in ix]
        x = pr.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", padding=True).to(m.device)
        sure = Sure()
        with torch.inference_mode():
            g = m.generate(**x, max_new_tokens=max(room(ims[i]) for i in ix), do_sample=False, logits_processor=[sure], use_cache=True)   # в настройках модели кэш выключен: без него в разы медленнее
        for i, t in zip(ix, pr.batch_decode(g[:, x["input_ids"].shape[1]:], skip_special_tokens=True)):
            out[i] = plain(t)
        if conf is not None:
            P = torch.stack(sure.p, 1).cpu(); T = g[:, x["input_ids"].shape[1]:].cpu(); eos = pr.tokenizer.eos_token_id
            for r, i in enumerate(ix):
                raw, c = "", []
                for k, tok in enumerate(T[r].tolist()):
                    if tok == eos:
                        break
                    new = pr.tokenizer.decode(T[r, :k + 1], skip_special_tokens=True)
                    if "\ufffd" in new[-1:]:                      # знак из нескольких частей ещё не собран
                        continue
                    c += [float(P[r, k])] * (len(new) - len(raw)); raw = new
                conf[i] = _carry(raw, c[:len(raw)], out[i])
        if say:
            say(s + len(ix), out)
    return out


# ---------- любая модель с картинками с Hugging Face, например vlm:Qwen/Qwen3.5-0.8B ----------
def vlm(ims, repo, prompt=PROMPT, batch=8, tokens=None):
    import torch
    if repo not in _m:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        d = _snap(repo); cuda = torch.cuda.is_available()
        _m[repo] = (AutoProcessor.from_pretrained(d), AutoModelForImageTextToText.from_pretrained(d, dtype=torch.bfloat16 if cuda else torch.float32).to("cuda" if cuda else "cpu").eval())
    pr, m = _m[repo]; pr.tokenizer.padding_side = "left"; order = sorted(range(len(ims)), key=lambda i: ims[i].width * ims[i].height); out = [""] * len(ims)
    for s in range(0, len(order), batch):
        ix = order[s:s + batch]
        msgs = [[{"role": "user", "content": [{"type": "image", "image": _up(ims[i].convert("RGB"), 96)}, {"type": "text", "text": prompt}]}] for i in ix]
        x = pr.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", padding=True, enable_thinking=False).to(m.device)
        with torch.inference_mode():
            g = m.generate(**x, max_new_tokens=tokens or max(room(ims[i]) for i in ix), do_sample=False, use_cache=True)
        for i, t in zip(ix, pr.batch_decode(g[:, x["input_ids"].shape[1]:], skip_special_tokens=True)):
            out[i] = re.sub(r"(?s)^.*</think>", "", t).strip()
    return out


# ---------- Ollama ----------
def ollama(ims, model, tokens=400):
    out = []
    for im in ims:
        b = io.BytesIO(); _up(im.convert("RGB"), 240).save(b, "PNG")
        body = {"model": model, "stream": False, "think": False, "options": {"temperature": 0, "num_ctx": 4096, "num_predict": tokens},
                "messages": [{"role": "user", "content": PROMPT, "images": [base64.b64encode(b.getvalue()).decode()]}]}
        r = urllib.request.Request(os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
        out.append(json.loads(urllib.request.urlopen(r, timeout=300).read())["message"]["content"].strip())
    return out


def _alone(key):
    """Оставить на видеокарте одну модель: вместе две в 4 ГБ не помещаются. Остальные ждут в обычной памяти."""
    import torch
    for k, v in _m.items():
        if isinstance(v, tuple) and hasattr(v[-1], "to") and torch.cuda.is_available():
            v[-1].to("cuda" if k == key else "cpu")
    torch.cuda.is_available() and torch.cuda.empty_cache()


def fit(ims, texts, repo="Qwen/Qwen3.5-0.8B", batch=8):
    """Насколько готовый текст подходит к картинке: модель не читает сама, а оценивает вероятность каждого кусочка ответа; берём самый сомнительный (0..1)."""
    import torch
    if repo not in _m:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        d = _snap(repo); cuda = torch.cuda.is_available(); _alone(repo)
        _m[repo] = (AutoProcessor.from_pretrained(d), AutoModelForImageTextToText.from_pretrained(d, dtype=torch.bfloat16 if cuda else torch.float32).to("cuda" if cuda else "cpu").eval())
    _alone(repo); pr, m = _m[repo]; tk = pr.tokenizer; tk.padding_side = "left"; out = [0.0] * len(ims)
    order = sorted((i for i in range(len(ims)) if texts[i].strip()), key=lambda i: ims[i].width * ims[i].height + 99 * len(texts[i]))
    for s in range(0, len(order), batch):
        ix = order[s:s + batch]; pic = [_up(ims[i].convert("RGB"), 96) for i in ix]
        P = [pr.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": PROMPT}]}], add_generation_prompt=True, tokenize=False, enable_thinking=False) for im in pic]
        n = [len(tk(texts[i], add_special_tokens=False)["input_ids"]) for i in ix]
        x = pr(text=[p + texts[i] for p, i in zip(P, ix)], images=pic, return_tensors="pt", padding=True).to(m.device); L = x["input_ids"].shape[1]
        keep = torch.zeros_like(x["input_ids"], dtype=torch.bool)
        for r, k in enumerate(n):
            keep[r, L - k - 1:L - 1] = True
        with torch.inference_mode():
            q = m.lm_head(m.model(**x, use_cache=False).last_hidden_state[keep]).float().softmax(-1)
        y = torch.cat([x["input_ids"][r, L - k:] for r, k in enumerate(n)])
        for i, v in zip(ix, q[torch.arange(len(y)), y].split(n)):
            out[i] = float(v.min())
    return out


AGREE = 0.1                                   # с этой вероятности считаем, что третья модель согласна; порог выбран на data/reading/gold.json
HARD = ("нечитаемый знак", "не прочитан", "числа прочитаны по-разному", "число или знак")          # такие пометки третья модель не снимает


def settle(res, p):
    """Третья модель согласна с текстом — пометка снимается, кроме серьёзных (HARD)."""
    if p < AGREE:
        return {**res, "agree": round(p, 3)}
    return {**res, "agree": round(p, 3), "doubts": [d for d in res["doubts"] if any(h in d["why"] for h in HARD)]}


def read_checked(ims, main="paddlevl", second="eslav", judge="Qwen/Qwen3.5-0.8B"):
    """Чтение с проверкой: главная модель читает, вторая перечитывает, слова сверяются с книгами (text_repair),
    а отмеченные блоки оценивает третья (judge, пусто — без неё): если текст подходит к картинке, лишняя пометка снимается.
    -> [{text, fixes, doubts, second, agree}]; непустой doubts — блок нужно проверить глазами."""
    import text_repair
    if not ims:
        return []
    key = ("paddlevl", main[9:] or None); paddlevl_load(key[1]); _alone(key); conf = []
    A = paddlevl(ims, key[1], conf=conf); B = read(second, ims) if second else [None] * len(ims)
    R = [{**text_repair.repair(a, c, b), "second": b} for a, b, c in zip(A, B, conf)]; ask = [i for i, r in enumerate(R) if r["doubts"]] if judge else []
    if ask:
        for i, p in zip(ask, fit([ims[i] for i in ask], [R[i]["text"] for i in ask], judge)):
            R[i] = settle(R[i], p)
    return R


def read(name, ims):
    if name == "eslav":
        return eslav(ims)
    if name.startswith("paddlevl"):
        return paddlevl(ims, name[9:] or None)
    if name.startswith("vlm:"):
        return vlm(ims, name[4:])
    if name.startswith("ollama:"):
        return ollama(ims, name[7:])
    raise ValueError(f"неизвестный способ чтения: {name}")
