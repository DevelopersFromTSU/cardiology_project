"""OCR картинок на CPU: RapidOCR (детектор строк PP-OCRv4 из пакета) + распознавание кириллицы PP-OCRv5 eslav.

Модель: models/ocr/eslav/ (inference.onnx и inference.yml из PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx на Hugging Face);
словарь dict.txt делается из inference.yml при первом запуске. Картинка увеличивается в 2 раза: так мелкие числа в таблицах
и матрицах читаются заметно лучше (на 85 картинках РКО числа 0,41 -> 0,88 у таблиц).

    lines(img) -> [{"box": [x0, y0, x1, y1], "text": "...", "score": 0.97}]   координаты исходной картинки
"""
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/ocr/eslav"
SCALE = 2
TWINS = str.maketrans("ACEHKMOPTXaceopxyBb", "АСЕНКМОРТХасеорхуВЬ")
CYR = re.compile(r"[А-Яа-яЁё]")


@lru_cache(1)
def engine():
    from rapidocr_onnxruntime import RapidOCR
    onnx, keys = MODEL / "inference.onnx", MODEL / "dict.txt"
    if not onnx.exists():
        raise FileNotFoundError(f"нет модели распознавания кириллицы {onnx}: скачайте inference.onnx и inference.yml "
                                "из https://huggingface.co/PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx в эту папку")
    if not keys.exists():
        import yaml
        chars = yaml.safe_load((MODEL / "inference.yml").read_text(encoding="utf-8"))["PostProcess"]["character_dict"]
        keys.write_text("\n".join(map(str, chars)) + "\n", encoding="utf-8")
    return RapidOCR(rec_model_path=str(onnx), rec_keys_path=str(keys))


LAT_ONLY = re.compile(r"[A-Za-z]")
TWIN_L = set("ACEHKMOPTXaceopxyBb")
TO_LAT = str.maketrans("АСЕНКМОРТХасеорхуВЬгпи", "ACEHKMOPTXaceopxyBbrnu")
CYR_TWIN = set("АСЕНКМОРТХасеорхуВЬгпи")
SMALL = str.maketrans("ТНМКВ", "тнмкв")      # строчные т, н, м, к, в в этих шрифтах похожи на маленькие заглавные
MISREAD = {"Her": "Нет", "HeT": "Нет", "Hет": "Нет", "Нeт": "Нет"}      # «Нет» антиквой: т читается как r
EOK = re.compile(r"\b[EЕ][OО][KК]\s?(I{1,3}[ab]?)\s?([ABCАВС])\b")


def fix_twins(text, russian=True):
    """Латинские буквы-двойники в русских словах -> кириллица («EOK» -> «ЕОК», «HeT» -> «Нет»).
    Слово со смесью алфавитов приводится к алфавиту большинства букв; слово из одних двойников — к кириллице, если текст
    картинки русский (russian). Классы рекомендаций «Ila», «lla» -> «IIa»."""
    out = []
    for w in text.split(" "):
        lat_l, cyr_l = LAT_ONLY.findall(w), CYR.findall(w)
        lat_twin = bool(lat_l) and all(ch in TWIN_L for ch in lat_l)
        cyr_twin = bool(cyr_l) and all(ch in CYR_TWIN for ch in cyr_l)
        if lat_l and cyr_l:
            if lat_twin and not cyr_twin:
                w = w.translate(TWINS)
            elif cyr_twin and not lat_twin:
                w = w.translate(TO_LAT)
            else:
                w = w.translate(TWINS) if len(cyr_l) >= len(lat_l) else w.translate(TO_LAT)
        elif lat_twin and russian and len(w) >= 2:
            w = w.translate(TWINS)
        parts = w.split("-")                             # по частям через дефис: «АВ-блокада» не трогаем
        for i, p in enumerate(parts):
            if CYR.search(p) and len(p) > 2 and p[1:].translate(SMALL) != p[1:] and any(ch.islower() for ch in p[1:]):
                parts[i] = p[0] + p[1:].translate(SMALL)  # «НеТ» -> «Нет», но «ЕОК», «ЭКГ» остаются
        w = "-".join(parts)
        w = re.sub(r"^[Il1]{2}([ab])$", r"II\1", w)
        w = re.sub(r"^[Il1]{1,3}([ab]?)([ABC])$", lambda m: "I" * len(m.group(0)[:-1 - len(m.group(1))]) + m.group(1) + " " + m.group(2), w)   # «llaC» -> «IIa C»
        w = MISREAD.get(w, w)
        w = re.sub(r"^[HН][eе][tTтТr]([.,:;)]?)$", r"Нет\1", w)              # «Het», «HeT», «Her» -> «Нет»
        out.append(w)
    return EOK.sub(lambda m: f"ЕОК {m.group(1)} {m.group(2).translate(TO_LAT)}", " ".join(out))


SIGNS = [
    # «≥» OCR читает как «2»: давление «2140/90» и «рСКФ 230» не бывают, это «≥140/90» и «≥30»
    (re.compile(r"(?<![\d.,/])2(1\d\d\s?/\s?\d{2,3})"), r"≥\1"),
    (re.compile(r"(СКФ\D{0,3}?)2([1-9]\d)(?!\d)"), r"\1≥\2"),
    # верхний индекс теряется: «х109/л» — это «×10⁹/л» (тромбоциты, лейкоциты)
    (re.compile(r"[хx×]\s?10([69])\s?/\s?л"), lambda m: "×10" + "⁶⁹"[m.group(1) == "9"] + "/л"),
]


def fix_signs(text):
    """Знаки, которые OCR читает цифрами, — только там, где прочитанное число невозможно по смыслу."""
    for rx, rep in SIGNS:
        text = rx.sub(rep, text)
    return text


def lines(img, cls=True):
    """img: PIL.Image или путь -> строки текста с рамками в координатах исходной картинки."""
    from PIL import Image
    im = Image.open(img) if isinstance(img, (str, Path)) else img
    im = im.convert("RGB")
    big = im.resize((im.width * SCALE, im.height * SCALE), Image.LANCZOS)
    res, _ = engine()(np.array(big)[:, :, ::-1], use_cls=cls)     # cls=False: не переворачивать строки («611-001»)
    res = res or []
    russian = sum(len(CYR.findall(r[1])) for r in res) > sum(len(LAT_ONLY.findall(r[1])) for r in res)
    out = []
    for quad, text, score in res:
        xs, ys = [p[0] for p in quad], [p[1] for p in quad]
        out.append({"box": [round(min(xs) / SCALE), round(min(ys) / SCALE), round(max(xs) / SCALE), round(max(ys) / SCALE)],
                    "text": fix_signs(fix_twins(text.strip(), russian)), "score": round(float(score), 3)})
    return out
