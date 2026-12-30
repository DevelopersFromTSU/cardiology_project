"""Обучающие вырезы для чтения: картинка + точный текст, без разметки руками.
  pdf    вырезы из самих книг: текст берётся из текстового слоя PDF, картинка — та же область страницы в плохом качестве;
  synth  фразы из книг и типичные надписи схем (класс рекомендаций, дозы, пороги), нарисованные в стиле наших рисунков.
  weak   слабые места первого круга: стрелки, цифры шрифтом шкал SCORE2, слова по слогам в кружках, мелкий размытый Times.
Портится так же, как у нас: мелкий размер, сжатие JPEG, цветной фон, рамки и концы стрелок по краям.
Тексты проверочного набора data/reading/gold.json в обучение не попадают.
    python scripts/reading/make_train.py --n 4000"""
import argparse, io, json, random, re, sys, textwrap
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/pipeline"), str(ROOT / "scripts/eval")]
OUT = ROOT / "work/reading/train"
FONTS = [f for f in ("arial.ttf", "arialbd.ttf", "times.ttf", "timesbd.ttf", "timesi.ttf", "calibri.ttf", "calibrib.ttf", "tahoma.ttf", "verdana.ttf", "segoeui.ttf", "trebuc.ttf", "cambriab.ttf", "corbel.ttf", "arialn.ttf") if (Path("C:/Windows/Fonts") / f).exists()]
FILL = [("white", "black")] * 5 + [((219, 229, 241), (54, 95, 145))] * 2 + [((170, 255, 170), "black"), ((255, 200, 203), "black"), ((230, 246, 254), "black"), ((0, 32, 128), "white"), ((192, 0, 0), "white"),
        ((255, 255, 0), "black"), ((250, 213, 165), "black"), ((34, 177, 76), "white"), ((0, 174, 239), "black"), ((242, 242, 242), "black"), ((204, 204, 255), "black"), ((120, 200, 150), (30, 60, 40))]
DRUG = "амиодарон верапамил прокаинамид пропафенон ивабрадин эсмолол соталол флекаинид бисопролол метопролол спиронолактон хлорталидон торасемид фенофибрат эзетимиб ранолазин никорандил триметазидин апиксабан ривароксабан дабигатран эдоксабан варфарин периндоприл валсартан амлодипин лаппаконитина гидробромид".split()
KNOW = "АКС АКТ АСК БАБ БРА ЖЭС ИКД ИМпST ОКСпST ОКСбпST ОКС КАГ ЛНП ЛВП ЛЖ МНО НЖТ ОАК ПОАК ОНМК СКФ ТЛТ ТП ФВ ФП ХБП ХСН ЧКВ ЧСС ЭКГ ЭКС ЭИТ ДАТ АВУРТ АВРТ".split()


def template(r):
    n = lambda a, b: r.randint(a, b)
    unit = r.choice(["мг", "мкг", "мг/сут", "мг/кг", "ммоль/л", "мл/мин/1,73м2", "пг/мл", "нг/мл", "нг/л", "мг/дл", "мкмоль/л", "уд/мин", "мм рт.ст.", "мм рт. ст.", "мс", "см/с", "г/л", "МЕ/кг"])
    sign = r.choice(["<", ">", "≤", "≥", "≥", "≤"])
    cls = r.choice(["I", "IIa", "IIb", "III"]); lv = r.choice("ABC"); star = r.choice(["", "*", "**", "**", "***"])
    return r.choice([
        lambda: f"{r.choice(['В/в ', '', '#', 'В/в #'])}{r.choice(DRUG)}{star}\nЕОК {cls} {lv}", lambda: f"{r.choice(DRUG).capitalize()}{star}\n(Класс {cls.upper()})",
        lambda: f"{sign}{r.choice([' ', ''])}{n(1, 200)} {unit}", lambda: f"{n(1, 12)}-{n(13, 95)} {unit}", lambda: f"{sign}{n(1, 99)}%", lambda: f"{n(2, 9)}.{n(0, 9)} - {sign}{n(10, 20)}%",
        lambda: f"АД: {sign} {n(11, 18) * 10}/{n(6, 11) * 10} мм рт.ст.", lambda: f"{r.choice(KNOW)} {sign}{n(20, 80)}%", lambda: f"{r.choice(KNOW)} + {r.choice(KNOW)}", lambda: f"{r.choice(KNOW)}/{r.choice(KNOW)}{star}",
        lambda: f"{n(1, 9)},{n(0, 9)} < {r.choice(['ТГ', 'ХС ЛНП', 'МНО'])} < {n(3, 9)},{n(0, 9)}\nммоль/л", lambda: r.choice(["Да", "Нет", "ДА", "НЕТ", "да", "нет", "ДА*", "или", "ИЛИ", "Нет эффекта", "При неэффективности"]),
        lambda: f"{r.choice(['Шаг', 'ШАГ', 'Стадия', 'Визит', 'Этап'])} {n(1, 5)}", lambda: "\n".join(" ".join(str(n(1, 60)) for _ in range(4)) for _ in range(n(1, 4))), lambda: f"{n(3, 9)}.0-{n(3, 9)}.9", lambda: r.choice(["I", "II", "III", "IV", "V", "AAI", "VVI", "DDD", "VDD"]),
        lambda: f"NT-proBNP {sign} {n(100, 900)} пг/мл", lambda: f"BNP {sign}{n(20, 90)} пг/мл или\nNT-proBNP {sign}{n(100, 400)} пг/мл", lambda: f"CHA2DS2-VASc {sign} {n(1, 3)}", lambda: f"через {n(1, 6)}-{n(7, 14)} {r.choice(['дней', 'суток', 'недель', 'мес.'])}"])()


def spoil(im, r, small):
    """Уменьшение до small точек на строку, размытие, JPEG."""
    k = small; im = im.resize((max(8, round(im.width * k)), max(8, round(im.height * k))), r.choice([Image.BILINEAR, Image.BICUBIC, Image.LANCZOS]))
    if r.random() < 0.25:
        im = im.filter(ImageFilter.GaussianBlur(r.uniform(0.2, 0.7)))
    if r.random() < 0.75:
        b = io.BytesIO(); im.save(b, "JPEG", quality=r.randint(18, 85)); im = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    return im


def weak(book, r):
    """Надпись и как её рисовать: (текст, шрифты, цвета, точек на строку)."""
    n = r.randint; k = r.random(); GILL = [f for f in ("GIL_____.TTF", "GILB____.TTF") if (Path("C:/Windows/Fonts") / f).exists()] or ["trebuc.ttf"]
    s = r.randrange(len(book) - 3000); ws = re.findall(r"\b[А-Яа-яЁё]{4,16}\b", book[s:s + 3000]) or ["риск"]
    if k < 0.25:
        a = r.choice("↑↓"); w = r.choice([r.choice(KNOW), r.choice(["АД", "САД", "ДАД", "СНС", "ОПСС", "ОЦК", "СВ", "Na+", "риска", "активности"]), " ".join(ws[:n(1, 3)]).lower()])
        t = r.choice([f"{a} {w}", f"{a}{w}", f"{w} {a}"]); t = t if r.random() < 0.7 else t + "\n" + f"{r.choice('↑↓')} {ws[-1].lower()}"
        return t, ["arial.ttf", "arialbd.ttf", "times.ttf", "segoeui.ttf"], FILL, (9, 24)
    if k < 0.55:
        a = n(3, 17) * 10; t = r.choice([lambda: f"{a}-{a + 19}", lambda: f"{n(100, 180)}-{n(100, 199)}", lambda: f"{(b := n(8, 17) * 5)}-{b + 4}", lambda: f"{n(3, 7)}.0-{n(3, 7)}.9", lambda: f"{n(1, 11)}{n(0, 9)}{n(0, 9)}",
            lambda: "\n".join(" ".join(str(n(1, 60)) for _ in range(n(3, 5))) for _ in range(n(1, 4))), lambda: f"{n(10, 19)}{n(0, 9)}/{n(6, 11)}{n(0, 9)}", lambda: f"≥{n(1, 19)}{n(0, 9)}", lambda: f"<{n(1, 19)}{n(0, 9)}"])()
        return t, GILL * 3 + ["calibri.ttf", "trebuc.ttf", "times.ttf", "arial.ttf"], FILL + [((166, 60, 60), "white"), ((230, 120, 40), "white"), ((90, 160, 80), "white")], (11, 26)
    if k < 0.8:
        c = n(4, 6); t = "\n".join(w[i:i + c] for w in r.sample(ws, min(len(ws), n(1, 2))) for i in range(0, len(w), c)); t = t[0].upper() + t[1:]
        return t, ["arial.ttf", "arialbd.ttf", "calibri.ttf", "segoeui.ttf"], [((34, 177, 76), "white"), ((255, 0, 0), "white"), ((255, 255, 0), "black"), ((0, 174, 239), "black"), ((237, 125, 49), "white")], (10, 16)
    t = r.choice([lambda: r.choice(["или", "ИЛИ", "и", "И", "да", "нет", "Да", "Нет", "ДА", "НЕТ", "мг/дл", "ммоль/л", "мг/сут", "мкг/мин", "мл/мин", "нг/л", "уд/мин", "мм рт.ст."]), lambda: f"{r.choice(['Высокая', 'Низкая', 'Нормальная'])} {r.choice(['ЧСС', 'ФВ', 'СКФ'])}\n({r.choice(['>', '<', '≥'])}{n(30, 120)} {r.choice(['уд/мин', '%', 'мл/мин'])})",
        lambda: f"{r.choice(['Добавить', 'Заменить на', 'Рассмотреть', 'Назначить'])}\n{r.choice(DRUG)}\nили {r.choice(DRUG)}", lambda: f"{r.choice(DRUG)}, {r.choice(DRUG)}"])()
    return t, ["times.ttf", "timesbd.ttf", "timesbd.ttf"], [("white", "black")], (9, 14)


def draw(text, r, fonts=FONTS, fill=FILL, size=(7, 24)):
    bg, fg = r.choice(fill); f = ImageFont.truetype("C:/Windows/Fonts/" + r.choice(fonts), 40); t = text
    if "\n" not in t and len(t) > 14:
        t = "\n".join(textwrap.wrap(t, r.choice([14, 20, 28, 40, 60]), break_long_words=False, break_on_hyphens=False))
    if fonts is FONTS and r.random() < 0.12 and "\n" in t:
        t = "\n".join(("• " if r.random() < 0.7 else "- ") + x for x in t.split("\n"))
    d = ImageDraw.Draw(Image.new("RGB", (8, 8))); sp = r.randint(2, 16); al = r.choice(["center", "center", "left", "right"]); x0, y0, x1, y1 = d.multiline_textbbox((0, 0), t, font=f, spacing=sp, align=al)
    pad = [r.randint(6, 40) for _ in range(4)]; W, H = int(x1 - x0) + pad[0] + pad[2], int(y1 - y0) + pad[1] + pad[3]
    im = Image.new("RGB", (W, H), bg); d = ImageDraw.Draw(im); d.multiline_text((pad[0] - x0, pad[1] - y0), t, font=f, fill=fg, spacing=sp, align=al)
    if r.random() < 0.3:                              # рамка блока или её часть
        c = r.choice(["black", (54, 95, 145), (200, 0, 0), "gray"]); w = r.randint(2, 6)
        for s in r.sample([(0, 0, W, 0), (0, H - w, W, H - w), (0, 0, 0, H), (W - w, 0, W - w, H)], r.randint(1, 4)):
            d.line(s, fill=c, width=w)
    if r.random() < 0.1:                              # хвост стрелки у края
        x = r.randint(5, W - 5); d.line((x, H - 6, x, H), fill="black", width=5)
    return spoil(im, r, r.uniform(*size) / 40), t


def words(book, r, a=2, b=16):
    s = r.randrange(len(book) - 400); t = re.sub(r"\s+", " ", book[s:s + 400]).split(" ")[1:-1]; k = r.randint(a, b)
    t = " ".join(t[:k]).strip(" ,;")
    return t if re.search(r"[А-Яа-я]{3}", t) and not re.search(r"[^\w\s.,;:()/%+\-–—<>≤≥±«»*#°\"']", t) and len(t) < 240 else None


def job(a):
    kind, seed, n, start = a; import fitz; from eval_read import norm; r = random.Random(seed); out = []
    gold = [norm(g["text"]).lower() for f in (ROOT / "data/reading").glob("gold*.json") for g in json.loads(f.read_text(encoding="utf-8"))]
    ban = {g for g in gold if len(g) > 12}; short = {g for g in gold if 5 < len(g) <= 12}
    books = json.loads((ROOT / "work/reading/books_text.json").read_text(encoding="utf-8")); names = list(books); docs = {}
    while len(out) < n:
        if kind == "synth":
            t = template(r) if r.random() < 0.45 else words(books[r.choice(names)], r)
            if not t:
                continue
            if r.random() < 0.06:
                t = t.upper()
            im, t = draw(t, r)
        elif kind == "weak":
            t, *how = weak(books[r.choice(names)], r); im, t = draw(t, r, *how)
            if norm(t).lower() in short:                # короткие надписи проверочных наборов целиком не показываем
                continue
        else:
            b = r.choice(names)
            if b not in docs:
                docs[b] = fitz.open(next((ROOT.parent / "pipeline/data").rglob(b + "*.pdf")))
            pg = docs[b][r.randrange(5, len(docs[b]))]; bl = [x for x in pg.get_text("blocks") if x[6] == 0 and 3 < len(x[4].strip()) < 400]
            if not bl:
                continue
            x = r.choice(bl); ls = [l.strip() for l in x[4].strip().split("\n") if l.strip()]; t = "\n".join(ls)
            if not re.search(r"\w", t) or re.search(r"[\ue000-\uf8ff�]", t) or len(ls) > 9:
                continue
            m = r.randint(1, 5); px = pg.get_pixmap(dpi=300, clip=fitz.Rect(x[0] - m, x[1] - m, x[2] + m, x[3] + m)); im = spoil(Image.frombytes("RGB", (px.width, px.height), px.samples), r, r.uniform(70, 170) / 300)
        if any(g in norm(t).lower() for g in ban) or min(im.size) < 8:
            continue
        f = f"{kind}_{start + len(out):05d}.png"; im.save(OUT / f); out.append({"file": f, "text": t, "source": kind})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=4000); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--weak", type=int, default=0, help="второй круг: столько вырезов на слабые места + столько же прежних, в train2.jsonl"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); W = 4
    if a.weak:                                          # первые 64 прежних выреза остаются отложенными: ошибка сравнима с первым кругом
        old = [json.loads(l) for l in (OUT / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        with ProcessPoolExecutor(W) as ex:
            R = [x for part in ex.map(job, [("weak", 900 + i, a.weak // W, i * 25000) for i in range(W)]) for x in part]
        R += random.Random(2).sample(old[64:], min(a.weak, len(old) - 64)); random.Random(0).shuffle(R)
        (OUT / "train2.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in old[:64] + R), encoding="utf-8"); print(len(R), "вырезов, train2.jsonl"); sys.exit()
    q = a.n // (2 * W); jobs = []
    for i in range(W):
        jobs += [("synth", a.seed * 100 + i, q + q // 2, i * 100000 // W), ("pdf", a.seed * 100 + 50 + i, q - q // 2, i * 100000 // W)]
    with ProcessPoolExecutor(W) as ex:
        R = [x for part in ex.map(job, jobs) for x in part]
    random.Random(0).shuffle(R); (OUT / "train.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in R), encoding="utf-8"); print(len(R), "вырезов в", OUT)
