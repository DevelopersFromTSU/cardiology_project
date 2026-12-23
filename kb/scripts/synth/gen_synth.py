"""Генератор синтетических блок-схем с точной разметкой по тексту.
Рамка каждого текста = bbox реальных чернил (рендерится в маску), класс один: block.
Запуск: python gen_synth.py <папка_вывода> <сколько> [seed]"""
import sys, json, random, subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

TXT = (30, 30, 30)
PROC = ["Назначить бета-блокатор", "Оценить риск по шкале SCORE2", "Выполнить ЭКГ в 12 отведениях",
        "Определить уровень тропонина", "Провести эхокардиографию", "Назначить антикоагулянтную терапию",
        "Скорректировать дозу диуретиков", "Направить на коронарную ангиографию",
        "Рекомендовать изменение образа жизни", "Контроль АД и ЧСС через 2 недели", "Начать терапию статинами",
        "Оценить функцию почек (СКФ)", "Госпитализация в БИТ", "Продолжить наблюдение",
        "Пересмотреть схему лечения", "Предложить сопутствующие или акционные работы",
        "Убедить клиента приобрести зап. части фирмы", "Объявить точную цену работ"]
DEC = ["ЧСС > 60 уд/мин?", "САД < 90 мм рт. ст.?", "Целевое АД достигнуто?", "ФВ ЛЖ < 40%?", "Есть признаки застоя?",
       "Подъем сегмента ST на ЭКГ?", "Повышен уровень тропонина?", "Противопоказания к антикоагулянтам?",
       "Достигнут целевой уровень ХС ЛНП?", "Заявленные симптомы требуют госпитализации пациента?",
       "Пациент высокого риска?", "Клиента убедили?", "Цена и сроки устраивают?"]
LSHORT = ["Да", "Нет", "Да", "Нет", "ДА", "НЕТ"]
LLONG = ["Пациент высокого риска", "При неэффективности терапии", "Целевой уровень не достигнут",
         "Противопоказания отсутствуют", "ФВ ЛЖ сохранена", "Результаты обследования получены",
         "Состояние пациента стабильное", "Зап. части клиента", "Клиента не убедили приобрести зап. части фирмы",
         "Цена и сроки устраивают", "Данные по проценке"]
START = ["Пациент с подозрением на ОКС", "Названа цена", "Жалобы на одышку и отеки", "Первичный осмотр пациента"]
END = ["Конец", "Наблюдение амбулаторно", "Лечение завершено", "Данные по проценке получены"]
VISIO_FILLS = [(146, 208, 80), (146, 208, 80), (255, 255, 0), (255, 255, 255), (155, 194, 230), (255, 192, 0), (169, 208, 142), (221, 235, 247)]
FILLS = [(146, 208, 80), (255, 255, 255), (255, 242, 153), (189, 215, 238), (255, 217, 102), (226, 239, 218),
         (248, 203, 173), (230, 230, 230)]


def find_fonts():
    out = []
    for n in ["Liberation Sans", "Arimo", "FreeSans", "DejaVu Sans", "Carlito", "Fira Sans", "Liberation Serif"]:
        try:
            p = subprocess.run(["fc-match", "-f", "%{file}", n], capture_output=True, text=True).stdout
            if p and p not in out:
                out.append(p)
        except Exception:
            pass
    return out


FONTS = find_fonts()


def wrap(txt, font, maxw):
    words, lines, cur = txt.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if font.getlength(t) <= maxw or not cur:
            cur = t
        else:
            lines.append(cur); cur = w
    lines.append(cur)
    return "\n".join(lines)


class Gen:
    def __init__(self, rnd):
        self.r = rnd
        self.fs = rnd.randint(22, 34)
        self.fpath = rnd.choice(FONTS[:3] if rnd.random() < 0.7 else FONTS)
        self.font = ImageFont.truetype(self.fpath, self.fs)
        self.sp = int(self.fs * 0.2)
        self.items = []   # draw ops
        self.texts = []   # (cx,cy,txt,cls)
        self.lw = rnd.choice([2, 3, 3, 4])
        self.arrow_col = rnd.choice([(40, 40, 40), (0, 0, 0), (90, 90, 90)])
        self.visio = rnd.random() < 0.6
        self.shadow = self.visio and rnd.random() < 0.5
        self.fills = FILLS
        self.oline = (30, 30, 30)
        if self.visio:
            self.fills = VISIO_FILLS
            self.oline = rnd.choice([(0, 0, 0), (0, 0, 0), (84, 130, 53), (47, 85, 151), (31, 56, 100)])
            self.lw = rnd.choice([2, 2, 3])
            self.arrow_col = (0, 0, 0)
            self.fpath = FONTS[0]
            self.font = ImageFont.truetype(self.fpath, self.fs)

    def tsize(self, txt):
        d = ImageDraw.Draw(Image.new("L", (10, 10)))
        b = d.multiline_textbbox((0, 0), txt, font=self.font, spacing=self.sp, align="center")
        return b[2] - b[0], b[3] - b[1]

    def shape_fit(self, n, w, h, ovp):
        """размер фигуры относительно текста: норма / впритык / текст вылезает за контур"""
        r = self.r
        ell = n["kind"] == "ell"
        if r.random() < ovp:
            k = r.uniform(0.82, 0.97)
            if ell:
                n["w"], n["h"] = w * r.uniform(0.95, 1.12), h * r.uniform(1.0, 1.2)
            else:
                n["w"], n["h"] = w * k, h * r.uniform(0.85, 1.0) + 6
            n["over"] = True
        elif ell:
            n["w"], n["h"] = w * 1.45 + 30, h * 1.6 + 22
        elif r.random() < 0.25:
            n["w"], n["h"] = w + 8, h + 8

    def run(self):
        r = self.r
        mid = 0
        y = 0
        nodes = []  # dicts
        arrows = []
        labels = []  # dict(kind, ...)
        # старт
        if r.random() < 0.5:
            t = wrap(r.choice(START), self.font, r.randint(200, 320)); w, h = self.tsize(t)
            cur = dict(kind="text", cx=0, w=w + 20, h=h + 14, txt=t)
        else:
            t = wrap(r.choice(START), self.font, r.randint(200, 320)); w, h = self.tsize(t)
            cur = dict(kind="term", cx=0, w=w + 50, h=h + 28, txt=t, fill=r.choice(self.fills))
        cur["cy"] = None
        rows = [[cur]]
        steps = r.randint(3, 5)
        ovp = r.choice([0.0, 0.25, 0.5, 0.75])
        used = set()
        def pick(pool):
            c = [x for x in pool if x not in used] or pool
            v = r.choice(c); used.add(v); return v
        pending_label = None
        for i in range(steps):
            kind = r.choice(["proc", "dec", "dec", "proc", "ell"])
            maxw = r.randint(180, 300)
            if kind in ("proc", "ell"):
                t = wrap(pick(PROC), self.font, maxw); w, h = self.tsize(t)
                n = dict(kind=kind, cx=0, w=w + 36, h=h + 28, txt=t, fill=r.choice(self.fills),
                         round=r.random() < 0.5)
                self.shape_fit(n, w, h, ovp)
            else:
                t = wrap(pick(DEC), self.font, maxw * 0.8); w, h = self.tsize(t)
                if r.random() < max(0.15, ovp):   # текст вылезает за ромб
                    dw, dh = w * 1.12 + 20, h * 1.3 + 14
                else:
                    dw, dh = w * 1.8 + 30, h * 1.9 + 24
                n = dict(kind="dec", cx=0, w=dw, h=dh, txt=t, fill=r.choice([(255, 255, 255), (255, 242, 153)]),
                         edge=(192, 0, 0) if self.visio and r.random() < 0.8 else r.choice([(192, 0, 0), (40, 40, 40)]), tw=w, th=h)
            # подпись на стрелке из предыдущего
            lab = None
            prev = rows[-1][0]
            if prev["kind"] == "dec":
                lt = r.choice(LSHORT) if r.random() < 0.45 else r.choice(LLONG)
            elif r.random() < 0.3:
                lt = r.choice(LLONG)
            else:
                lt = None
            if lt:
                lt = wrap(lt, self.font, r.randint(110, 190)); lw_, lh_ = self.tsize(lt)
                lab = dict(txt=lt, w=lw_, h=lh_, side=r.choice(["r", "l", "c"]))
            rows.append([n])
            n["in_label"] = lab
            # боковой узел от ромба
            if n["kind"] == "dec" and i < steps - 1 or (n["kind"] == "dec" and r.random() < 0.7):
                st = wrap(pick(PROC + END), self.font, r.randint(150, 240)); sw, sh = self.tsize(st)
                side = dict(kind=r.choice(["proc", "proc", "term", "ell"]), cx=0, w=sw + 36, h=sh + 28, txt=st,
                            fill=r.choice(self.fills), round=r.random() < 0.5)
                self.shape_fit(side, sw, sh, ovp)
                lt2 = r.choice(LSHORT) if r.random() < 0.5 else r.choice(LLONG)
                lt2 = wrap(lt2, self.font, r.randint(90, 150)); a, b = self.tsize(lt2)
                side["lab"] = dict(txt=lt2, w=a, h=b)
                n["side"] = side
        # конец
        et = wrap(r.choice(END), self.font, 260); w, h = self.tsize(et)
        fin = dict(kind="term", cx=0, w=w + 50, h=h + 28, txt=et, fill=r.choice(self.fills), in_label=None)
        rows.append([fin])

        # раскладка по y
        y = 30
        for idx, row in enumerate(rows):
            n = row[0]
            hh = max(n["h"], n["side"]["h"] if "side" in n else 0)
            lab = n.get("in_label")
            gap = r.randint(40, 70)
            if idx > 0 and lab:
                gap = max(gap, lab["h"] + 30 if lab["side"] != "c" else lab["h"] + 70)
            if idx > 0:
                y += gap
            n["cy"] = y + hh / 2
            y += hh
        # рисование
        W = 2600
        cx0 = W / 2
        # границы
        maxr = 0; minl = 0
        for row in rows:
            n = row[0]
            n["x"] = cx0
            if "side" in n:
                s = n["side"]; lw_ = s["lab"]["w"]
                dist = max(r.randint(70, 150), lw_ + 26)
                s["x"] = cx0 + n["w"] / 2 + dist + s["w"] / 2
                s["dist"] = dist; s["cy"] = n["cy"]
        H = int(y + 60)
        img = Image.new("RGB", (W, H), (255, 255, 255) if r.random() < 0.9 else (250, 250, 247))
        d = ImageDraw.Draw(img)
        bg = img.getpixel((1, 1))
        for idx, row in enumerate(rows):
            n = row[0]
            # стрелка вниз от предыдущего
            if idx > 0:
                p = rows[idx - 1][0]
                y1, y2 = p["cy"] + p["h"] / 2, n["cy"] - n["h"] / 2
                self.arrow(d, (cx0, y1), (cx0, y2))
                lab = n.get("in_label")
                if lab:
                    ym = (y1 + y2) / 2
                    if lab["side"] == "r":
                        self.add_text(d, cx0 + 14 + lab["w"] / 2, ym, lab["txt"], "block")
                    elif lab["side"] == "l":
                        self.add_text(d, cx0 - 14 - lab["w"] / 2, ym, lab["txt"], "block")
                    else:
                        d.rectangle([cx0 - lab["w"] / 2 - 8, ym - lab["h"] / 2 - 6, cx0 + lab["w"] / 2 + 8,
                                     ym + lab["h"] / 2 + 6], fill=bg)
                        self.add_text(d, cx0, ym, lab["txt"], "block")
            self.shape(d, n, cx0, n["cy"])
            if "side" in n:
                s = n["side"]
                xa = cx0 + n["w"] / 2; xb = s["x"] - s["w"] / 2
                self.arrow(d, (xa, n["cy"]), (xb, n["cy"]))
                self.add_text(d, (xa + xb) / 2, n["cy"] - s["lab"]["h"] / 2 - 10, s["lab"]["txt"], "block")
                self.shape(d, s, s["x"], s["cy"])
        # текст всех узлов — после всех линий
        for row in rows:
            n = row[0]
            self.node_text(d, n, cx0, n["cy"])
            if "side" in n:
                self.node_text(d, n["side"], n["side"]["x"], n["side"]["cy"])
        return img

    def arrow(self, d, a, b):
        col = self.arrow_col
        d.line([a, b], fill=col, width=self.lw)
        ax, ay = b
        s = self.lw * 3 + 4
        if abs(a[0] - b[0]) < 1:
            d.polygon([(ax, ay), (ax - s * 0.6, ay - s * 1.4), (ax + s * 0.6, ay - s * 1.4)], fill=col)
        else:
            d.polygon([(ax, ay), (ax - s * 1.4, ay - s * 0.6), (ax - s * 1.4, ay + s * 0.6)], fill=col)

    def shape(self, d, n, cx, cy):
        w, h = n["w"], n["h"]
        k = n["kind"]
        if k == "text":
            return
        for sh in ((True, False) if self.shadow else (False,)):
            off = 5 if sh else 0
            fill = (190, 190, 190) if sh else n.get("fill")
            ol = (190, 190, 190) if sh else self.oline
            x, y = cx + off, cy + off
            if k == "proc":
                box = [x - w / 2, y - h / 2, x + w / 2, y + h / 2]
                if n.get("round"):
                    d.rounded_rectangle(box, radius=int(h * 0.3), fill=fill, outline=ol, width=self.lw)
                else:
                    d.rectangle(box, fill=fill, outline=ol, width=self.lw)
            elif k == "ell":
                d.ellipse([x - w / 2, y - h / 2, x + w / 2, y + h / 2], fill=fill, outline=ol, width=self.lw)
            elif k == "term":
                d.rounded_rectangle([x - w / 2, y - h / 2, x + w / 2, y + h / 2], radius=int(h / 2), fill=fill,
                                    outline=ol, width=self.lw)
            elif k == "dec":
                d.polygon([(x, y - h / 2), (x + w / 2, y), (x, y + h / 2), (x - w / 2, y)], fill=fill,
                          outline=(190, 190, 190) if sh else n["edge"], width=self.lw)

    def node_text(self, d, n, cx, cy):
        self.add_text(d, cx, cy, n["txt"], "block")

    def add_text(self, d, cx, cy, txt, cls):
        d.multiline_text((cx, cy), txt, font=self.font, fill=TXT, anchor="mm", align="center", spacing=self.sp)
        w, h = self.tsize(txt)
        m = Image.new("L", (int(w + 60), int(h + 60)), 0)
        ImageDraw.Draw(m).multiline_text((m.width / 2, m.height / 2), txt, font=self.font, fill=255, anchor="mm",
                                         align="center", spacing=self.sp)
        bb = m.point(lambda v: 255 if v > 90 else 0).getbbox()
        ox, oy = cx - m.width / 2, cy - m.height / 2
        pad = 2
        self.texts.append(([ox + bb[0] - pad, oy + bb[1] - pad, ox + bb[2] + pad, oy + bb[3] + pad], cls))


def make(seed, outdir, name):
    rnd = random.Random(seed)
    g = Gen(rnd)
    img = g.run()
    # обрезка по содержимому
    xs = [b[0] for b, _ in g.texts]; xe = [b[2] for b, _ in g.texts]
    # границы по всем нарисованным пикселям
    bgc = img.getpixel((1, 1))
    from PIL import ImageChops
    diff = ImageChops.difference(img, Image.new("RGB", img.size, bgc)).convert("L").point(lambda v: 255 if v > 10 else 0)
    bb = diff.getbbox()
    mg = rnd.randint(10, 40)
    crop = (max(0, bb[0] - mg), max(0, bb[1] - mg), min(img.width, bb[2] + mg), min(img.height, bb[3] + mg))
    img = img.crop(crop)
    boxes = [([b[0] - crop[0], b[1] - crop[1], b[2] - crop[0], b[3] - crop[1]], c) for b, c in g.texts]
    # отбраковка: рамки текстов не должны пересекаться
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][0], boxes[j][0]
            iw = min(a[2], b[2]) - max(a[0], b[0]); ih = min(a[3], b[3]) - max(a[1], b[1])
            if iw > 0 and ih > 0:
                return None
    # итоговый масштаб (мелкие картинки как в интернете)
    tgt = rnd.choice([rnd.uniform(330, 520), rnd.uniform(330, 520), rnd.uniform(520, 900)])
    r_ = min(tgt / img.width, 1.2)
    W2, H2 = int(img.width * r_), int(img.height * r_)
    img = img.resize((W2, H2), Image.LANCZOS)
    boxes = [([v * r_ for v in b], c) for b, c in boxes]
    from PIL import ImageFilter
    if rnd.random() < 0.3:                      # низкое разрешение, растянутое обратно, как в интернете
        f = rnd.uniform(0.55, 0.8)
        img = img.resize((max(8, int(W2 * f)), max(8, int(H2 * f))), Image.BILINEAR).resize((W2, H2), Image.BICUBIC)
    if rnd.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(rnd.uniform(0.3, 1.0)))
    jpg = rnd.random() < 0.75
    ext = "jpg" if jpg else "png"
    fn = f"{name}.{ext}"
    if jpg:
        img.save(Path(outdir) / fn, quality=rnd.randint(25, 80))
    else:
        img.save(Path(outdir) / fn)
    lab = {"image": fn, "size": [W2, H2],
           "blocks": [{"box": [round(v, 1) for v in b], "cls": c, "rot": 0, "added": False} for b, c in boxes],
           "source": "synth", "license": "synthetic", "type": "flowchart", "external": False}
    json.dump(lab, open(Path(outdir) / f"{name}.blocks.json", "w", encoding="utf-8"), ensure_ascii=False)
    return lab


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    n = int(sys.argv[2]); s0 = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    pre = sys.argv[4] if len(sys.argv) > 4 else "synth_fc"
    k = 0; seed = s0; tried = 0
    while k < n:
        lab = make(seed, out, f"{pre}_{k + 1:03d}"); seed += 1; tried += 1
        if lab: k += 1
    print("ok", n, "из", tried, "попыток")
