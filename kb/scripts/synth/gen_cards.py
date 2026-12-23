"""Синтетические схемы-"карточки": синие вопросы, круги с короткими ответами, карточки "заголовок-ссылка + строка 'by X:' + абзац".
Правило разметки: заголовок карточки (обе строки вместе) и описание - два отдельных блока; текст в круге, в вопросе, в заглавии - block.
Запуск: python gen_cards.py <папка> <сколько> [seed] [префикс]"""
import sys, json, random, subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageChops


def ff(name):
    return subprocess.run(["fc-match", "-f", "%{file}", name], capture_output=True, text=True).stdout


REG, BOLD, SERIF_IT = ff("Liberation Sans"), ff("Liberation Sans:bold"), ff("Liberation Serif:italic")
EN_Q = ["What are you looking for?", "Choose your focus", "Which area interests you?", "Pick a topic", "How is your workload?",
        "Do you need a quick answer?", "Are you in a hurry?", "Choose your format"]
EN_C = ["Interviews", "Stories", "News", "Practical advice", "Comedy", "Inspiration", "Current events", "Yes", "No", "Help me!", "Music", "Sports",
        "Pop culture", "I'm productive enough"]
EN_T = ["Daily Brief", "Morning Notes", "The Long View", "Quick Wins", "Deep Dive", "Weekly Roundup", "Field Guide", "Open Questions"]
EN_BY = ["by The Team:", "by Lee Morgan:", "by City Radio:", "by Anna Kerr:", "by Open Labs:"]
EN_D = ["Short episodes that cover the main ideas of the week in plain language and without long introductions.",
        "A practical show about building better habits at work, with guests who share what actually worked for them.",
        "Each episode follows a single question and looks at it from several sides, with real stories and clear takeaways.",
        "Friendly conversations about everyday problems, recorded live and edited into a compact half-hour format.",
        "Hosts explain one idea per episode, give simple examples and finish with a short list of things to try."]
RU_Q = ["Какой у пациента риск?", "Есть ли симптомы?", "Выберите стратегию лечения", "Что требуется в первую очередь?", "Нужна ли госпитализация?"]
RU_C = ["Да", "Нет", "Высокий риск", "Низкий риск", "ХСН", "ИБС", "Не ясно", "Амбулаторно", "Стационар"]
RU_T = ["Бисопролол", "Эналаприл", "Ривароксабан", "Спиронолактон", "Аторвастатин", "Дапаглифлозин", "Амиодарон"]
RU_BY = ["по схеме:", "для пациентов с ХСН:", "при ФП:", "у пожилых:", "после ИМ:"]
RU_D = ["Назначают при сохранённой переносимости, начиная с малой дозы и повышая её каждые две недели под контролем АД и ЧСС.",
        "Препарат снижает риск повторных госпитализаций. Контролируйте уровень калия и функцию почек через неделю после начала.",
        "Рекомендуется всем пациентам без противопоказаний, дозу подбирают индивидуально с учётом возраста и сопутствующих болезней.",
        "Применяется длительно. При появлении побочных эффектов дозу уменьшают, а при их сохранении препарат отменяют."]
PAL_BG = [(255, 248, 235), (253, 246, 227), (255, 255, 255), (250, 250, 247)]
CARD = [(208, 193, 232), (220, 205, 240), (200, 215, 240), (255, 230, 200), (210, 235, 210)]
BLUE = [(120, 170, 240), (110, 175, 245), (150, 190, 235)]
TEAL = [(128, 203, 196), (140, 210, 200), (120, 190, 220)]
LINE = [(110, 110, 110), (80, 80, 80), (140, 140, 140)]


def wrap(txt, font, maxw):
    lines, cur = [], ""
    for w in txt.split():
        t = (cur + " " + w).strip()
        if font.getlength(t) <= maxw or not cur:
            cur = t
        else:
            lines.append(cur); cur = w
    lines.append(cur)
    return "\n".join(lines)


class C:
    def __init__(self, r):
        self.r = r
        self.en = r.random() < 0.6
        self.S = 2
        self.fs = r.randint(20, 28)
        self.blocks = []

    def font(self, path, k=1.0):
        return ImageFont.truetype(path, int(self.fs * k))

    def ink(self, txt, font, align, x, y, extra_fn=None):
        """нарисовать (на d) и вернуть bbox чернил; (x,y): для center - (центр, верх), для left - (лево, верх)"""
        anchor = "ma" if align == "center" else "la"
        sp = int(font.size * 0.2)
        d = ImageDraw.Draw(Image.new("L", (4, 4)))
        bb = d.multiline_textbbox((0, 0), txt, font=font, anchor=anchor, align=align, spacing=sp)
        w, h = bb[2] - bb[0] + 80, bb[3] - bb[1] + 80
        m = Image.new("L", (int(w), int(h)), 0)
        ox, oy = (w / 2 if align == "center" else 40), 40
        ImageDraw.Draw(m).multiline_text((ox, oy), txt, font=font, fill=255, anchor=anchor, align=align, spacing=sp)
        b = m.point(lambda v: 255 if v > 90 else 0).getbbox()
        return [x - ox + b[0], y - oy + b[1], x - ox + b[2], y - oy + b[3]], sp, anchor

    def text(self, d, txt, font, fill, align, x, y, cls="block", record=True):
        box, sp, anchor = self.ink(txt, font, align, x, y)
        d.multiline_text((x, y), txt, font=font, fill=fill, anchor=anchor, align=align, spacing=sp)
        if record:
            self.blocks.append(([box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2], cls))
        return box

    def tsize(self, txt, font):
        d = ImageDraw.Draw(Image.new("L", (4, 4)))
        b = d.multiline_textbbox((0, 0), txt, font=font, spacing=int(font.size * 0.2), align="left")
        return b[2] - b[0], b[3] - b[1]


def make(seed, outdir, name):
    r = random.Random(seed); g = C(r)
    en = g.en
    Q, CI, T, BY, D = (EN_Q, EN_C, EN_T, EN_BY, EN_D) if en else (RU_Q, RU_C, RU_T, RU_BY, RU_D)
    W = r.randint(1500, 2200)                 # в масштабе x2
    ncol = r.choice([2, 3, 3, 4])
    cw = W / ncol
    f_reg, f_bold = g.font(REG), g.font(BOLD)
    f_cap, f_desc = g.font(BOLD, 1.05), g.font(REG, 0.82)
    f_circ = ImageFont.truetype(SERIF_IT if r.random() < 0.5 else REG, int(g.fs * 0.8))
    f_title = g.font(BOLD, 1.5)
    f_link = g.font(BOLD, 0.95)
    bg = r.choice(PAL_BG); card_col = r.choice(CARD); blue = r.choice(BLUE); teal = r.choice(TEAL); lc = r.choice(LINE)
    link_col = (30, 120, 235) if r.random() < 0.7 else (0, 90, 180)
    H = 4000
    img = Image.new("RGB", (W, H), bg); d = ImageDraw.Draw(img)
    y = 60
    # заглавие
    t = wrap(r.choice(["The best picks for today", "Choose your path", "Which option fits you?", "Выбор тактики лечения", "Как выбрать терапию"] if r.random() < 0.7 else (["Quick guide"] if en else ["Памятка"])), f_title, W * 0.5)
    tw, th = g.tsize(t, f_title); bx = [W / 2 - tw / 2 - 40, y, W / 2 + tw / 2 + 40, y + th + 50]
    d.rectangle(bx, fill=card_col)
    g.text(d, t, f_title, (20, 20, 20), "center", W / 2, y + 25)
    y = bx[3]
    d.line([(W / 2, y), (W / 2, y + 70)], fill=lc, width=2); y += 70
    # главный вопрос
    q = wrap(r.choice(Q), f_bold, 380); qw, qh = g.tsize(q, f_bold)
    qb = [W / 2 - qw / 2 - 40, y, W / 2 + qw / 2 + 40, y + qh + 40]
    d.rectangle(qb, fill=blue); g.text(d, q, f_bold, (15, 15, 15), "center", W / 2, y + 20)
    y = qb[3]
    # круги
    ry = y + 90; R = int(g.fs * 2.4)
    cx = [cw * (i + 0.5) for i in range(ncol)]
    for i in range(ncol):
        ye = ry + R * 2 * r.choice([0, 0, 1]) * 0 + r.randint(-20, 70)
        # соединение: вертикаль-горизонталь-вертикаль
        ymid = y + 45
        d.line([(W / 2, y), (W / 2, ymid)], fill=lc, width=2)
        d.line([(W / 2, ymid), (cx[i], ymid), (cx[i], ye)], fill=lc, width=2)
        d.ellipse([cx[i] - R, ye, cx[i] + R, ye + 2 * R], fill=teal)
        ct = wrap(r.choice(CI), f_circ, R * 1.5); w_, h_ = g.tsize(ct, f_circ)
        g.text(d, ct, f_circ, (20, 20, 20), "center", cx[i], ye + R - h_ / 2)
        # карточка
        cy0 = ye + 2 * R + 70
        cwid = cw * r.uniform(0.62, 0.8)
        title = wrap(r.choice(T), f_link, cwid - 60); by = r.choice(BY)
        desc = wrap(r.choice(D), f_desc, cwid - 70)
        thw, thh = g.tsize(title, f_link); bw_, bh_ = g.tsize(by, f_cap); dw, dh = g.tsize(desc, f_desc)
        hh = thh + bh_ + int(g.fs * 0.5)
        gap = r.randint(int(g.fs * 0.6), int(g.fs * 1.4))
        ch = 36 + hh + gap + dh + 36
        d.line([(cx[i], ye + 2 * R), (cx[i], cy0)], fill=lc, width=2)
        d.rectangle([cx[i] - cwid / 2, cy0, cx[i] + cwid / 2, cy0 + ch], fill=card_col)
        x0 = cx[i] - cwid / 2 + 36
        # заголовок-ссылка (синий, подчёркнут) + жирная строка "by X:"
        b1 = g.text(d, title, f_link, link_col, "left", x0, cy0 + 36, record=False)
        uy = b1[3] + 3
        d.line([(b1[0], uy), (b1[2] + r.randint(0, 8), uy)], fill=link_col, width=2)
        b2 = g.text(d, by, f_cap, (30, 15, 15), "left", x0, uy + 4, record=False)
        hb = [min(b1[0], b2[0]), b1[1], max(b1[2], b2[2]), b2[3]]
        g.blocks.append(([hb[0] - 2, hb[1] - 2, hb[2] + 2, hb[3] + 2], "block"))
        g.text(d, desc, f_desc, (45, 30, 30), "left", x0, b2[3] + gap)
    maxy = max(b[0][3] for b in g.blocks) + 0
    last = ry + 2 * R + 70
    bb = ImageChops.difference(img, Image.new("RGB", img.size, bg)).convert("L").point(lambda v: 255 if v > 10 else 0).getbbox()
    mg = r.randint(10, 40)
    crop = (max(0, bb[0] - mg), max(0, bb[1] - mg), min(img.width, bb[2] + mg), min(img.height, bb[3] + mg))
    img = img.crop(crop)
    boxes = [([b[0] - crop[0], b[1] - crop[1], b[2] - crop[0], b[3] - crop[1]], c) for b, c in g.blocks]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][0], boxes[j][0]
            if min(a[2], b[2]) - max(a[0], b[0]) > 0 and min(a[3], b[3]) - max(a[1], b[1]) > 0:
                return None
    tgt = r.choice([r.uniform(500, 720), r.uniform(500, 720), r.uniform(720, 1200)])
    k = min(tgt / img.width, 1.2)
    W2, H2 = int(img.width * k), int(img.height * k)
    img = img.resize((W2, H2), Image.LANCZOS); boxes = [([v * k for v in b], c) for b, c in boxes]
    if r.random() < 0.3:
        f = r.uniform(0.55, 0.8); img = img.resize((max(8, int(W2 * f)), max(8, int(H2 * f))), Image.BILINEAR).resize((W2, H2), Image.BICUBIC)
    if r.random() < 0.4:
        img = img.filter(ImageFilter.GaussianBlur(r.uniform(0.3, 0.9)))
    jpg = r.random() < 0.7
    fn = f"{name}.{'jpg' if jpg else 'png'}"
    img.save(Path(outdir) / fn, **({"quality": r.randint(30, 85)} if jpg else {}))
    lab = {"image": fn, "size": [W2, H2], "blocks": [{"box": [round(v, 1) for v in b], "cls": c, "rot": 0, "added": False} for b, c in boxes],
           "source": "synth", "license": "synthetic", "type": "flowchart", "external": False}
    json.dump(lab, open(Path(outdir) / f"{name}.blocks.json", "w", encoding="utf-8"), ensure_ascii=False)
    return lab


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    n = int(sys.argv[2]); s0 = int(sys.argv[3]) if len(sys.argv) > 3 else 9000
    pre = sys.argv[4] if len(sys.argv) > 4 else "synth3_cards"
    k = 0; seed = s0; tried = 0
    while k < n:
        lab = make(seed, out, f"{pre}_{k + 1:03d}"); seed += 1; tried += 1
        if lab: k += 1
    print("ok", n, "из", tried, "попыток")
