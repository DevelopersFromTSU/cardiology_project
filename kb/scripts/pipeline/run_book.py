"""Сквозной разбор книги: таблицы (названия, сноски, склейка стыков) и картинки/схемы.

Запуск из корня проекта (.venv: pymupdf, torch, peft, bitsandbytes):
    ../.venv/Scripts/python.exe scripts/pipeline/run_book.py "книга.pdf" --joints local --vision ollama:qwen3-vl:8b-instruct
    --joints  local (адаптер LoRA на Qwen3-4B, --adapter) | gemini | rule (только правила кода)
    --vision  cv (локально на CPU: OCR + OpenCV, тип — qwen3.5:4b в Ollama) | qwen (облако DashScope) | ollama:<модель> | gemini | local | none (только вырезать картинки)
    --stages  tables,figures (по умолчанию оба)
Результат: work/pipeline/<книга>/
    tables.md, tables.json   таблицы после склейки (строки через « | »), с названием и сносками
    joints.json              каждое решение по стыку; если есть разметка — с эталоном
    figures/*.png, figures.md, figures.json   картинки и схемы: PNG, подпись, тип, текст
    report.txt               сводка
Как решаются типы страниц: сетка линий с текстом -> таблица (код); картинка во весь размер -> рисунок (PNG + описание модели);
рамки блок-схемы со стрелками из фигур PDF -> схема (PNG + переходы из самого PDF); обложка (картинка во всю страницу) пропускается.
"""
import argparse, hashlib, json, os, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/tables"))
sys.path.insert(0, str(ROOT / "scripts/pipeline"))
sys.path.insert(0, str(ROOT / "scripts/kb"))
import _env  # noqa: F401,E402  (.env.kb: HF_HOME и другие настройки машины)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("DISABLE_KERNEL_MAPPING", "1")       # без загрузки ядер с Hub (офлайн)
import pymupdf
from carry_rule import join_parts
from joint_cells import repeated_header
from check_book import NOTE, blocks
from grid_tables import check_table
from join_tables import page_blocks
import sections

SKIP = set()   # страницы начала книги и списка литературы: таблицы и картинки на них не ищем (см. sections.skip_pages)

flat = lambda s: " ".join(s.split())
CAPTION = re.compile(r"^\s*(Рис\.|Рисунок|Схема)\s*\.?\s*[\dА-ЯA-Z]")


# ---------------------------------------------------------------- таблицы
def mark_joints(doc, pages, log_path=None):
    """Стыки таблиц по правилам joint_rules (подход MinerU-Popo): пометки continues_prev/continues_next и журнал решений."""
    from joint_rules import candidates, decide, doubts, noise_filter
    log = []
    for pa, ta, pb, tb, f in candidates(doc, pages, noise_filter(doc)):
        ok, rule, why = decide(f)
        if ok:
            ta["continues_next"] = tb["continues_prev"] = True
        log.append({"pages": [pa, pb], "joined": ok, "rule": rule, "why": why, "doubt": doubts(f, ok, rule),
                    **{k: f[k] for k in ("caption_a", "caption_b", "marker_b", "width_diff", "cols_a", "cols_b", "edges_match")}})
    if log_path:
        log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    return log


def extract_tables(doc, cache):
    if cache.exists():
        return [t for t in json.loads(cache.read_text(encoding="utf-8")) if not all(p in SKIP for p in t["pages"])]
    pages = {p: ([] if p in SKIP else page_blocks(doc, p)) for p in range(1, doc.page_count + 1)}
    mark_joints(doc, pages, cache.parent / "joint_rules.json")
    chains, cur = [], None
    for p, bl in pages.items():
        for b in bl:
            if b["type"] != "table":
                continue
            if b.get("continues_prev") and cur:
                cur["parts"].append((p, b))
            else:
                cur = {"title": b["title"], "parts": [(p, b)]}
                chains.append(cur)
    out = []
    for t in chains:
        r = check_table(doc, t["parts"])
        r["title"], r["pages"] = t["title"], [p for p, _ in t["parts"]]
        out.append(r)
    cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def black_arrows(page):
    return sum(1 for d in page.get_drawings() if d.get("fill") == (0.0, 0.0, 0.0) and sum(i[0] == "l" for i in d["items"]) >= 5)


def is_figure_table(doc, t):
    """Рамки схемы, принятые за таблицу: все строки из одной ячейки, на странице есть стрелки-многоугольники."""
    single = all(len(row) == 1 for part in t["parts"] for row in part["rows"])
    return single and black_arrows(doc[t["pages"][0] - 1]) >= 2


TITLE = re.compile(r"^(Таблица\s|Табл\.\s|\d+(\.\d+)*\.?\s+[А-ЯA-Z]|[А-ЯA-Z]\d{1,2}(/[А-ЯA-Z]\d+)?\.\s)")


def find_title(page, top):
    """Название таблицы над её верхом: идём вверх по блокам, пока промежуток <= 30 pt (до 4 блоков); название - с блока, начинающегося как
    «Таблица ...», «7.1. ...», «Г2. ...», до ближайшего к таблице; многострочные названия (слова на разных строках) склеиваются."""
    chain, edge = [], top
    for y0, y1, s in reversed([b for b in blocks(page) if b[1] <= top + 2]):
        if edge - y1 > 30 or len(chain) >= 4:
            break
        chain.insert(0, s); edge = y0
        if TITLE.match(s):
            title = " ".join(chain)
            return title if len(title) <= 300 else ""
    return ""


def caption_above(page, top):
    """Подпись таблицы без слова «Таблица»: ближайший блок над таблицей (промежуток <= 30 pt), короткий, набранный жирным или
    крупнее основного текста, не оканчивающийся точкой; подпись из нескольких блоков подряд склеивается."""
    import statistics
    d = page.get_text("dict")["blocks"]
    sizes = [sp["size"] for b in d if b.get("type") == 0 for ln in b["lines"] for sp in ln["spans"] for _ in sp["text"]]
    body = statistics.median(sizes) if sizes else 10
    cand = []
    for b in d:
        if b.get("type") != 0 or b["bbox"][3] > top + 2:
            continue
        spans = [sp for ln in b["lines"] for sp in ln["spans"] if sp["text"].strip()]
        txt = " ".join(" ".join(sp["text"] for sp in ln["spans"]) for ln in b["lines"]).split()
        txt = " ".join(txt)
        if not spans or not txt:
            continue
        n = sum(len(sp["text"]) for sp in spans)
        bold = sum(len(sp["text"]) for sp in spans if sp["flags"] & 16 or "bold" in sp["font"].lower()) / max(1, n) >= 0.6
        big = sum(sp["size"] * len(sp["text"]) for sp in spans) / max(1, n) >= 1.1 * body
        cand.append((b["bbox"][1], b["bbox"][3], txt, bold or big))
    cand.sort()
    chain, edge = [], top
    for y0, y1, txt, styled in reversed(cand):
        if edge - y1 > (30 if not chain else 14) or not styled or len(chain) >= 3:
            break
        chain.insert(0, txt); edge = y0
    title = " ".join(chain)
    return title if 0 < len(title) <= 220 and not title.endswith((".", ":")) else ""      # «Содержание:», «Ключ:» - метки к шкалам, не названия


HEADING = re.compile(r"^(Таблица\s|Табл\.\s|Рис\.|Рисунок|Схема\s|Приложение\s+[А-ЯA-Z]|[А-ЯЁ]\.\s?[А-ЯЁ]|\d+(\.\d+)+\.?\s+[А-ЯЁ])")
QUEST = re.compile(r"Название на русском языке\s*:\s*(.+?)\s*(?=Оригинальное название|Источник|Тип\b|Назначение|$)")


def heading_above(page, top):
    """Заголовок над рисунком («Б. Фибромускулярная дисплазия», «Таблица П23/А3. …»): соседние блоки вверх от рисунка."""
    chain, edge = [], top
    for y0, y1, s in reversed([b for b in blocks(page) if b[1] <= top + 3]):
        if s.isdigit():
            continue
        if edge - y1 > (30 if not chain else 14) or len(chain) >= 4:
            break
        chain.insert(0, s); edge = y0
        if HEADING.match(s):
            title = " ".join(chain)
            return title if len(title) <= 300 else ""
    return ""


def footnotes_below(page, bottom):
    """Сноски под рисунком: начинаются с надстрочной цифры; берутся до следующего заголовка. -> (строки, низ области)"""
    out, edge = [], bottom
    all_blocks = page.get_text("dict")["blocks"]
    sizes = sorted(round(sp["size"]) for b in all_blocks if b.get("type") == 0 for ln in b["lines"] for sp in ln["spans"] for _ in sp["text"])
    body = sizes[len(sizes) // 2] if sizes else 12                    # основной кегль страницы: цифра сноски набрана заметно мельче
    for b in sorted(all_blocks, key=lambda b: b["bbox"][1]):
        if b.get("type") != 0 or b["bbox"][1] < bottom - 3:
            continue
        spans = [sp for ln in b["lines"] for sp in ln["spans"] if sp["text"].strip()]
        text = " ".join(" ".join(sp["text"] for sp in ln["spans"]) for ln in b["lines"])
        text = " ".join(text.split())
        if not text or text.isdigit():
            continue
        first = spans[0]
        if not out and not ((first["flags"] & 1 or first["size"] <= 0.8 * body) and first["text"].strip()[:1].isdigit()):
            break
        if b["bbox"][1] - edge > 60 or HEADING.match(text):
            break
        out.append(re.sub(r"^(\d)\s*(?=[а-яёА-ЯЁA-Z])", r"\1) ", text)); edge = b["bbox"][3]
    return out, edge


def questionnaire_name(doc, t):
    """Название шкалы или опросника для таблицы без подписи: последняя строка «Название на русском языке: …» выше по тексту (до 2 страниц)."""
    first = t["parts"][0]
    pno = first["page"] - 1
    text = " ".join(doc[i].get_text() for i in range(max(0, pno - 2), pno))
    text += " " + doc[pno].get_text(clip=pymupdf.Rect(0, 0, doc[pno].rect.width, first["bbox"][1]))
    found = QUEST.findall(" ".join(text.split()))
    return found[-1][:200].rstrip(" .") if found else ""


def title_and_notes(doc, t):
    first, last = t["parts"][0], t["parts"][-1]
    title = t["title"] or find_title(doc[first["page"] - 1], first["bbox"][1]) or caption_above(doc[first["page"] - 1], first["bbox"][1]) or questionnaire_name(doc, t)
    notes = []
    for y0, y1, s in blocks(doc[last["page"] - 1]):
        if y0 >= last["bbox"][3] - 2:
            if not NOTE.match(s):
                break
            notes.append(s)
    return title, notes


# ---------------------------------------------------------------- решатели стыков
class LocalJudge:
    name = "local"

    def __init__(self, adapter):
        import torch
        from check_book import load_model
        try:
            self.tok, self.model = load_model(Path(adapter).resolve(), False)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            self.tok, self.model = load_model(Path(adapter).resolve(), True)
        self.torch = torch

    def __call__(self, messages):
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        x = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        with self.torch.no_grad():
            y = self.model.generate(**x, max_new_tokens=40, do_sample=False)
        return self.tok.decode(y[0][x["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class GeminiJudge:
    name = "gemini"

    def __call__(self, messages):
        from llm import ask
        return ask(messages[0]["content"], role="joints", max_tokens=60, json_mode=True)


FULL_PROMPT = """Таблица из клинических рекомендаций разорвана границей страницы. Ниже ВСЕ строки таблицы со страницы А и ВСЕ строки продолжения на странице Б. Ячейка записана как [кол.N] текст, (пусто) — пустая ячейка; номера колонок общие для обеих страниц.

Определи одно: разрезала ли граница страницы строку (первая строка страницы Б дописывает последнюю строку страницы А) или на странице Б начинается новая строка.
Признаки продолжения: фраза на А оборвана; текст Б по смыслу дополняет ячейки А; в Б заполнены только некоторые колонки, остальные пусты, и это дописывание ячеек А.
Признаки новой строки: в Б начинается новый элемент, такой же по виду, как другие строки таблицы; пустая первая ячейка бывает и у новой строки, если ячейка слева объединена на несколько строк.

=== СТРАНИЦА А (стр. {pa}) ===
{ta}

=== СТРАНИЦА Б (стр. {pb}) ===
{tb}

Ответь только JSON: {{"answer": "split" (продолжение) или "new_row" (новая строка), "why": "одна короткая фраза"}}"""


def _rows_text(rows, cap=350):
    out = []
    for r in rows:
        cells = []
        for c in sorted(r, key=lambda c: c["col_from"]):
            t = " ".join(c["text"].split())
            t = t if len(t) <= cap else t[:cap // 2] + " … " + t[-cap // 2:]
            cells.append(f"[кол.{int(round(c['col_from'])) + 1}] {t or '(пусто)'}")
        out.append(" | ".join(cells))
    return "\n".join(out)


class GeminiFullJudge:
    name = "gemini_full"
    cache_path = None          # run() задаёт файл кэша в папке книги: повторный прогон без запросов

    def __call__(self, pa, pb):
        from llm import ask                                     # какая модель решает, задаёт роль joints в настройках
        prompt = FULL_PROMPT.format(pa=pa["page"], pb=pb["page"], ta=_rows_text(pa["rows"]), tb=_rows_text(pb["rows"]))
        key = hashlib.sha1(prompt.encode("utf-8")).hexdigest()
        cache = json.loads(self.cache_path.read_text(encoding="utf-8")) if self.cache_path and self.cache_path.exists() else {}
        if key not in cache:
            cache[key] = ask(prompt, role="joints", max_tokens=200, json_mode=True)
            if self.cache_path:
                self.cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        return cache[key]


class RuleJudge:
    name = "rule"

    def __call__(self, messages):
        return None


def decide(judge, pa, pb):
    """-> (сырой ответ, тип стыка split | new_row | mixed, ячейки 0/1 первой строки Б слева направо, сомнения для «проверить»)."""
    from joint_cells import decide_cells, doubts
    n = len(pb["rows"][0])
    cells, ans, why = decide_cells(pa["rows"], pb["rows"][0])           # код решает всегда: сам или для сверки с моделью
    if judge.name == "rule":                                      # без модели: признаки по ячейкам (joint_cells.py)
        return "rule: " + (", ".join(why) or "нет признаков продолжения"), ans, cells, doubts(pa["rows"], pb["rows"][0], ans, why)
    from make_dataset_v3 import example
    msgs = example(pa["rows"], pb["rows"][0], "new_row", [])["messages"][:1]
    raw = judge(pa, pb) if judge.name == "gemini_full" else judge(msgs)
    m = re.search(r"split|new_row", raw or "")
    m_ans = m.group(0) if m else "new_row"
    doubt = [] if m else ["модель ответила не по формату: принята новая строка"]
    if m and m_ans != ans:
        doubt.append(f"модель ({m_ans}) и правила кода ({ans}) решили по-разному")
    return raw, m_ans, [1 if m_ans == "split" else 0] * n, doubt


def layout(rows):
    """Ячейки строк -> прямоугольная таблица по колонкам: значение объединённой ячейки повторяется во всех строках и колонках,
    которые она занимает; строка из одной ячейки на всю ширину (подзаголовок) остаётся одной; двухэтажная шапка склеивается."""
    col = lambda v: int(round(v))
    ncols = max((col(c.get("col_to", c["col_from"] + 1)) for r in rows for c in r), default=0)
    if not 2 <= ncols <= 14:
        return [[flat(c["text"]) for c in sorted(r, key=lambda c: c["col_from"])] for r in rows]
    carry, grid, full, src = {}, [], [], []   # carry: колонка -> [сколько строк ещё, текст, ячейка]; src: из какой ячейки каждое место
    for r in rows:
        line, used, own = [None] * ncols, set(), [None] * ncols
        cells = sorted(r, key=lambda c: c["col_from"])
        wide = len(cells) == 1 and col(cells[0].get("col_to", 1)) - col(cells[0]["col_from"]) >= ncols
        for c in cells:
            a = col(c["col_from"])
            b = max(a + 1, col(c.get("col_to", a + 1)))
            t = flat(c["text"])
            for k in range(a, min(b, ncols)):
                line[k] = (line[k] + " " + t).strip() if k in used else t
                used.add(k)
                own[k] = id(c)
                if c.get("rowspan", 1) > 1:
                    carry[k] = [c["rowspan"], t, id(c)]
        for k, v in list(carry.items()):
            if k not in used and not wide:
                line[k], own[k] = v[1], v[2]
            v[0] -= 1
            if v[0] <= 0:
                del carry[k]
        grid.append([flat(cells[0]["text"])] if wide else [x or "" for x in line])
        full.append(wide)
        src.append(own)
    # внутри блока строк (между подзаголовками на всю ширину) колонка, всегда занятая той же ячейкой, что и соседняя, лишняя
    start = 0
    for end in [i for i, w in enumerate(full) if w] + [len(grid)]:
        block = range(start, end)
        keep = [k for k in range(ncols) if k == 0 or any(src[i][k] is None or src[i][k] != src[i][k - 1] for i in block)]
        for i in block:
            grid[i] = [grid[i][k] for k in keep]
        start = end + 1
    # двухэтажная шапка: вторая строка подписывает колонки под объединённым заголовком первой
    if len(grid) > 2 and not full[0] and not full[1] and any(c.get("col_to", 1) - c["col_from"] > 1 for c in rows[0]) \
            and (any(c.get("rowspan", 1) > 1 for c in rows[0]) or not grid[1][0]):
        top, sub = grid[0], grid[1]
        grid[:2] = [[a if a == b or not b else (f"{a}: {b}" if a else b) for a, b in zip(top, sub)]]
    return grid


def run_tables(doc, book, out, judge):
    grid = extract_tables(doc, out / "grid.json")
    gold = {}
    gf = ROOT / "work/joints_data" / f"{book}.json"
    if not gf.exists():
        gf = ROOT / "work/joints_data_rko" / f"{book}.json"
    if gf.exists():
        gold = {tuple(r["pages"]): r["label"] for r in json.loads(gf.read_text(encoding="utf-8"))["real"] if r.get("label") and not r.get("skip")}
    elif (out / "joints.json").exists():          # исходной разметки нет в git: эталон переживает пересборку через прежний joints.json
        gold = {tuple(j["pages"]): j["gold"] for j in json.loads((out / "joints.json").read_text(encoding="utf-8")) if j.get("gold")}
    tables, joints, figures = [], [], []
    for n, t in enumerate(grid, 1):
        if is_figure_table(doc, t):
            figures.append(t)
            continue
        rows = t["parts"][0]["rows"]
        for pa, pb in zip(t["parts"], t["parts"][1:]):
            h = repeated_header(t["parts"][0]["rows"], pb["rows"])          # шапка, повторённая на новой странице, выбрасывается
            pb = {**pb, "rows": pb["rows"][h:]}
            raw, ans, cells, doubt = decide(judge, pa, pb)
            key = (pa["page"], pb["page"])
            joints.append({"table": n, "pages": list(key), "answer": ans, "cells": cells, "header_rows": h, "doubt": doubt, "raw": raw, "gold": gold.get(key)})
            rows = join_parts(rows, pb["rows"], cells)
        title, notes = title_and_notes(doc, t)
        row0 = [flat(c["text"]) for c in rows[0] if flat(c["text"])]
        if not title and len(rows) > 1 and len(row0) == 1 and row0[0].startswith("Таблица"):   # название напечатано первой строкой самой таблицы
            title, rows = row0[0], rows[1:]
        tables.append({"n": n, "id": f"T{n:03d}", "title": title, "pages": t["pages"], "problems": t["problems"], "notes": notes,
                       "rows": layout(rows)})
    md = []
    for t in tables:
        md += ["", f"### {t['title'] or '(без названия)'}  [стр. {', '.join(map(str, t['pages']))}]"]
        md += ["| " + " | ".join(c or "(пусто)" for c in r) + " |" for r in t["rows"]] + t["notes"]
    (out / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8-sig")
    (out / "tables.json").write_text(json.dumps(tables, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "joints.json").write_text(json.dumps(joints, ensure_ascii=False, indent=1), encoding="utf-8")
    return tables, joints, figures


# ---------------------------------------------------------------- картинки
VCACHE = {"path": None, "data": {}}   # ответы модели по хешу картинки: повторный прогон не платит за то же


def describe(png, vision):
    if vision == "none":
        return {"kind": None, "title": "", "text": ""}
    if vision == "cv":                                  # локально на CPU: тип — qwen3.5:4b, текст — OCR, блок-схема — код
        sys.path.insert(0, str(ROOT / "scripts/figures"))
        from figures_local import describe as local_describe
        key = hashlib.sha1(png).hexdigest() + ":cv:v1"
        if key in VCACHE["data"]:
            return VCACHE["data"][key]
        r = local_describe(png)
        if VCACHE["path"] and not r.get("error"):
            VCACHE["data"][key] = r
            VCACHE["path"].write_text(json.dumps(VCACHE["data"], ensure_ascii=False), encoding="utf-8")
        return r
    from figures_read import read_figure, VERSION
    from llm import settings
    tag = settings()["detector"]
    key = hashlib.sha1(png).hexdigest() + f":{vision}:v{VERSION}" + (f":{tag}" if tag != "v7" else "")
    if key in VCACHE["data"]:
        return VCACHE["data"][key]
    r = read_figure(png, vision, detector_tag=tag)
    if VCACHE["path"] and r.get("kind") not in ("unparsed", None):
        VCACHE["data"][key] = r
        VCACHE["path"].write_text(json.dumps(VCACHE["data"], ensure_ascii=False), encoding="utf-8")
    return r


def caption_near(page, rect):
    for y0, y1, s in blocks(page):
        if CAPTION.match(s) and (rect.y0 - 70 <= y1 <= rect.y0 + 5 or rect.y1 - 5 <= y0 <= rect.y1 + 70):
            return s
    return ""


def whole_scheme(page, rect, gap=60):
    """Таблица-«схема» находит только верхнюю часть нарисованного алгоритма: рамка расширяется вниз по связанным линиям и блокам."""
    r = pymupdf.Rect(rect)
    boxes = sorted((pymupdf.Rect(d["rect"]) for d in page.get_drawings()), key=lambda d: d.y0)
    for d in boxes:
        if d.y0 <= r.y1 + gap and d.y1 > r.y1 and d.height < 0.6 * page.rect.height:
            r.y1 = d.y1
            r.x0, r.x1 = min(r.x0, d.x0), max(r.x1, d.x1)
    return r


def run_figures(doc, book, out, vision, vector_tables):
    fdir = out / "figures"
    fdir.mkdir(exist_ok=True)
    found = []
    for pno, page in enumerate(doc, 1):
        if pno in SKIP:
            continue
        area = page.rect.width * page.rect.height
        seen = []
        for im in page.get_image_info():
            r = pymupdf.Rect(im["bbox"]) & page.rect
            if r.width < 100 or r.height < 60 or any(r.intersects(s) and (r & s).get_area() > 0.8 * r.get_area() for s in seen):
                continue
            seen.append(r)
            if r.get_area() > 0.8 * area:
                found.append({"page": pno, "source": "cover", "skipped": "картинка во всю страницу (обложка или скан)"}); continue
            found.append({"page": pno, "source": "raster", "rect": list(r)})
    for t in vector_tables:
        page = doc[t["pages"][0] - 1]
        r = whole_scheme(page, t["parts"][0]["bbox"])
        if not any(f.get("source") == "vector" and f["page"] == t["pages"][0] for f in found):
            found.append({"page": t["pages"][0], "source": "vector", "bbox": list(r), "rect": list(r | pymupdf.Rect(0, r.y0 - 40, page.rect.width, r.y1 + 40))})
    res, k = [], 0
    for f in sorted(found, key=lambda f: f["page"]):
        if f.get("skipped"):
            res.append(f); continue
        k += 1
        page = doc[f["page"] - 1]
        rect = pymupdf.Rect(f["rect"])
        png = page.get_pixmap(clip=rect, dpi=220).tobytes("png")
        name = f"p{f['page']:03d}_{k:02d}.png"
        (fdir / name).write_bytes(png)
        f.update(id=f"F{k:03d}", file=f"figures/{name}", caption=caption_near(page, rect) or heading_above(page, rect.y0))
        notes, edge = footnotes_below(page, rect.y1)
        if notes and f["source"] == "raster":                       # сноски уходят в объект рисунка, а не в текст раздела
            f.update(notes=notes, bbox=[rect.x0, rect.y0, rect.x1, edge])
        t0 = time.time()
        if f["source"] == "vector" and vision == "none":              # без модели остаётся разбор фигур PDF кодом
            from flowchart_text import describe as vec_describe
            try:
                f.update(kind="flowchart", title="", text=vec_describe(page)[0], by="код (фигуры PDF)")
            except Exception as e:
                f.update(kind="flowchart", title="", text="", by=f"ошибка кода: {e}")
        else:
            try:
                f.update(describe(png, vision), by=vision)
            except Exception as e:                                  # сеть, ключ, лимит: рисунок не теряем, ошибку пишем в отчёт
                f.update(kind="error", title="", text="", by=vision, error=str(e)[:300])
        f["sec"] = round(time.time() - t0, 1)
        print(f"  рисунок {k}: стр. {f['page']} -> {f.get('kind')} ({f['sec']} с)", flush=True)
        res.append(f)
    (out / "figures.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    md = []
    for f in res:
        if f.get("skipped"):
            md += ["", f"[стр. {f['page']}] пропущено: {f['skipped']}"]; continue
        md += ["", f"### стр. {f['page']}  {f['file']}  тип: {f.get('kind')}  {f.get('caption') or f.get('title') or ''}", f.get("text", "")]
    (out / "figures.md").write_text("\n".join(md) + "\n", encoding="utf-8-sig")
    return res


def run(pdf, joints="rule", adapter=None, vision="none", stages="tables,figures", no_skip=False, out=None):
    """Таблицы и картинки одной книги -> work/pipeline/<книга>/ ; возвращает папку результата."""
    adapter = adapter or str(ROOT / "models/joints_lora_v7_real")
    doc = pymupdf.open(pdf)
    book = Path(pdf).stem
    out = Path(out) if out else ROOT / "work/pipeline" / book
    out.mkdir(parents=True, exist_ok=True)
    VCACHE["path"] = out / "vision_cache.json"
    VCACHE["data"] = json.loads(VCACHE["path"].read_text(encoding="utf-8")) if VCACHE["path"].exists() else {}
    stages = stages.split(",")
    report = [f"{book}: страниц {doc.page_count}"]
    SKIP.clear()
    if not no_skip:
        sk = sections.skip_pages(pdf)
        SKIP.update(sk["front"] + sk["refs"])
        report.append(f"пропущено страниц: начало {len(sk['front'])}, список литературы {len(sk['refs'])} (всего {len(SKIP)} из {doc.page_count})")
    vector = []
    if "tables" in stages:
        judge = {"local": lambda: LocalJudge(adapter), "gemini": GeminiJudge, "gemini_full": GeminiFullJudge, "rule": RuleJudge}[joints]()
        if hasattr(judge, "cache_path"):
            judge.cache_path = out / "joints_cache.json"
        t0 = time.time()
        tables, joint_rows, vector = run_tables(doc, book, out, judge)
        report.append(f"таблиц {len(tables)}, стыков {len(joint_rows)}, решатель {joints}, время {time.time() - t0:.0f} с, схем из фигур {len(vector)}")
        with_gold = [j for j in joint_rows if j["gold"]]
        if with_gold:
            ok = sum(j["answer"] == j["gold"] for j in with_gold)
            report.append(f"стыков с разметкой {len(with_gold)}, совпало {ok}")
            for j in with_gold:
                if j["answer"] != j["gold"]:
                    report.append(f"   расхождение: стр. {j['pages']} модель {j['answer']}, разметка {j['gold']}")
    if "figures" in stages:
        if not vector:
            grid = extract_tables(doc, out / "grid.json")
            vector = [t for t in grid if is_figure_table(doc, t)]
        figs = run_figures(doc, book, out, vision, vector)
        kinds = {}
        for f in figs:
            kinds[f.get("kind") or f.get("source")] = kinds.get(f.get("kind") or f.get("source"), 0) + 1
        report.append(f"картинок и схем {len(figs)}: {kinds}")

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--joints", default="rule", choices=["local", "gemini", "gemini_full", "rule"])   # rule — без модели, локально
    ap.add_argument("--adapter", default=str(ROOT / "models/joints_lora_v7_real"))
    ap.add_argument("--vision", default="none")
    ap.add_argument("--stages", default="tables,figures")
    ap.add_argument("--no-skip", action="store_true", help="не пропускать страницы начала книги и списка литературы")
    a = ap.parse_args()
    run(a.pdf, a.joints, a.adapter, a.vision, a.stages, a.no_skip)


if __name__ == "__main__":
    main()
