"""Восстановление таблиц моделью: где разрыв, какие строки — шапка и разделы. Текст ячеек модель не переписывает.

Сначала: join_tables.py (он раскладывает части таблиц по папкам). Потом:

    ключ: строка OPENROUTER_API_KEY=... в файле .env в корне проекта (или переменная окружения)
    python scripts/tables/restore_llm.py "work/tables_json/<книга>" --tables p189-191,p185-186

    --backend openrouter (по умолчанию) | ollama | manual | stub
    stub: без модели, решают правила кода (запускать Python с pymupdf)
    --breaks: только таблицы с разрывами
    manual: к модели не обращается, только пишет request_N.txt; ответ можно вставить в answer_manual_N.json

Один запрос на одну часть таблицы: действующая шапка + конец предыдущей части + новая часть и картинки.
В папке таблицы появляются: request_N.txt, answer_*_N.json, result.txt (подписи «Колонка: значение»), result.json.
"""
import argparse, base64, hashlib, json, os, re, sys, time, urllib.error, urllib.request
from pathlib import Path

URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS = {"openrouter": "meta/muse-ember-1.1:free", "ollama": "qwen3-vl:4b-instruct", "manual": "", "stub": "заглушка (правила кода)"}

PROMPT = """Таблица из медицинских клинических рекомендаций идёт по страницам. Сейчас разбирается одна её часть (одна страница).
Ячейки уже извлечены из PDF: id, row (номер строки внутри части), x (левый и правый край), text. Приложены картинки: {pictures}.

Определи:
1. header_rows — номера строк НОВОЙ части, в которых стоят названия колонок (шапка, в том числе многоэтажная).
   Если названий колонок нет, список пустой. Обычная строка с данными шапкой не является.
2. section_rows — номера строк НОВОЙ части, которые являются подзаголовком раздела внутри таблицы.
3. glue — пары [id ячейки ПРЕДЫДУЩЕЙ части, id ячейки первой строки НОВОЙ части], где разрыв страницы разрезал одну ячейку
   и текст надо соединить. Если новая часть начинается с новой самостоятельной строки, список пустой.

4. carry — id ячеек ПРЕДЫДУЩЕЙ части, значение которых относится и к первым строкам НОВОЙ части: это объединённая по вертикали
   ячейка (например, название группы в первой колонке), под которой на новой странице осталась пустая ячейка.

Ничего не переписывай и не добавляй. Ответь только JSON:
{{"header_rows": [], "section_rows": [], "glue": [], "carry": []}}

Действующая шапка (из прошлых частей):
{header}

Конец предыдущей части:
{tail}

НОВАЯ часть:
{part}
"""


def flat(text):
    return text.replace("\n", " ").strip()


def one_line(text):
    """Абзацы ячейки в одну строку: пункты перечня разделяются «;»."""
    out = ""
    for part in text.strip().split("\n"):
        if out:
            out += " " if out.endswith((";", ".", ":", ",")) else "; "
        out += part
    return out


def listing(rows, start=0):
    out = [json.dumps({"id": c["id"], "row": i, "x": [round(c["bbox"][0]), round(c["bbox"][2])], "text": flat(c["text"])}, ensure_ascii=False)
           for i, row in enumerate(rows, start) for c in row]
    return "\n".join(out) or "(нет)"


def api_key():
    """Из переменной окружения или из файла .env в корне проекта."""
    key = os.environ.get("OPENROUTER_API_KEY", "")
    env = Path(__file__).resolve().parents[2] / ".env"
    if not key and env.exists():
        for l in env.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = l.partition("=")
            if name.strip() == "OPENROUTER_API_KEY":
                key = value.strip().strip("\"'")
    return key


def call_openrouter(model, prompt, images):
    key = api_key()
    if not key:
        sys.exit("Нет ключа: впишите его в файл .env в корне проекта или задайте переменную OPENROUTER_API_KEY (или запустите с --backend manual).")
    content = [{"type": "text", "text": prompt}] + [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + i}} for i in images]
    body = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": 8000,
            "reasoning": {"effort": "medium"}}
    for attempt in range(5):
        req = urllib.request.Request(URL, json.dumps(body).encode(), {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        try:
            data = json.loads(urllib.request.urlopen(req, timeout=600).read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            if e.code in (429, 502, 503) and attempt < 4:
                print(f"    сервер ответил {e.code}, жду {30 * (attempt + 1)} с", flush=True)
                time.sleep(30 * (attempt + 1))
                continue
            sys.exit(f"OpenRouter: ошибка {e.code}: {detail}")
        if "choices" not in data:
            sys.exit(f"OpenRouter: нет ответа модели: {json.dumps(data, ensure_ascii=False)[:300]}")
        return data["choices"][0]["message"].get("content") or ""


def call_ollama(model, prompt, images):
    body = {"model": model, "stream": False, "think": False, "format": "json",
            "options": {"temperature": 0, "num_ctx": 16000, "num_predict": 800},
            "messages": [{"role": "user", "content": prompt, "images": images}]}
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())["message"]["content"]


def unfinished(text):
    """Фраза явно оборвана: запятая, дефис, двоеточие или союз/предлог в конце."""
    return bool(re.search(r"([,:\-/]|(^|\s)(и|или|и/или|в|во|на|с|со|по|при|для|от|до|к|не|а))$", text.rstrip()))


def joint(head, tail):
    """Чем соединять половины разрезанной ячейки: новый пункт перечня — с новой строки, оборванная фраза — пробелом."""
    return "\n" if not unfinished(head) and re.match(r"[A-ZА-ЯЁ•\-–]", tail) else " "


def stub_answer(done, rows, first_part):
    """Заглушка вместо модели: тот же формат ответа, но решают простые правила."""
    from join_tables import above, is_continuation               # нужен pymupdf
    columns = max(len(r) for r in done + rows)
    answer = {"header_rows": [], "section_rows": [], "glue": [], "carry": []}
    if first_part and columns > 1 and all(len(c["text"]) < 60 for c in rows[0]):
        answer["header_rows"] = [0]                              # первая строка из коротких надписей — шапка
    if columns > 1:
        answer["section_rows"] = [i for i, r in enumerate(rows) if len(r) == 1]
    if done:
        first = rows[0]
        if is_continuation(done, first):
            for c in first:
                prev = above(done, c) if c["text"] else None
                if prev:
                    answer["glue"].append([prev["id"], c["id"]])
        elif columns > 1 and not first[0]["text"]:               # первая колонка пуста: группа тянется с прошлой страницы
            group = above(done, first[0])
            while group is not None and not group["text"]:
                done = [r for r in done if group not in r]
                group = above(done, first[0])
            if group:
                answer["carry"] = [group["id"]]
    return answer


def layout_key(rows):
    """Отпечаток расположения ячеек: ответ модели — это номера, он годен, пока ячейки те же."""
    return hashlib.md5(json.dumps([[c["id"], [round(v) for v in c["bbox"]]] for r in rows for c in r]).encode()).hexdigest()[:8]


def parse(text):
    try:
        data = json.loads(text[text.index("{"):text.rindex("}") + 1])
        return data if isinstance(data, dict) else None
    except ValueError:
        return None


def check(answer, rows, prev_rows, notes, page):
    """Оставить из ответа только то, что возможно; остальное записать в замечания."""
    rows_ok = lambda key: sorted({v for v in answer.get(key) or [] if isinstance(v, int) and 0 <= v < len(rows)})
    prev_ids = {c["id"] for r in prev_rows for c in r}
    first_ids = {c["id"] for c in rows[0] if c["text"]} if rows else set()
    glue = []
    for pair in answer.get("glue") or []:
        if isinstance(pair, list) and len(pair) == 2 and pair[0] in prev_ids and pair[1] in first_ids:
            glue.append(pair)
        else:
            notes.append(f"стр. {page}: отброшена невозможная склейка {pair}")
    carry = [i for i in answer.get("carry") or [] if i in prev_ids]
    if len(carry) != len(answer.get("carry") or []):
        notes.append(f"стр. {page}: отброшены неизвестные ячейки в carry {answer.get('carry')}")
    return {"header_rows": rows_ok("header_rows"), "section_rows": rows_ok("section_rows"), "glue": glue, "carry": carry}


def overlap(a, b):
    width = min(a["bbox"][2], b["bbox"][2]) - max(a["bbox"][0], b["bbox"][0])
    return width > 0.5 * min(a["bbox"][2] - a["bbox"][0], b["bbox"][2] - b["bbox"][0])


def assemble(parts, answers):
    """-> (текст, записи). Всё делает код: склейка по парам, подписи колонок по координатам."""
    cells = {c["id"]: c for p in parts for r in p["rows"] for c in r}
    text = {i: c["text"] for i, c in cells.items()}
    moved = {}
    for ans in answers:
        for a, b in ans["glue"]:
            target = moved.get(a, a)
            text[target] = (text[target] + joint(text[target], text[b]) + text[b]).strip()
            moved[b] = target
    out, records, header, section, after_data, shown = [], [], [], "", False, set()
    single = all(len(r) == 1 for p in parts for r in p["rows"])          # одна колонка: «шапка» там — подзаголовок
    empty = None                                                          # раздел, под которым пока нет строк

    def keep_empty():
        """«Раздел» без строк под ним — это обычная ячейка: она должна остаться в записях."""
        if empty:
            records.append({"section": "", "page": empty[1], "cells": [["", empty[0]]]})

    for part, ans in zip(parts, answers):
        carried = [cells[moved.get(i, i)] for i in ans["carry"]]
        for i, row in enumerate(part["rows"]):
            live = [c for c in row if c["id"] not in moved and text[c["id"]]]
            if not live:
                continue
            if i in ans["header_rows"] and not single:
                if after_data:
                    header, after_data = [], False
                header.append(live)
                shown |= {c["id"] for c in live}
                out.append("Шапка: " + " | ".join(one_line(text[c["id"]]) for c in live))
                continue
            after_data = True
            if i in ans["section_rows"] or i in ans["header_rows"]:
                keep_empty()
                section = " ".join(one_line(text[c["id"]]) for c in live)
                shown |= {c["id"] for c in live}
                out += ["", f"--- Раздел: {section} ---"]
                empty = (section, part["page"])
                continue
            empty = None
            y = (min(c["bbox"][1] for c in row) + max(c["bbox"][1] for c in row)) / 2 + 3
            spanning = [c for r in part["rows"][:i] for c in r                       # объединённые по вертикали
                        if c["bbox"][1] < y < c["bbox"][3] and text[c["id"]] and c["id"] not in moved]
            carried = [x for x in carried if not any(overlap(x, c) for c in live)]    # колонка заполнилась — перенос кончился
            record = []
            for c in sorted(live + spanning + carried, key=lambda c: c["bbox"][0]):
                names = []
                for h in header:
                    names += [one_line(text[x["id"]]) for x in h if overlap(x, c)]
                record.append([" — ".join(dict.fromkeys(names)), one_line(text[c["id"]])])
                shown.add(c["id"])
            records.append({"section": section, "page": part["page"], "cells": record})
            out += ["", f"Строка {len(records)} (стр. {part['page']})"] + [f"  {n}: {v}" if n else f"  {v}" for n, v in record]
    keep_empty()
    lost = [i for i, c in cells.items() if c["text"] and i not in shown and i not in moved]
    return "\n".join(out).strip() + "\n", records, lost


def restore(folder, a):
    parts = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(folder.glob("part_*.json"), key=lambda f: int(f.stem.split("_")[1]))]
    picture = lambda p: base64.b64encode((folder / f"page_{p['page']}.png").read_bytes()).decode()
    safe = re.sub(r"\W+", "-", f"{a.backend}-{a.model}").strip("-")
    answers, header, notes, prev = [], [], [], None
    for part in parts:
        rows, page = part["rows"], part["page"]
        tail = prev["rows"][-3:] if prev else []
        prompt = PROMPT.format(pictures="предыдущая часть, затем новая" if prev else "новая часть (она первая)",
                               header=listing(header) if header else "(пока нет)",
                               tail=listing(tail, len(prev["rows"]) - len(tail)) if prev else "(это первая часть)",
                               part=listing(rows))
        (folder / f"request_{page}.txt").write_text(prompt, encoding="utf-8")
        cache = folder / (f"answer_manual_{page}.json" if a.backend == "manual" else f"answer_{safe}_{page}_{layout_key(tail + rows)}.json")
        if a.backend == "stub":
            answer = stub_answer([r for p in parts[:len(answers)] for r in p["rows"]], rows, not answers)
        elif cache.exists() and not (a.force and a.backend != "manual"):
            answer = parse(cache.read_text(encoding="utf-8-sig"))
        elif a.backend == "manual":
            answer = None
        else:
            images = ([picture(prev)] if prev else []) + [picture(part)]
            raw = (call_openrouter if a.backend == "openrouter" else call_ollama)(a.model, prompt, images)
            answer = parse(raw)
            if answer is None:
                notes.append(f"стр. {page}: ответ модели не JSON: {raw[:150]!r}")
            else:
                cache.write_text(json.dumps(answer, ensure_ascii=False), encoding="utf-8")
        if answer is None and a.backend == "manual":
            print(f"  {folder.name}: нет ответа для стр. {page} (запрос в request_{page}.txt)")
            return
        answer = check(answer or {}, rows, prev["rows"] if prev else [], notes, page)
        new_header = [rows[i] for i in answer["header_rows"]]
        header = new_header or header
        answers.append(answer)
        prev = part
    body, records, lost = assemble(parts, answers)
    if lost:
        notes.append(f"не попали в результат ячейки: {lost}")
    head = [parts[0]["title"] or "(без названия)", f"страницы: {', '.join(str(p['page']) for p in parts)}; модель: {a.model or 'вручную'}"]
    head += ["ЗАМЕЧАНИЕ: " + n for n in notes]
    (folder / "result.txt").write_text("\n".join(head) + "\n\n" + body, encoding="utf-8-sig")
    (folder / "result.json").write_text(json.dumps({"title": parts[0]["title"], "pages": [p["page"] for p in parts], "records": records,
                                                    "notes": notes}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  {folder.name}: строк {len(records)}, склеек {sum(len(x['glue']) for x in answers)}, замечаний {len(notes)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("book", help="папка work/tables_json/<книга>")
    ap.add_argument("--tables", help="части имён папок через запятую, например p189-191,p185-186 (по умолчанию все)")
    ap.add_argument("--backend", choices=list(MODELS), default="openrouter")
    ap.add_argument("--model")
    ap.add_argument("--force", action="store_true", help="спросить модель заново, не брать сохранённые ответы")
    ap.add_argument("--breaks", action="store_true", help="только таблицы с разрывами; собрать их в tables_s_razryvami.txt")
    a = ap.parse_args()
    a.model = a.model or MODELS[a.backend]
    wanted = [x.strip() for x in a.tables.split(",")] if a.tables else None
    folders = [d for d in sorted((Path(a.book) / "tables").iterdir()) if not wanted or any(d.name.endswith(w) for w in wanted)]
    if a.breaks:
        folders = [d for d in folders if re.search(r"_p\d+-\d+$", d.name)]
    if not folders:
        sys.exit("Таблицы не найдены: сначала запустите join_tables.py и проверьте --tables.")
    for folder in folders:
        restore(folder, a)
    if a.breaks:
        texts = [(f / "result.txt").read_text(encoding="utf-8-sig") for f in folders if (f / "result.txt").exists()]
        (Path(a.book) / "tables_s_razryvami.txt").write_text(("\n\n" + "=" * 70 + "\n\n").join(texts), encoding="utf-8-sig")


if __name__ == "__main__":
    main()
