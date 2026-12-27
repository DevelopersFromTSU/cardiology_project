"""Сборка книги: разделы + таблицы + картинки -> дерево, крупные чанки (разделы), мелкие чанки, объекты.

Запуск (после run_book.py):  python scripts/pipeline/assemble_book.py "<книга>.pdf"
Берёт work/pipeline/<книга>/{grid,tables,figures}.json, пишет work/pipeline/<книга>/final/:
    sections.jsonl   разделы (глава, подглава): путь, страницы и весь текст раздела подряд, от его заголовка до следующего;
                     на месте таблицы или картинки стоит строка-ссылка «[Таблица T003 ...]» / «[Рисунок F007 ...]»
    chunks.jsonl     мелкие чанки для поиска (~800 знаков, по предложениям), каждый с заголовком своего раздела и ссылкой на раздел;
                     плюс по одному чанку на каждую таблицу и картинку
    objects.jsonl    таблицы и картинки целиком: полный текст, страницы, файл картинки
    tree.json        дерево оглавления с подузлами и резюме (tree.py)
    layout.json      рамки чанков, заголовков, таблиц и картинок на страницах PDF (layout.py)
    quality.json     оценка каждого чанка и причины усомниться (quality.py)
Ручные правки (edits.json, их пишет интерфейс) накладываются при каждой сборке.
Как таблицы и картинки находят своё место: в sections.page_lines на месте их области в тексте PDF ставится метка [[T003]]/[[F007]],
текст внутри области в раздел не попадает (иначе он дублировался бы мусором из ячеек)."""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/pipeline"))
import edits, layout, quality, sections, tree

CHILD_TARGET = 800      # знаков в мелком чанке (по границам предложений и строк списков)
OBJ_TARGET = 1200       # знаков в чанке таблицы или рисунка (по строкам); полный текст объекта всегда в objects.jsonl
GRADE = r"(?:ЕОК|ЕОАГ|УУР|УДД|\(УУР)"     # уровень доказательности остаётся с рекомендацией: перед ним не режем
MARK = re.compile(r"\[\[([TF]\d{3})\]\]")


def table_md(t):
    return "\n".join("| " + " | ".join(c or "(пусто)" for c in r) + " |" for r in t["rows"])


def load(out):
    rd = lambda n: json.loads((out / n).read_text(encoding="utf-8")) if (out / n).exists() else []
    return rd("grid.json"), rd("tables.json"), rd("figures.json")


MISSING = re.compile(r"\n*(?:Не вошло в описание \(текст на картинке\)|Текст на картинке, не вошедший в описание): ([^\n]*)\s*$")


def clean_missing(text, f):
    """Служебная строка «Не вошло в описание …» не нужна в итоге: текст, уже стоящий в названии рисунка, убираем, остальной оставляем без подписи."""
    m = MISSING.search(text)
    if not m:
        return text
    have = " ".join([f.get("title") or "", f.get("caption") or "", text[:m.start()]]).lower()
    extra = [x.strip() for x in m.group(1).split(";") if x.strip() and x.strip().lower() not in have]
    return text[:m.start()].rstrip() + ("\n" + "\n".join(extra) if extra else "")


def build_objects(grid, tables, figures):
    """-> (objects {id: запись}, exclude {страница: [(рамка, метка|None)]})."""
    objs, exclude = {}, {}
    for t in tables:
        oid = t.get("id") or f"T{t['n']:03d}"
        parts = grid[t["n"] - 1]["parts"]
        for j, part in enumerate(parts):
            exclude.setdefault(part["page"] - 1, []).append((part["bbox"], f"[[{oid}]]" if j == 0 else None))
        objs[oid] = {"id": oid, "type": "table", "title": t["title"], "pages": t["pages"], "notes": t["notes"], "problems": t.get("problems", []), "parts": [(p["page"], p["bbox"]) for p in parts],
                     "rows": t["rows"], "text": (table_md(t) + ("\n" + "\n".join(t["notes"]) if t["notes"] else "")).replace("\xad ", "– ")}
    k = 0
    for f in figures:
        if f.get("skipped"):
            continue
        k += 1
        oid = f.get("id") or f"F{k:03d}"
        box = f.get("bbox") or f["rect"]
        exclude.setdefault(f["page"] - 1, []).append((box, f"[[{oid}]]"))
        objs[oid] = {"id": oid, "type": "figure", "kind": f.get("kind"), "title": f.get("title") or "", "caption": f.get("caption") or "",
                     "pages": [f["page"]], "file": f.get("file"), "text": "\n".join([clean_missing(f.get("text") or "", f)] + (f.get("notes") or [])).replace("\xad ", "– "), "by": f.get("by"), "error": f.get("error"),
                     "blocks": f.get("blocks"), "restored": (f.get("review") or {}).get("restored"),
                     "doubts": f.get("doubts") or []}
    return objs, exclude


def apply_fixes(objs, path):
    """Ручные правки описаний рисунков, проверенных глазами: <книга>/figure_fixes.json = {файл картинки: [[было, стало], ...]}.
    Ключ — имя файла картинки или id объекта (для таблиц без картинки).
    Модель ошибается в одних и тех же местах; правка не теряется при пересборке, а если строки «было» уже нет — печатается предупреждение.
    Описание считается исправленным человеком (fixed: сомнения разбора не показываются), только если легли все правки текста.
    Правка одного названия описание не проверяет, а правки, написанные для другого описания (картинку прочитали заново,
    например локально кодом вместо Gemini), ложатся частично — тогда сомнения разбора остаются."""
    if not path.exists():
        return
    fixes = json.loads(path.read_text(encoding="utf-8"))
    for o in objs.values():
        text_fixes = applied = 0
        for old, new in fixes.get(str(o.get("file") or "").split("/")[-1], []) + fixes.get(o["id"], []):
            if old == "__title__":                          # название, которого на самой картинке нет (стоит на странице над ней)
                o["title"] = o["caption"] = new
                continue
            text_fixes += 1
            if old in o["text"]:
                o["text"] = o["text"].replace(old, new)
                applied += 1
            elif new in o["text"]:
                applied += 1
            else:
                print(f"  ручная правка не легла: {o['id']} «{old[:60]}»")
        if text_fixes and applied == text_fixes:
            o["fixed"] = True


def mark_checked(objs, path):
    """<книга>/figures_checked.json = {файл картинки: хеш описания}: описание сверено с картинкой глазами.
    Если картинку прочитали заново и описание вышло другим, она снова считается непроверенной."""
    ok = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for o in objs.values():
        if o["type"] == "figure":
            o["checked"] = ok.get(str(o.get("file") or "").split("/")[-1]) == quality.text_hash(o["text"])


def obj_title(o):
    if o["type"] == "table":
        return f"Таблица {o['id']}: {o['title'] or 'без названия'} (стр. {', '.join(map(str, o['pages']))})"
    name = (f"{o['caption']} — {o['title']}" if o["caption"] and o["title"] and o["title"].lower() not in o["caption"].lower() else o["caption"] or o["title"]) or {"flowchart": "блок-схема", "matrix": "матрица или шкала", "infographic": "инфографика"}.get(o["kind"], "рисунок")
    return f"Рисунок {o['id']}: {name} (стр. {o['pages'][0]})"


def obj_block(o):
    """Объект целиком, как он встаёт в текст раздела."""
    return f"[{obj_title(o)}]\n{o['text']}"


def hard_split(text, size):
    """Длинный кусок без точек -> куски <= size по пунктам списка («- », «•»), предложениям, затем по «;», «,», «—»."""
    if len(text) <= size:
        return [text]
    for pat in (r"(?<=[.!?])\s+(?=[А-ЯЁA-Z])(?!" + GRADE + r")|\s(?=[-–•●○■▪◦➢✓]\s)", r"(?<=[;:])\s+", r"(?<=,)\s+(?!" + GRADE + r")|\s(?=[—–]\s)"):
        parts = [x for x in re.split(pat, text) if x.strip()]
        if len(parts) > 1:
            out, cur = [], ""
            for x in parts:
                if cur and len(cur) + len(x) + 1 > size:
                    out.append(cur); cur = x
                else:
                    cur = (cur + " " + x).strip()
            if cur:
                out.append(cur)
            if all(len(x) <= size for x in out):
                return out
            return [y for x in out for y in hard_split(x, size)]
    return [text[i:i + size] for i in range(0, len(text), size)]


def row_lines(row, limit):
    """Строка таблицы -> одна или несколько строк <= limit знаков: длинная ячейка режется, остальные короткие ячейки повторяются в каждом куске."""
    cells = [c or "(пусто)" for c in row]
    line = "| " + " | ".join(cells) + " |"
    if len(line) <= limit:
        return [line]
    out = []
    for k, c in enumerate(cells):
        if len(c) <= limit * 0.4:
            continue
        rest = sum(len(x) for j, x in enumerate(cells) if j != k and len(x) <= limit * 0.4)
        pieces = hard_split(c, max(300, int(limit * 0.8) - rest))
        for n, piece in enumerate(pieces, 1):
            shown = [(x if len(x) <= limit * 0.4 else "…") if j != k else (piece if n == 1 else f"(продолжение) {piece}") for j, x in enumerate(cells)]
            out.append("| " + " | ".join(shown) + " |")
    return out


PM = re.compile(r"⟦p(\d+)⟧\s*")


def page_fields(p0, p1):
    return {"page": p0, **({"page_end": p1} if p1 != p0 else {})}


def row_pages_for(t, grid, joints):
    """Страницы каждой строки склеенной таблицы: [[с, по], ...]; строка, склеенная через разрыв страницы, получает обе."""
    parts = grid[t["n"] - 1]["parts"]
    rp = [[parts[0]["page"]] * 2 for _ in parts[0]["rows"]]
    for pa, pb in zip(parts, parts[1:]):
        j = joints.get((t["n"], pa["page"], pb["page"])) or {}
        ans = j.get("answer", "new_row")                     # mixed: первая строка Б остаётся отдельной строкой, как new_row
        nb = len(pb["rows"]) - j.get("header_rows", 0)        # повторённая шапка при склейке выброшена
        if ans == "split" and rp:
            rp[-1][1] = pb["page"]
            rp += [[pb["page"]] * 2 for _ in range(nb - 1)]
        else:
            rp += [[pb["page"]] * 2 for _ in range(nb)]
    if len(rp) == len(t["rows"]) + 1:        # название напечатано первой строкой таблицы и снято
        rp = rp[1:]
    if len(rp) != len(t["rows"]):
        rp = [[t["pages"][0], t["pages"][-1]]] * len(t["rows"])
    return rp


def split_object(o, sec_title, target=OBJ_TARGET):
    """Таблица/рисунок -> чанки: таблица по строкам (первая строка повторяется), рисунок по строкам описания.
    В каждом чанке: заголовок раздела, название объекта, номер части и ссылка на полный текст.
    -> ([(текст, страница_с, страница_по)], число частей)"""
    last = o["pages"][-1]
    if o["type"] == "table":
        rp = o.get("row_pages") or [[o["pages"][0], last]] * len(o["rows"])
        head_row = "| " + " | ".join(c or "(пусто)" for c in o["rows"][0]) + " |" if o["rows"] else ""
        lines = [(ln, *rp[i]) for i, r in enumerate(o["rows"]) if i for ln in row_lines(r, target)] + [(n, last, last) for n in (o.get("notes") or [])]
        head_pg = tuple(rp[0]) if o["rows"] else (last, last)
    else:
        head_row, head_pg = "", (o["pages"][0], o["pages"][0])
        lines = [(x, o["pages"][0], o["pages"][0]) for x in o["text"].split("\n") if x.strip()]
    parts, cur, size = [], [], 0
    for k, ln in enumerate(lines):
        if cur and size + len(ln[0]) > target:
            parts.append(cur); cur, size = [], 0
        cur.append((*ln, k)); size += len(ln[0]) + 1
    if cur or not parts:
        parts.append(cur)
    intro = []
    if o["type"] != "table":                       # шапка рисунка: строки до первого пункта списка (названия строк и колонок, единицы)
        for x in lines:
            if x[0].startswith((" ", "- ", "•")) or sum(len(y) + 1 for y in intro) + len(x[0]) > 500:
                break
            intro.append(x[0])
    out = []
    for i, ps in enumerate(parts, 1):
        tag = f" — часть {i} из {len(parts)}" if len(parts) > 1 else ""
        ctx = []
        if i > 1 and o["type"] != "table" and ps:
            first = lines[ps[0][3]][0]             # заголовки пунктов выше по вложенности, к которым относится первая строка части
            need = len(first) - len(first.lstrip())
            for j in range(ps[0][3] - 1, -1, -1):
                t = lines[j][0]
                ind = len(t) - len(t.lstrip())
                if ind < need:
                    ctx.insert(0, t); need = ind
                if need == 0:
                    break
            ctx = [x for x in intro if x not in ctx] + ctx
        rows = ([head_row] if head_row else []) + ctx + [x[0] for x in ps]
        p0, p1 = (min(x[1] for x in ps), max(x[2] for x in ps)) if ps else head_pg
        out.append((f"{sec_title}\n\n{obj_title(o)}{tag}; полный текст — объект {o['id']}\n" + "\n".join(rows), p0, p1))
    return out, len(parts)


def sentences(text):
    """Текст -> единицы: строки (списки, метки) и предложения внутри длинных строк."""
    units = []
    for ln in text.split("\n"):
        ln = ln.strip()
        if not ln:
            continue
        if len(PM.sub("", ln)) <= CHILD_TARGET:
            units.append(ln)
        else:
            units += [x for x in re.split(r"(?<=[.!?;])\s+(?=[А-ЯЁA-Z•●○■▪◦➢✓\d(«⟦])(?!" + GRADE + ")", ln) if x.strip()]
    merged = []
    for u in units:                                  # отдельная строка с уровнем доказательности относится к пункту выше
        if merged and re.match(r"^[•\-–\s]*" + GRADE, PM.sub("", u)) and not MARK.search(merged[-1]):
            merged[-1] += " " + u
        else:
            merged.append(u)
    return [y for u in merged for y in hard_split(u, int(1.5 * CHILD_TARGET))]


def annotate(units, state):
    """Единицы с метками страниц -> [(чистый текст, страница начала, страница конца)] и страница на конце."""
    out = []
    for u in units:
        ms = list(PM.finditer(u))
        p0 = state
        if ms and not PM.sub("", u[:ms[0].start()]).strip():
            p0 = int(ms[0].group(1))
        if ms:
            state = int(ms[-1].group(1))
        clean = PM.sub("", u).strip()
        if clean:
            out.append((clean, p0, state))
    return out, state


def pack(units):
    """Жадная упаковка единиц до CHILD_TARGET знаков; одно последнее предложение (<= 200 знаков) повторяется в начале следующего чанка.
    -> [(текст, страница_с, страница_по)]"""
    out, cur, size = [], [], 0
    emit = lambda: out.append(("\n".join(t for t, _, _ in cur), cur[0][1], cur[-1][2]))
    for u in units:
        if cur and size + len(u[0]) > CHILD_TARGET:
            emit()
            tail = cur[-1] if len(cur[-1][0]) <= 200 and not MARK.search(cur[-1][0]) else None
            cur, size = ([tail] if tail else []), (len(tail[0]) if tail else 0)
        cur.append(u); size += len(u[0]) + 1
    if cur and (len(cur) > 1 or not out or cur[0][0] != out[-1][0].split("\n")[-1]):
        emit()
    return out


def chunk_text(seg, state, chunker="rules", cache=None):
    """Кусок текста раздела (без таблиц и картинок) -> ([(текст, страница_с, страница_по)], страница на конце)."""
    seg = seg.strip()
    if not seg:
        return [], state
    if chunker == "gemini" and len(PM.sub("", seg)) > 1.5 * CHILD_TARGET:      # короткие куски модели не нужны
        from chunk_llm import llm_chunks
        pieces = llm_chunks(seg, sentences, cache)
        if pieces:
            res, st = [], state
            for p_ in pieces:
                if len(PM.sub("", p_)) > 1800:
                    a, st = annotate(sentences(p_), st); res += pack(a)
                else:
                    a, st = annotate([p_], st); res += a
            return res, st
    ann, new_state = annotate(sentences(seg), state)
    return pack(ann), new_state


def assemble(pdf, out=None, chunker="rules"):
    pdf = str(pdf)
    book = Path(pdf).stem
    out = Path(out) if out else ROOT / "work/pipeline" / book
    grid, tables, figures = load(out)
    cache_path = out / "chunk_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    objs, exclude = build_objects(grid, tables, figures)
    apply_fixes(objs, out / "figure_fixes.json")
    mark_checked(objs, out / "figures_checked.json")
    E = edits.load(out)
    edits.apply_objects(objs, exclude, E)
    joints = {(j["table"], *j["pages"]): j for j in (json.loads((out / "joints.json").read_text(encoding="utf-8")) if (out / "joints.json").exists() else [])}
    for t in tables:
        o = objs.get(t.get("id") or f"T{t['n']:03d}")
        if o:
            rp = row_pages_for(t, grid, joints)
            o["row_pages"] = rp if len(rp) == len(o["rows"]) else None      # строки добавлены или убраны вручную: страницы по таблице целиком
            o["split_joint"] = any(k[0] == t["n"] and v["answer"] == "split" for k, v in joints.items())
            o["joint_doubts"] = [{"pages": list(k[1:]), "text": d} for k, v in joints.items() if k[0] == t["n"] for d in v.get("doubt") or []]
    rules_log = json.loads((out / "joint_rules.json").read_text(encoding="utf-8")) if (out / "joint_rules.json").exists() else []
    for x in rules_log:                    # «две разные таблицы», но похоже на одну: сомнение у обеих (конец первой, начало второй)
        if x.get("joined") or not x.get("doubt"):
            continue
        pa, pb = x["pages"]
        for t in tables:
            o = objs.get(t.get("id") or f"T{t['n']:03d}")
            if o and (t["pages"][-1] == pa or t["pages"][0] == pb):
                o.setdefault("joint_doubts", []).extend({"pages": [pa, pb], "text": d} for d in x["doubt"])
    res = sections.build(pdf, exclude=exclude, page_marks=True)
    warn = []
    if not res["sections"]:
        raise SystemExit("оглавление не найдено: разделов нет (нужен запасной путь по нумерации в тексте)")
    # метки -> строки-ссылки; фиксируем, какому разделу принадлежит объект
    placed, owner = set(), {}
    for k, sec in enumerate(res["sections"]):
        for oid in MARK.findall(sec["text"]):
            if oid in objs:
                placed.add(oid); owner[oid] = k
        sec["raw"] = sec["text"]
        sec["text"] = PM.sub("", MARK.sub(lambda m: "\n" + obj_block(objs[m.group(1)]) + "\n" if m.group(1) in objs else "", sec["text"]))
    lost = [o for o in objs if o not in placed]
    if lost:   # метка не попала в текст разделов (страница вне разделов): привязываем по странице, в текст ссылку не вставляем
        stub = [{"n": int(o[1:]), "pages": objs[o]["pages"]} for o in lost if o[0] == "T"]
        sections.attach(res, stub, [{"page": objs[o]["pages"][0], "source": o} for o in lost if o[0] == "F"])
        for k, sec in enumerate(res["sections"]):
            for t in sec.get("tables", []):
                owner.setdefault(f"T{t['n']:03d}", k)
            for f in sec.get("figures", []):
                for o in lost:
                    if o[0] == "F" and objs[o]["pages"][0] == f["page"]:
                        owner.setdefault(o, k)
        warn.append(f"объектов без метки в тексте (привязаны по странице): {', '.join(lost)}")
    sects, chunks = [], []
    for k, sec in enumerate(res["sections"]):
        body = sec["text"].strip()
        mine = [o for o, kk in owner.items() if kk == k]
        if sec["kind"] == "refs" or not body:
            continue
        sid = f"S{k:03d}"
        sects.append({"id": sid, "path": sec["path"], "pages": [sec["page_from"], sec["page_to"]], "text": body})
        raw, placed_here, state = sec.get("raw", body), set(), sec["page_from"]
        spath = " › ".join(sec["path"])
        add = lambda typ, txt, p0, p1, **extra: chunks.append({"id": f"C{len(chunks) + 1:05d}", "section": sid, "path": spath, "type": typ, **extra,
                                                              **page_fields(p0, p1), "text": txt})
        parts_ = MARK.split(raw)
        for n_seg, seg in enumerate(parts_):     # чередуются: текст, id объекта, текст, ...
            if n_seg % 2 == 1 and seg in objs:
                placed_here.add(seg)
                pieces, n = split_object(objs[seg], sec["title"])
                for i, (txt, p0, p1) in enumerate(pieces, 1):
                    add(objs[seg]["type"], txt, p0, p1, object=seg, part=i, parts=n)
            else:
                pieces, state = chunk_text(seg, state, chunker, cache)
                nxt = objs.get(parts_[n_seg + 1]) if n_seg + 1 < len(parts_) else None
                cap = re.sub(r"\W+", "", (nxt or {}).get("caption", "") + (nxt or {}).get("title", "")).lower()
                pieces = [x for x in pieces if not (cap and len(x[0]) <= 300 and re.sub(r"\W+", "", x[0]).lower() in cap)]   # подпись объекта отдельным чанком не нужна
                for txt, p0, p1 in pieces:
                    add("text", sec["title"] + "\n\n" + txt, p0, p1)
        for oid in mine:                                  # объекты без метки в тексте (привязаны по странице) - в конец раздела
            if oid not in placed_here:
                pieces, n = split_object(objs[oid], sec["title"])
                for i, (txt, p0, p1) in enumerate(pieces, 1):
                    add(objs[oid]["type"], txt, p0, p1, object=oid, part=i, parts=n)
    orphans = edits.apply_chunks(chunks, sects, E)
    from abbrev import expand, parse_abbrev            # search_text: текст чанка с расшифровками сокращений (по нему строится вектор); text остаётся как в книге
    abbr = parse_abbrev(sects)
    abbr_sec = next((x["id"] for x in sects if "сокращен" in x["path"][-1].lower()), None)
    for c in chunks:
        if c["section"] != abbr_sec:
            st = expand(c["text"], abbr)
            if st != c["text"]:
                c["search_text"] = st
    for k, s in enumerate(res["sections"]):
        s["id"] = f"S{k:03d}"
    sk = sections.skipped_of(res)
    lay = layout.build(pdf, res["sections"], chunks, objs, exclude, set(sk["front"]) | set(sk["refs"]))
    approx = {f"S{k:03d}" for k, s in enumerate(res["sections"]) if s["approx"]}
    q = quality.build(chunks, objs, lay, approx, layout.table_words(pdf, objs), E)
    for c in chunks:
        if q[c["id"]]["needs_review"]:
            c["needs_review"] = True
        c.pop("orig", None)
    KEEP = ("id", "type", "title", "pages", "text", "file", "key", "base", "kind", "caption", "rows", "notes", "edited", "manual", "stale")
    objects_out = [{k: o[k] for k in KEEP if k in o and o[k] not in (None, "", [], False)} for o in objs.values()]
    fin = out / "final"
    fin.mkdir(exist_ok=True)
    for old in ("parents.jsonl", "children.jsonl", "report.md"):
        (fin / old).unlink(missing_ok=True)
    wr = lambda name, rows: (fin / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    wr("sections.jsonl", sects); wr("chunks.jsonl", chunks); wr("objects.jsonl", objects_out)
    edits.write_json(fin / "tree.json", tree.build(book, sects, chunks, out))
    edits.write_json(fin / "layout.json", lay)
    edits.write_json(fin / "quality.json", {"chunks": q, "orphans": orphans, "warnings": warn})
    cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return fin


if __name__ == "__main__":
    assemble(sys.argv[1], chunker=sys.argv[2] if len(sys.argv) > 2 else "rules")
