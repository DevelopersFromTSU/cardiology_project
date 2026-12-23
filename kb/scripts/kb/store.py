"""Книги базы знаний: чтение разметки и правки с историей. Каждая правка: запись в edits.json -> пересборка книги -> обновление точек Qdrant -> строка в history.jsonl.
Если пересборка не удалась, правка отменяется целиком."""
import _env
import hashlib, json, os, re, threading, unicodedata
from datetime import datetime, timezone
from pathlib import Path

import pymupdf

import assemble_book, edits, quality, tree, vectors
from _env import BOOKS, KB

LOCK = threading.RLock()                 # сборка пользуется общими таблицами sections.*, поэтому правки идут по одной
PDFS = KB / "pdf"
nfc = lambda s: unicodedata.normalize("NFC", s)
now = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")


class Bad(Exception):
    def __init__(self, text, code=400):
        super().__init__(text); self.code = code


def bid(name):
    return hashlib.sha1(nfc(name).encode("utf-8")).hexdigest()[:10]


def _dirs():
    return {bid(d.name): d for d in sorted(BOOKS.iterdir()) if d.is_dir()} if BOOKS.exists() else {}


def book_dir(i):
    d = _dirs().get(i)
    if not d:
        raise Bad("книга не найдена", 404)
    return d


_pdf = {}


def pdf_of(name):
    name = nfc(name)
    if name not in _pdf or not _pdf[name].exists():
        _pdf.pop(name, None)
        for d in [PDFS, _env.ROOT.parent / "pipeline/data"] + [Path(x) for x in os.environ.get("KB_PDF_DIRS", "").split(";") if x.strip()]:
            for f in (d.glob("*.pdf") if d.is_dir() else ()):
                _pdf.setdefault(nfc(f.stem), f)
    if name not in _pdf:
        raise Bad(f"не найден исходный PDF «{name}»: добавьте его папку в KB_PDF_DIRS (.env.kb)", 404)
    return _pdf[name]


_files = {}


def read(d, name, default=None):
    """final/<name> с памятью: файл перечитывается, только если изменился."""
    p = d / "final" / name
    if not p.exists():
        if default is None:
            raise Bad("книга ещё не собрана", 409)
        return default
    key = (str(p), p.stat().st_mtime_ns)
    if key not in _files:
        for k in [k for k in _files if k[0] == key[0]]:
            _files.pop(k, None)
        t = p.read_text(encoding="utf-8")
        _files[key] = [json.loads(l) for l in t.splitlines() if l.strip()] if name.endswith("l") else json.loads(t)
    return _files[key]


def summary(i, d):
    out = {"id": i, "title": nfc(d.name), "ready": (d / "final/quality.json").exists()}
    try:
        pdf_of(d.name); out["pdf"] = True
    except Bad:
        out["pdf"] = False
    if out["ready"]:
        q, ch, t = read(d, "quality.json"), read(d, "chunks.jsonl"), read(d, "tree.json")
        out.update(pages=len(read(d, "layout.json")["pages"]), chunks=len(ch), needsReview=sum(x["needs_review"] for x in q["chunks"].values()),
                   reviewed=sum(bool(x["review"]) for x in q["chunks"].values()), edited=sum(bool(c.get("edited")) for c in ch),
                   tables=len({c["object"] for c in ch if c["type"] == "table"}), figures=len({c["object"] for c in ch if c["type"] == "figure"}),
                   nodes=len(t["nodes"]), summaries=sum(bool(n["summary"]) for n in t["nodes"]), orphans=len(q["orphans"]))
    return out


def books():
    return [summary(i, d) for i, d in _dirs().items()]


# ---------------------------------------------------------------- чтение
def chunk_view(c, q, full=False):
    x = q["chunks"][c["id"]]
    out = {k: c.get(k) for k in ("id", "section", "path", "type", "page", "object", "part", "parts", "hash")}
    out.update(pageEnd=c.get("page_end", c["page"]), edited=bool(c.get("edited")), needsReview=x["needs_review"], score=x["score"], reasons=x["reasons"], review=x["review"],
               text=c["text"] if full else c["text"].partition("\n\n")[2][:220])
    if full:
        out["searchText"] = c.get("search_text", c["text"])
    return out


def chunks(i, page=None, section=None, only=None, code=None, q="", typ=None):
    d = book_dir(i); Q = read(d, "quality.json")
    words = q.lower().split()
    out = []
    for c in read(d, "chunks.jsonl"):
        x = Q["chunks"][c["id"]]
        if page and not c["page"] <= page <= c.get("page_end", c["page"]):
            continue
        if section and c["section"] != section or typ and c["type"] != typ or code and not any(r["code"] == code for r in x["reasons"]):
            continue
        if only == "review" and not x["needs_review"] or only == "edited" and not c.get("edited") or only == "checked" and not x["review"]:
            continue
        if words and not all(w in c["text"].lower() or w == c["id"].lower() for w in words):
            continue
        out.append(chunk_view(c, Q))
    return out


def reasons(i):
    d = book_dir(i); cnt = {}
    for x in read(d, "quality.json")["chunks"].values():
        for r in {r["code"]: r for r in x["reasons"]}.values():
            e = cnt.setdefault(r["code"], {"code": r["code"], "level": r["level"], "example": r["text"], "count": 0})
            e["count"] += 1
    return sorted(cnt.values(), key=lambda e: ({"error": 0, "warn": 1, "info": 2}[e["level"]], -e["count"]))


def get_chunk(d, cid):
    c = next((c for c in read(d, "chunks.jsonl") if c["id"] == cid), None)
    if not c:
        raise Bad("чанк не найден: книгу могли пересобрать, обновите страницу", 404)
    return c


def chunk(i, cid):
    d = book_dir(i); c = get_chunk(d, cid)
    out = chunk_view(c, read(d, "quality.json"), full=True)
    out["boxes"] = read(d, "layout.json")["chunks"][cid]["boxes"]
    e = edits.load(d)["chunks"].get(c["hash"]) if c.get("hash") else None
    out["original"] = e.get("orig") if e else None
    return out


def vector_point(i, cid):
    """Что реально лежит в Qdrant по этому чанку."""
    d = book_dir(i); c = get_chunk(d, cid); pid = vectors.point_id(nfc(d.name), cid)
    try:
        got = vectors.client().retrieve(vectors.COLLECTION, [pid], with_payload=True, with_vectors=True)
    except Exception as e:
        raise Bad(f"Qdrant не отвечает ({type(e).__name__}): запущен ли контейнер?", 503) from None
    if not got:
        return {"collection": vectors.COLLECTION, "pointId": pid, "found": False}
    v = got[0].vector
    return {"collection": vectors.COLLECTION, "pointId": pid, "found": True, "payload": got[0].payload, "dim": len(v), "vectorHead": [round(x, 4) for x in v[:8]],
            "same": got[0].payload.get("text") == c["text"]}


def page(i, n):
    d = book_dir(i); L, Q = read(d, "layout.json"), read(d, "quality.json")
    if not 1 <= n <= len(L["pages"]):
        raise Bad("нет такой страницы", 404)
    on = lambda boxes: [b[1:] for b in boxes if b[0] == n]
    items = [{"kind": "heading", "id": h["section"], "title": h["title"], "level": h["level"], "boxes": on(h["boxes"])} for h in L["headings"] if on(h["boxes"])]
    objs = {o["id"]: o for o in read(d, "objects.jsonl")}
    for oid, bs in L["objects"].items():
        if on(bs) and oid in objs:
            o = objs[oid]
            items.append({"kind": o["type"], "id": oid, "title": o.get("title") or o.get("caption") or "", "boxes": on(bs), "edited": bool(o.get("edited")), "manual": bool(o.get("manual"))})
    chs = []
    for c in read(d, "chunks.jsonl"):
        b = on(L["chunks"][c["id"]]["boxes"])
        if b or c["page"] <= n <= c.get("page_end", c["page"]):
            chs.append({**chunk_view(c, Q), "boxes": b if c["type"] == "text" else []})
    return {"page": n, "pages": len(L["pages"]), "size": L["pages"][n - 1], "skipped": n in L["skipped"], "items": items, "chunks": chs,
            "lost": [{"text": x["text"], "box": x["box"]} for x in L["lost"] if x["page"] == n]}


def page_png(i, n, dpi=130):
    d = book_dir(i); pdf = pdf_of(d.name)
    f = KB / "pages" / f"{i}_{n}_{dpi}.png"
    if not f.exists() or f.stat().st_mtime < pdf.stat().st_mtime:
        f.parent.mkdir(exist_ok=True)
        with pymupdf.open(pdf) as doc:
            if not 1 <= n <= len(doc):
                raise Bad("нет такой страницы", 404)
            tmp = f.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_bytes(doc[n - 1].get_pixmap(dpi=dpi).tobytes("png")); os.replace(tmp, f)
    return f


def obj(i, oid):
    d = book_dir(i)
    o = next((o for o in read(d, "objects.jsonl") if o["id"] == oid), None)
    if not o:
        raise Bad("таблица или картинка не найдена", 404)
    cs = [c["id"] for c in read(d, "chunks.jsonl") if c.get("object") == oid]
    return {**{k: o.get(k) for k in ("id", "type", "title", "caption", "pages", "text", "rows", "notes", "kind", "key", "base")},
            "edited": bool(o.get("edited")), "manual": bool(o.get("manual")), "stale": bool(o.get("stale")), "image": bool(o.get("file")), "chunks": cs, "version": edits.sha((o.get("title") or "") + "\n" + (o.get("text") or "")),
            "boxes": read(d, "layout.json")["objects"].get(oid, [])}


def obj_image(i, oid):
    d = book_dir(i)
    o = next((o for o in read(d, "objects.jsonl") if o["id"] == oid and o.get("file")), None)
    f = (d / o["file"]).resolve() if o else None
    if not f or not f.is_file() or d.resolve() not in f.parents:
        raise Bad("нет картинки", 404)
    return f


def get_tree(i):
    d = book_dir(i); Q = read(d, "quality.json")["chunks"]
    return [{**n, "needsReview": sum(Q[c]["needs_review"] for c in n["chunks"] if c in Q)} for n in read(d, "tree.json")["nodes"]]


def orphans(i):
    """Правки, которым больше не к чему приложиться: исходный текст чанка изменился после другой правки или новой обработки книги."""
    d = book_dir(i); E = edits.load(d)["chunks"]
    return [{"hash": h, **E[h]} for h in read(d, "quality.json")["orphans"] if h in E]


def drop_orphan(i, h, author):
    if h not in read(book_dir(i), "quality.json")["orphans"]:
        raise Bad("правка не найдена", 404)
    return _change(book_dir(i), "chunks", h, None, author, "убрана неприменимая правка", "чанк", page=None)


def history(i, target=None, limit=300):
    return [h for h in reversed(edits.history(book_dir(i))) if not target or h["target"] == target][:limit]


# ---------------------------------------------------------------- правки
def rebuild(d, log=None):
    """Пересборка книги и обновление Qdrant. Qdrant недоступен — правка сохраняется, в ответе предупреждение."""
    assemble_book.assemble(pdf_of(d.name), out=d)
    try:
        return {"synced": True, **vectors.sync(nfc(d.name), read(d, "chunks.jsonl"), read(d, "quality.json")["chunks"], log)}
    except Exception as e:
        return {"synced": False, "warning": f"правка сохранена, но поиск не обновлён: {type(e).__name__}. Проверьте Qdrant и нажмите «Обновить поиск»."}


def _change(d, kind, key, new, author, action, target, **extra):
    """Единственное место, где меняются правки: запись, пересборка, журнал; при ошибке сборки — откат."""
    author = " ".join((author or "").split())[:60]
    if not author:
        raise Bad("укажите имя: оно пишется в историю правок")
    with LOCK:
        E = edits.load(d); old = E[kind].get(key)
        if new is None:
            E[kind].pop(key, None)
        else:
            E[kind][key] = {**new, "author": author, "at": now()}
        if {k: v for k, v in (old or {}).items() if k not in ("author", "at")} == (new or {}):
            return {"synced": True, "updated": 0}
        edits.save(d, E)
        try:
            res = rebuild(d)
        except BaseException:
            if old is None:
                E[kind].pop(key, None)
            else:
                E[kind][key] = old
            edits.save(d, E); assemble_book.assemble(pdf_of(d.name), out=d)
            raise
        edits.log(d, author, action, target, old, E[kind].get(key), kind=kind, key=key, **extra)
        return res


def _fresh(current, seen):
    if seen and seen != current:
        raise Bad("пока вы правили, содержание изменил кто-то ещё. Обновите страницу и повторите правку.", 409)


def edit_chunk(i, cid, author, text=None, delete=False, revert=False, seen=None, comment=""):
    d = book_dir(i)
    with LOCK:
        c = get_chunk(d, cid)
        if c["type"] != "text":
            raise Bad("чанк таблицы или картинки правится через саму таблицу или картинку")
        _fresh(c["text"], seen)
        old = edits.load(d)["chunks"].get(c["hash"])
        body = c["text"].partition("\n\n")[2]
        orig = old["orig"] if old else body
        target = f"чанк {cid}"
        if revert or (text is not None and text.strip() == orig.strip() and not delete):
            res = _change(d, "chunks", c["hash"], None, author, "возврат к исходному", target, page=c["page"], comment=comment)
        elif delete:
            res = _change(d, "chunks", c["hash"], {"deleted": True, "orig": orig, "page": c["page"], "path": c["path"]}, author, "удаление чанка", target, page=c["page"], comment=comment)
        else:
            if not (text or "").strip():
                raise Bad("пустой текст: чтобы убрать чанк, удалите его")
            if re.search(r"⟦|⟧|\[\[|\]\]", text):
                raise Bad("в тексте нельзя использовать [[ ]] и ⟦ ⟧: это служебные метки")
            res = _change(d, "chunks", c["hash"], {"text": text.strip(), "orig": orig, "page": c["page"], "path": c["path"]}, author, "правка текста", target, page=c["page"], comment=comment)
        nc = next((x for x in read(d, "chunks.jsonl") if x.get("hash") == c["hash"]), None)
        return {**res, "chunk": chunk(i, nc["id"]) if nc else None}


def review_chunk(i, cid, author, status, comment=""):
    """status: ok — верно, bad — неверно, none — снять отметку. Без пересборки: меняется только оценка этого текста."""
    d = book_dir(i)
    author = " ".join((author or "").split())[:60]
    if not author:
        raise Bad("укажите имя: оно пишется в историю правок")
    if status not in ("ok", "bad", "none"):
        raise Bad("неизвестная отметка")
    with LOCK:
        c = get_chunk(d, cid); k = edits.sha(c["text"]); E = edits.load(d); old = E["reviews"].get(k)
        if status == "none":
            E["reviews"].pop(k, None)
        else:
            E["reviews"][k] = {"status": status, "comment": comment[:500], "author": author, "at": now()}
        edits.save(d, E)
        edits.log(d, author, {"ok": "проверено: верно", "bad": "отмечено как неверное", "none": "отметка снята"}[status], f"чанк {cid}", old, E["reviews"].get(k),
                  kind="reviews", key=k, page=c["page"], comment=comment)
        res = _refresh_reviews(d, E)
        return {**res, "chunk": chunk(i, cid)}


def _refresh_reviews(d, E):
    Q, cs = json.loads(json.dumps(read(d, "quality.json"))), json.loads(json.dumps(read(d, "chunks.jsonl")))
    for c in cs:
        v = Q["chunks"][c["id"]] = quality.verdict(Q["chunks"][c["id"]]["reasons"], edits.review_of(E, c["text"]))
        c.pop("needs_review", None)
        if v["needs_review"]:
            c["needs_review"] = True
    edits.write_json(d / "final/quality.json", Q)
    tmp = d / "final/chunks.tmp"
    tmp.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cs), encoding="utf-8"); os.replace(tmp, d / "final/chunks.jsonl")
    try:
        return {"synced": True, **vectors.sync(nfc(d.name), cs, Q["chunks"])}
    except Exception as e:
        return {"synced": False, "warning": f"отметка сохранена, но Qdrant не обновлён: {type(e).__name__}"}


def _box(d, n, bbox):
    L = read(d, "layout.json")
    if not 1 <= n <= len(L["pages"]):
        raise Bad("нет такой страницы")
    w, h = L["pages"][n - 1]
    try:
        x0, y0, x1, y1 = [float(v) for v in bbox]
    except (TypeError, ValueError):
        raise Bad("неверная рамка") from None
    x0, x1 = sorted((max(0, min(w, x0)), max(0, min(w, x1)))); y0, y1 = sorted((max(0, min(h, y0)), max(0, min(h, y1))))
    if x1 - x0 < 10 or y1 - y0 < 8:
        raise Bad("рамка слишком маленькая")
    return [round(v, 1) for v in (x0, y0, x1, y1)]


def _rows(rows):
    rows = [[" ".join(str(c or "").split()) for c in r] for r in rows if any(str(c or "").strip() for c in r)]
    if not rows:
        raise Bad("таблица пустая: чтобы убрать её, удалите область")
    return rows


def _crop(d, n, bbox, name):
    with pymupdf.open(pdf_of(d.name)) as doc:
        (d / "figures").mkdir(exist_ok=True)
        (d / "figures" / name).write_bytes(doc[n - 1].get_pixmap(clip=pymupdf.Rect(bbox), dpi=220).tobytes("png"))
    return f"figures/{name}"


def _grid(d, n, bbox):
    """Строки таблицы внутри рамки: линии PDF, а если их нет — строки текста одной колонкой.
    Слово целиком идёт в ту ячейку, где его середина; слова вне сетки становятся отдельными строками, чтобы ничего не пропало."""
    with pymupdf.open(pdf_of(d.name)) as doc:
        clip = pymupdf.Rect(bbox)
        words = [w for w in doc[n - 1].get_text("words", clip=clip) if clip.contains(pymupdf.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))]
        for kw in ({}, {"strategy": "text"}):
            t = doc[n - 1].find_tables(clip=clip, **kw).tables
            if not t:
                continue
            left, rows = list(words), []
            for r in t[0].rows:
                row = []
                for c in r.cells:
                    got = [w for w in left if c and c[0] <= (w[0] + w[2]) / 2 <= c[2] and c[1] <= (w[1] + w[3]) / 2 <= c[3]]
                    left = [w for w in left if w not in got]
                    row.append(" ".join(w[4] for w in got))
                rows.append((r.bbox[1], row))
            rows = [x for x in rows if any(x[1])]
            if len(rows) > 1 and len(rows[0][1]) > 1:
                lines = {}
                for w in left:
                    lines.setdefault(w[5:7], []).append(w)
                rows += [(v[0][1], [" ".join(w[4] for w in v)]) for v in lines.values()]
                return [r for _, r in sorted(rows, key=lambda x: x[0])]
        lines = [" ".join(x.split()) for x in doc[n - 1].get_text("text", clip=clip).splitlines() if x.strip()]
    return [[x] for x in lines] or [["(пусто)"]]


def edit_object(i, oid, author, seen=None, comment="", revert=False, delete=False, **f):
    """f: title, text | rows, notes, bbox + page."""
    d = book_dir(i)
    with LOCK:
        o = obj(i, oid); E = edits.load(d); kind = "manual" if o["manual"] else "objects"; key = o["key"]
        _fresh(o["version"], seen)
        what = "таблица" if o["type"] == "table" else "рисунок"
        old = E[kind].get(key)
        if delete or revert:
            new = None if (revert and kind == "objects") or kind == "manual" else {**(old or {}), "deleted": True, "title": o["title"], "page": o["pages"][0], "bbox": (o["boxes"] or [[0, 0, 0, 0, 0]])[0][1:]}
            act = "возврат к исходному" if revert and kind == "objects" else "удаление области"
        else:
            new = {k: v for k, v in (old or {}).items() if k not in ("author", "at")}
            new.setdefault("base", o["base"])
            if f.get("title") is not None:
                new["title"] = " ".join(f["title"].split())
            if o["type"] == "table":
                if f.get("rows") is not None:
                    new["rows"] = _rows(f["rows"])
                if f.get("notes") is not None:
                    new["notes"] = [x.strip() for x in f["notes"] if x.strip()]
            elif f.get("text") is not None:
                new["text"] = f["text"].strip()
            if any(re.search(r"⟦|⟧|\[\[|\]\]", str(new.get(k, ""))) for k in ("title", "text")):
                raise Bad("в тексте нельзя использовать [[ ]] и ⟦ ⟧: это служебные метки")
            if f.get("bbox"):
                new["bbox"] = _box(d, o["pages"][0], f["bbox"])
                if kind == "manual" and o["type"] == "table" and f.get("rows") is None and old["rows"] == _grid(d, old["page"], old["bbox"]):
                    new["rows"] = _grid(d, old["page"], new["bbox"])       # ячейки руками не правили — читаем их по новой рамке
                if o["type"] == "figure":
                    new["file"] = _crop(d, o["pages"][0], new["bbox"], f"e_{edits.sha(key + str(new['bbox']))}.png")
            act = "правка рамки" if f.get("bbox") and f.get("text") is None and f.get("rows") is None else "правка содержания"
        res = _change(d, kind, key, new, author, act, f"{what} {oid}", page=o["pages"][0], comment=comment)
        o2 = next((x for x in read(d, "objects.jsonl") if x.get("key") == key), None)
        return {**res, "object": obj(i, o2["id"]) if o2 else None}


def add_object(i, author, typ, n, bbox, title="", comment=""):
    d = book_dir(i)
    if typ not in ("table", "figure"):
        raise Bad("область бывает таблицей или картинкой")
    with LOCK:
        box = _box(d, n, bbox); E = edits.load(d); L = "T" if typ == "table" else "F"
        used = set(E["manual"]) | {h["key"] for h in edits.history(d) if h.get("kind") == "manual"}
        k = next(k for k in range(901, 1000) if f"{L}{k}" not in used)
        oid = f"{L}{k}"
        new = {"type": typ, "page": n, "bbox": box, "title": " ".join(title.split())}
        if typ == "table":
            new["rows"], new["notes"] = _grid(d, n, box), []
        else:
            new["text"], new["file"] = "", _crop(d, n, box, f"m_{oid}.png")
        res = _change(d, "manual", oid, new, author, "добавлена область", f"{'таблица' if typ == 'table' else 'рисунок'} {oid}", page=n, comment=comment)
        return {**res, "object": obj(i, oid)}


def set_summary(i, nid, author, text):
    d = book_dir(i)
    with LOCK:
        n = next((n for n in read(d, "tree.json")["nodes"] if n["id"] == nid), None)
        if not n:
            raise Bad("узел не найден", 404)
        p = d / "summaries.json"
        S = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        old = S.get(n["hash"])
        S[n["hash"]] = {"summary": " ".join(text.split()), "by": author, "at": now(), "title": n["title"]}
        edits.write_json(p, S)
        edits.log(d, author, "правка резюме", f"раздел «{n['title'][:80]}»", old, S[n["hash"]], kind="summaries", key=n["hash"], page=(n["pages"] or [None])[0])
        refresh_tree(d)
        return next(x for x in get_tree(i) if x["id"] == nid)


def refresh_tree(d):
    """Подставить новые резюме без пересборки книги."""
    t = json.loads(json.dumps(read(d, "tree.json"))); p = d / "summaries.json"
    S = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    for n in t["nodes"]:
        n["summary"] = (S.get(n["hash"]) or {}).get("summary")
    edits.write_json(d / "final/tree.json", t)


def undo(i, hid, author):
    """Отмена записи журнала: возвращается то, что было до неё. Сама отмена тоже попадает в журнал."""
    d = book_dir(i)
    with LOCK:
        h = next((h for h in edits.history(d) if h["id"] == hid), None)
        if not h or not h.get("kind"):
            raise Bad("запись истории не найдена", 404)
        if h["kind"] == "summaries":
            p = d / "summaries.json"; S = json.loads(p.read_text(encoding="utf-8")); cur = S.get(h["key"])
        else:
            E = edits.load(d); cur = E[h["kind"]].get(h["key"])
        if cur != h["after"]:
            raise Bad("после этой правки были другие: отмените сначала их", 409)
        if h["kind"] == "summaries":
            S.pop(h["key"], None) if h["before"] is None else S.__setitem__(h["key"], h["before"])
            edits.write_json(p, S); refresh_tree(d)
        elif h["kind"] == "reviews":
            E["reviews"].pop(h["key"], None) if h["before"] is None else E["reviews"].__setitem__(h["key"], h["before"])
            edits.save(d, E); _refresh_reviews(d, E)
        else:
            old = {k: v for k, v in h["before"].items() if k not in ("author", "at")} if h["before"] else None
            return _change(d, h["kind"], h["key"], old, author, "отмена: " + h["action"], h["target"], page=h.get("page"))
        edits.log(d, author, "отмена: " + h["action"], h["target"], h["after"], h["before"], kind=h["kind"], key=h["key"], page=h.get("page"))
        return {"synced": True}


# ---------------------------------------------------------------- загрузка
def add_pdf(filename, data):
    """Проверяет, что PDF того же вида, что и прежние книги (текстовый слой и оглавление), и кладёт его в work/kb/pdf."""
    name = nfc(re.sub(r"\s+", " ", re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", Path(filename).stem)).strip(" ."))[:120]
    if not name:
        raise Bad("у файла пустое имя")
    if not data.startswith(b"%PDF"):
        raise Bad("это не PDF")
    if bid(name) in _dirs():
        raise Bad(f"книга «{name}» уже есть в базе. Переименуйте файл, если это другая книга.", 409)
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception:
        raise Bad("PDF повреждён: не открывается") from None
    if doc.needs_pass:
        raise Bad("PDF защищён паролем")
    empty = sum(len(p.get_text().strip()) < 50 for p in doc)
    if empty > 0.3 * len(doc):
        raise Bad(f"похоже на скан: на {empty} из {len(doc)} страниц нет текста. Нужен PDF с текстовым слоем.")
    PDFS.mkdir(parents=True, exist_ok=True)
    f = PDFS / f"{name}.pdf"
    f.write_bytes(data)
    import sections
    with LOCK:
        items, _ = sections.parse_toc(pymupdf.open(f))
    if len(items) < 5:
        f.unlink()
        raise Bad("не найдено оглавление: конвейер делит книгу на разделы по нему")
    _pdf[name] = f              # загруженный файл важнее одноимённого из KB_PDF_DIRS
    (BOOKS / name).mkdir(parents=True, exist_ok=True)
    return {"id": bid(name), "title": name, "pages": len(doc), "tocItems": len(items)}
