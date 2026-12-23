"""Ручные правки книги: хранятся отдельно от результата и накладываются при каждой сборке, поэтому пересборка их не теряет.

work/pipeline/<книга>/edits.json:
    objects  {ключ объекта: {title, text | rows, notes, bbox, deleted, base}}   таблица или картинка целиком
    manual   {id: {type, page, bbox, title, text | rows}}                       область, добавленная вручную (T9xx / F9xx)
    chunks   {hash: {text | deleted, base}}                                     текстовый чанк; hash — от текста до правки
    reviews  {hash итогового текста: {status, author, at, comment}}             проверка человеком; изменился текст — проверка снимается
work/pipeline/<книга>/history.jsonl — журнал: кто, когда, что было и что стало (только дописывается)."""
import datetime, hashlib, json, os, re, tempfile
from pathlib import Path

EMPTY = {"objects": {}, "manual": {}, "chunks": {}, "reviews": {}}


def sha(t):
    return hashlib.sha1(t.encode("utf-8")).hexdigest()[:16]


def write_json(path, data):
    """Запись через временный файл: при сбое старый файл остаётся целым."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def load(out):
    p = Path(out) / "edits.json"
    return {**{k: dict(v) for k, v in EMPTY.items()}, **(json.loads(p.read_text(encoding="utf-8")) if p.exists() else {})}


def save(out, E):
    write_json(Path(out) / "edits.json", E)


def log(out, author, action, target, before=None, after=None, **extra):
    rec = {"id": hashlib.sha1(os.urandom(8)).hexdigest()[:12], "at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "author": author, "action": action, "target": target, "before": before, "after": after, **extra}
    with open(Path(out) / "history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def history(out):
    p = Path(out) / "history.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def object_keys(objs, exclude):
    """id -> устойчивый ключ «тип@страница@место»: номера T012/F007 при новом разборе могут сдвинуться, место на странице — нет."""
    box = {m.strip("[]"): (p + 1, b) for p, lst in exclude.items() for b, m in lst if m}
    return {i: f"{o['type']}@{box[i][0]}@{round(box[i][1][0] / 6)},{round(box[i][1][1] / 6)}" for i, o in objs.items() if i in box}


def table_md(rows):
    return "\n".join("| " + " | ".join(c or "(пусто)" for c in r) + " |" for r in rows)


def _fill(o, e):
    if "title" in e:
        o["title"] = e["title"]
        if o["type"] == "figure":
            o["caption"] = e["title"]
    if o["type"] == "table":
        if "notes" in e:
            o["notes"] = e["notes"]
        if "rows" in e:
            o["rows"] = e["rows"]
        o["text"] = table_md(o["rows"]) + ("\n" + "\n".join(o["notes"]) if o["notes"] else "")
    elif "text" in e:
        o["text"] = e["text"]
    if e.get("file"):
        o["file"] = e["file"]
    o["edited"] = True


def apply_objects(objs, exclude, E):
    """Правки таблиц и картинок до сборки текста: содержание, рамка на странице, удаление, области, добавленные вручную."""
    keys = object_keys(objs, exclude)
    for oid, o in list(objs.items()):
        o["key"] = keys.get(oid, "")
        o["base"] = sha(o["title"] + "\n" + o["text"])
        e = E["objects"].get(o["key"])
        if not e:
            continue
        if e.get("deleted"):                                       # «это не таблица»: область снова становится обычным текстом
            del objs[oid]
            rest = {(p, *map(float, b)) for p, b in o.get("parts", [])}   # продолжения таблицы на следующих страницах
            for p in exclude:
                exclude[p] = [(b, m) for b, m in exclude[p] if m != f"[[{oid}]]" and not (m is None and (p + 1, *map(float, b)) in rest)]
            continue
        if e.get("bbox"):
            for p in exclude:
                exclude[p] = [(e["bbox"] if m == f"[[{oid}]]" else b, m) for b, m in exclude[p]]
            o["box"] = [o["pages"][0], e["bbox"]]
        if e.keys() & {"title", "text", "rows", "notes", "file"}:
            _fill(o, e)
        o["stale"] = bool(e.get("base") and e["base"] != o["base"])
    for oid, m in E["manual"].items():
        o = {"id": oid, "type": m["type"], "kind": "manual", "title": "", "caption": "", "notes": [], "problems": [], "rows": [], "text": "",
             "pages": [m["page"]], "key": oid, "base": "", "manual": True, "file": m.get("file"), "box": [m["page"], m["bbox"]]}
        _fill(o, m)
        objs[oid] = o
        exclude.setdefault(m["page"] - 1, []).append((m["bbox"], f"[[{oid}]]"))


def _loose(text):
    return r"\s+".join(re.escape(w) for w in text.split())


def apply_chunks(chunks, sects, E):
    """Правки текстовых чанков: по hash исходного текста. То же исправление вносится в полный текст раздела.
    -> список hash правок, для которых чанка больше нет (исходный текст изменился)."""
    seen, used, out = {}, set(), []
    by_id = {s["id"]: s for s in sects}
    for c in chunks:
        h = sha(c["path"] + "\n" + c["text"])
        seen[h] = seen.get(h, 0) + 1
        c["hash"] = h if seen[h] == 1 else f"{h}-{seen[h]}"
        e = E["chunks"].get(c["hash"]) if c["type"] == "text" else None
        if e:
            used.add(c["hash"])
            head, _, body = c["text"].partition("\n\n")
            new = "" if e.get("deleted") else e["text"]
            s = by_id[c["section"]]
            s["text"] = re.sub(_loose(body), lambda m: new, s["text"], count=1)
            if e.get("deleted"):
                continue
            c["orig"], c["text"], c["edited"] = c["text"], head + "\n\n" + new, True
        out.append(c)
    chunks[:] = out
    return [h for h in E["chunks"] if h not in used]


def review_of(E, text):
    return E["reviews"].get(sha(text))
