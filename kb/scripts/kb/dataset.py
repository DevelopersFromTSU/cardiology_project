"""Набор для детектора RF-DETR (data/dataset): просмотр, правка рамок, новые картинки, обучение.

Проверочная часть (split = val) неизменна: по ней сравниваются версии модели, поэтому правка и удаление в ней запрещены.
Удалённые картинки не стираются, а переносятся в work/kb/dataset_trash. Журнал — work/kb/dataset_history.jsonl."""
import _env
import csv, hashlib, io, json, os, re, shutil, threading

from PIL import Image

import edits, jobs, llm, store, vectors
from _env import DATASET as DS, KB, ROOT
from store import Bad

TYPES = {"flowchart": "Схема", "table": "Таблица картинкой", "score2": "Шкала SCORE2", "stepwise": "Ступени лечения", "infographic": "Инфографика"}
LOCK = threading.RLock()
FIELDS = ["file", "type", "source", "split", "license", "boxes", "w", "h", "kind"]


def _rows():
    with open(DS / "index.csv", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def _write(rows):
    b = io.StringIO(); w = csv.DictWriter(b, FIELDS, delimiter=";", lineterminator="\n", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    tmp = DS / "index.tmp"
    tmp.write_text(b.getvalue(), encoding="utf-8-sig", newline=""); os.replace(tmp, DS / "index.csv")


iid = lambda file: hashlib.sha1(file.encode("utf-8")).hexdigest()[:12]


def _row(i):
    r = next((r for r in _rows() if iid(r["file"]) == i), None)
    if not r:
        raise Bad("картинка не найдена", 404)
    return r


def _log(author, action, file, before=None, after=None):
    rec = {"at": store.now(), "author": author, "action": action, "target": file, "before": before, "after": after}
    with open(KB / "dataset_history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _author(a):
    a = " ".join((a or "").split())[:60]
    if not a:
        raise Bad("укажите имя: оно пишется в историю правок")
    return a


def history():
    p = KB / "dataset_history.jsonl"
    return [{k: v for k, v in json.loads(l).items() if k not in ("before", "after")} for l in reversed(p.read_text(encoding="utf-8").splitlines()[-300:])] if p.exists() else []


def listing():
    changed = {h["target"]: h for h in reversed(history())}
    return {"types": TYPES, "items": [{"id": iid(r["file"]), "name": r["file"].split("/")[-1], "type": r["type"], "split": r["split"], "source": r["source"], "boxes": int(r["boxes"] or 0),
                                       "w": int(r["w"] or 0), "h": int(r["h"] or 0), "changed": changed.get(r["file"], {}).get("at")} for r in _rows() if (DS / r["file"]).is_file()]}      # картинок ESC может не быть: в репозиторий они не кладутся


def image(i):
    f = (DS / _row(i)["file"]).resolve()
    if DS.resolve() not in f.parents or not f.is_file():
        raise Bad("файл не найден", 404)
    return f


def _bj(file):
    f = DS / file
    return f.parent / (f.stem + ".blocks.json")


def item(i):
    r = _row(i); d = json.loads(_bj(r["file"]).read_text(encoding="utf-8"))
    return {"id": i, "name": r["file"].split("/")[-1], "type": r["type"], "split": r["split"], "size": d["size"], "version": edits.sha(json.dumps(d["blocks"])),
            "blocks": [{"box": b["box"], "cls": b.get("cls", "block")} for b in d["blocks"]], "readonly": r["split"] == "val"}


def clean(blocks, W, H):
    out = []
    for b in blocks:
        x0, y0, x1, y1 = [float(v) for v in b["box"]]
        x0, x1 = sorted((max(0, min(W, x0)), max(0, min(W, x1)))); y0, y1 = sorted((max(0, min(H, y0)), max(0, min(H, y1))))
        if x1 - x0 >= 3 and y1 - y0 >= 3:
            out.append({"box": [round(v, 1) for v in (x0, y0, x1, y1)], "cls": "ignore" if b.get("cls") == "ignore" else "block", "rot": 0})
    return out


def save(i, blocks, author, seen=None):
    author = _author(author)
    with LOCK:
        rows = _rows(); r = next((r for r in rows if iid(r["file"]) == i), None)
        if not r:
            raise Bad("картинка не найдена", 404)
        if r["split"] == "val":
            raise Bad("это проверочная картинка: она не меняется, иначе версии модели нельзя сравнить", 409)
        p = _bj(r["file"]); d = json.loads(p.read_text(encoding="utf-8"))
        if seen and seen != edits.sha(json.dumps(d["blocks"])):
            raise Bad("разметку уже изменил кто-то ещё. Обновите страницу.", 409)
        old = d["blocks"]; d["blocks"] = clean(blocks, *d["size"])
        edits.write_json(p, d); r["boxes"] = str(sum(b["cls"] == "block" for b in d["blocks"])); _write(rows)
        _log(author, "правка рамок", r["file"], old, d["blocks"])
    return item(i)


def add(data, name, typ, author, blocks=None, source="kb"):
    author = _author(author)
    if typ not in TYPES:
        raise Bad("выберите тип картинки")
    try:
        im = Image.open(io.BytesIO(data)); im.load(); im = im.convert("RGB")
    except Exception:
        raise Bad("файл не открывается как картинка") from None
    W, H = im.size
    if min(W, H) < 80 or max(W, H) > 8000:
        raise Bad("размер картинки должен быть от 80 до 8000 точек")
    px = hashlib.sha1(im.tobytes()).hexdigest()
    with LOCK:
        rows = _rows()
        for r in rows:                                             # та же картинка в проверочной части исказила бы сравнение моделей
            if r["w"] == str(W) and r["h"] == str(H) and (DS / r["file"]).exists() and hashlib.sha1(Image.open(DS / r["file"]).convert("RGB").tobytes()).hexdigest() == px:
                raise Bad(f"такая картинка уже есть в наборе: {r['file'].split('/')[-1]}", 409)
        stem = re.sub(r"[^\w-]+", "_", name.rsplit(".", 1)[0], flags=re.A).strip("_")[:60] or "image"
        file = f"{typ}/{stem}_{px[:8]}.png"
        bl = clean(blocks if blocks is not None else [{"box": b} for b in detect(im)], W, H)
        (DS / typ).mkdir(exist_ok=True); im.save(DS / file)
        edits.write_json(_bj(file), {"image": file.split("/")[-1], "size": [W, H], "type": typ, "source": source, "license": "own", "blocks": bl})
        rows.append({"file": file, "type": typ, "source": source, "split": "train", "license": "own", "boxes": str(sum(b["cls"] == "block" for b in bl)), "w": str(W), "h": str(H), "kind": "целая"})
        _write(rows); _log(author, "добавлена картинка", file, None, bl)
    return item(iid(file))


def delete(i, author):
    author = _author(author)
    with LOCK:
        rows = _rows(); r = next((r for r in rows if iid(r["file"]) == i), None)
        if not r:
            raise Bad("картинка не найдена", 404)
        if r["split"] == "val":
            raise Bad("проверочная картинка не удаляется", 409)
        t = KB / "dataset_trash" / r["type"]; t.mkdir(parents=True, exist_ok=True)
        for f in (DS / r["file"], _bj(r["file"])):
            if f.exists():
                shutil.move(str(f), str(t / f.name))
        _write([x for x in rows if x is not r]); _log(author, "убрана из набора", r["file"], r, None)
    return {"ok": True}


def detect(im, tag=None):
    import figures_read
    vectors.need_gpu("поиск блоков")
    with vectors.GPU:
        return figures_read.detect(im, tag or llm.settings()["detector"])


# ---------------------------------------------------------------- картинки книг
def figure_blocks(i, oid):
    """Рамки блоков картинки книги: исправленные человеком (если она уже в наборе), иначе те, по которым картинка прочитана."""
    f = store.obj_image(i, oid); W, H = Image.open(f).size
    px = hashlib.sha1(Image.open(f).convert("RGB").tobytes()).hexdigest()[:8]
    r = next((r for r in _rows() if r["file"].endswith(f"_{px}.png") and r["source"] == "kb"), None)
    if r:
        return {**item(iid(r["file"])), "inDataset": True, "from": "человек"}
    figs = json.loads((store.book_dir(i) / "figures.json").read_text(encoding="utf-8")) if (store.book_dir(i) / "figures.json").exists() else []
    b = next((x.get("blocks") or [] for x in figs if x.get("file", "").endswith("/" + f.name)), [])
    out = [{"box": x["box"], "cls": "block", "text": x.get("text", "")} for x in b if x.get("box")]
    if not out:                                     # картинку добавили или обвели вручную: блоков ещё никто не искал
        out = [{"box": x, "cls": "block", "text": ""} for x in detect(Image.open(f).convert("RGB"))]
    return {"id": None, "inDataset": False, "size": [W, H], "readonly": False, "from": "RF-DETR", "blocks": out}


def figure_to_dataset(i, oid, typ, blocks, author):
    cur = figure_blocks(i, oid)
    if cur["inDataset"]:
        return save(cur["id"], blocks, author)
    return add(store.obj_image(i, oid).read_bytes(), f"{i}_{oid}", typ, author, blocks)


# ---------------------------------------------------------------- модели
def models():
    out, cur = [], llm.settings()["detector"]
    for d in sorted((ROOT / "models").iterdir()):
        if (d / "checkpoint_best_total.pth").exists():
            m = d / "kb_eval.json"
            out.append({"tag": d.name, "current": d.name == cur, "at": (d / "checkpoint_best_total.pth").stat().st_mtime, "eval": json.loads(m.read_text(encoding="utf-8")) if m.exists() else None})
    return out


def _evaluate(ctx, tag):
    """eval_by_type.py печатает таблицу по типам; сохраняем её рядом с весами."""
    f = jobs.DIR / f"{ctx.j['id']}.log"; a = f.stat().st_size
    ctx.cmd([jobs.PY, ROOT / "scripts/eval/eval_by_type.py", tag])
    rows = re.findall(r"^(\w+)\s+(\d+)\s+(\d\.\d+)\s+(\d\.\d+)\s+(\d\.\d+)\s+(\d\.\d+)\s*$", f.read_bytes()[a:].decode("utf-8", "replace"), re.M)
    if not rows:
        raise RuntimeError("не удалось прочитать результат оценки")
    n = sum(int(r[1]) for r in rows)
    res = {"at": store.now(), "images": n, "f1": round(sum(int(r[1]) * float(r[4]) for r in rows) / n, 3),
           "types": [{"type": r[0], "images": int(r[1]), "precision": float(r[2]), "recall": float(r[3]), "f1": float(r[4]), "iou": float(r[5])} for r in rows]}
    edits.write_json(ROOT / "models" / tag / "kb_eval.json", res)
    return res


def _export(ctx):
    ctx.cmd([jobs.PY, ROOT / "scripts/data/export_coco.py"]); ctx.cmd([jobs.PY, ROOT / "scripts/data/prep_rfdetr.py"])


def evaluate(tag, author):
    if not re.fullmatch(r"[\w-]+", tag) or not (ROOT / "models" / tag / "checkpoint_best_total.pth").exists():
        raise Bad("нет такой модели", 404)

    def fn(ctx):
        _export(ctx)
        with vectors.exclusive("проверка модели"):
            return _evaluate(ctx, tag)
    return jobs.add("eval", f"Проверка модели {tag}", fn, author, tag)


def train(tag, base, epochs, author):
    author = _author(author)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,30}", tag or ""):
        raise Bad("имя модели: латинские буквы, цифры, дефис")
    if (ROOT / "models" / tag).exists():
        raise Bad(f"модель {tag} уже есть: задайте другое имя", 409)
    if not re.fullmatch(r"[\w-]+", base or "") or not (ROOT / "models" / base / "checkpoint_best_total.pth").exists():
        raise Bad("нет исходной модели", 404)
    if not 1 <= int(epochs) <= 200:
        raise Bad("число эпох от 1 до 200")
    if jobs.active("train"):
        raise Bad("обучение уже идёт", 409)

    def fn(ctx):
        _export(ctx)
        with vectors.exclusive("обучение RF-DETR"):
            ctx.cmd([jobs.PY, ROOT / "scripts/train/train_rfdetr.py", "nano", "512", tag, str(int(epochs)), base])
            new = _evaluate(ctx, tag); old = _evaluate(ctx, base)      # на одном и том же проверочном наборе
        ctx.log(f"F1 на проверочных картинках: {base} {old['f1']} -> {tag} {new['f1']}")
        return {"tag": tag, "base": base, "f1": new["f1"], "baseF1": old["f1"]}
    return jobs.add("train", f"Обучение {tag} от {base}, эпох {epochs}", fn, author, tag)
