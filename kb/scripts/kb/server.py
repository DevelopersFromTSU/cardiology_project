"""Сервис базы знаний: книги, разметка, правки, набор детектора, поиск, метрики. Сайт Cardio обращается к нему через свой бэкенд (/api/kb/*).

    python scripts/kb/server.py            адрес http://127.0.0.1:8010 (KB_HOST, KB_PORT в .env.kb)
Входа по паролю нет, поэтому по умолчанию сервис слушает только эту машину."""
import _env  # noqa: F401
import os
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

import dataset, jobs, llm, metrics, search, store, summaries, vectors
from store import Bad

app = FastAPI(title="База знаний — API", version="1.0")
MAX_PDF, MAX_IMG = 200 * 2 ** 20, 30 * 2 ** 20


@app.exception_handler(Bad)
async def _bad(_: Request, e: Bad):
    return JSONResponse({"detail": str(e)}, e.code)


@app.exception_handler(RuntimeError)
async def _failed(_: Request, e: RuntimeError):      # модель не ответила, видеокарта занята — понятный текст вместо «Internal Server Error»
    return JSONResponse({"detail": str(e)[:400]}, 502)


class Base(BaseModel):
    author: str = ""
    comment: str = ""


@app.get("/health")
def health():
    n, ok = 0, True
    try:
        if vectors.client().collection_exists(vectors.COLLECTION):
            n = vectors.client().count(vectors.COLLECTION).count
    except Exception:
        ok = False
    return {"ok": True, "qdrant": ok, "collection": vectors.COLLECTION, "points": n, "jobs": len(jobs.active())}


# ---------------------------------------------------------------- книги
@app.get("/books")
def books():
    act = {j["ref"]: j for j in jobs.active() if j["kind"] in ("build", "summaries")}
    return [{**b, "job": act.get(b["id"])} for b in store.books()]


def _build(i, full, author):
    d = store.book_dir(i); pdf = store.pdf_of(d.name)
    if jobs.active("build", i):
        raise Bad("книга уже обрабатывается", 409)

    def fn(ctx):
        if full:
            vectors.unload()              # детектору хватает 0,3 ГБ, поэтому видеокарту не запираем: правки и поиск идут параллельно
            ctx.cmd([jobs.PY, _env.ROOT / "scripts/pipeline/build_book.py", pdf, "--out", d])
        with store.LOCK:
            r = store.rebuild(d, ctx.log)
        if not r["synced"]:
            raise RuntimeError(r["warning"])
        return r
    return jobs.add("build", ("Обработка книги" if full else "Обновление поиска") + f" «{store.nfc(d.name)}»", fn, author, i)


@app.post("/books")
def upload(file: UploadFile = File(...), author: str = Form("")):
    data = file.file.read(MAX_PDF + 1)
    if len(data) > MAX_PDF:
        raise Bad("файл больше 200 МБ", 413)
    b = store.add_pdf(file.filename or "", data)
    return {**b, "job": _build(b["id"], True, author)}


class Build(Base):
    full: bool = False


@app.post("/books/{i}/build")
def build(i: str, b: Build):
    return _build(i, b.full, b.author)


@app.get("/books/{i}")
def book(i: str):
    return {**store.summary(i, store.book_dir(i)), "reasons": store.reasons(i) if (store.book_dir(i) / "final/quality.json").exists() else [], "jobs": jobs.active(ref=i)}


@app.get("/books/{i}/pages/{n}")
def page(i: str, n: int):
    return store.page(i, n)


@app.get("/books/{i}/pages/{n}/image")
def page_image(i: str, n: int):
    return FileResponse(store.page_png(i, n), media_type="image/png", headers={"Cache-Control": "max-age=3600"})


@app.get("/books/{i}/tree")
def tree(i: str):
    return store.get_tree(i)


class Text(Base):
    text: str


@app.put("/books/{i}/tree/{n}")
def node(i: str, n: str, b: Text):
    if not b.author.strip():
        raise Bad("укажите имя: оно пишется в историю правок")
    return store.set_summary(i, n, b.author, b.text)


@app.post("/books/{i}/summaries")
def make_summaries(i: str, b: Base):
    d = store.book_dir(i)
    if jobs.active("summaries", i):
        raise Bad("резюме этой книги уже пишутся", 409)
    return jobs.add("summaries", f"Резюме разделов «{store.nfc(d.name)}»", lambda ctx: summaries.run(ctx, i), b.author, i)


@app.get("/books/{i}/chunks")
def chunks(i: str, page: int | None = None, section: str | None = None, only: str | None = None, code: str | None = None, q: str = "", type: str | None = None):
    return store.chunks(i, page, section, only, code, q, type)


@app.get("/books/{i}/chunks/{c}")
def chunk(i: str, c: str):
    return store.chunk(i, c)


@app.get("/books/{i}/chunks/{c}/vector")
def vector(i: str, c: str):
    return store.vector_point(i, c)


class ChunkEdit(Base):
    text: str | None = None
    delete: bool = False
    revert: bool = False
    seen: str | None = None


@app.put("/books/{i}/chunks/{c}")
def chunk_edit(i: str, c: str, b: ChunkEdit):
    return store.edit_chunk(i, c, b.author, b.text, b.delete, b.revert, b.seen, b.comment)


class Review(Base):
    status: str


@app.post("/books/{i}/chunks/{c}/review")
def review(i: str, c: str, b: Review):
    return store.review_chunk(i, c, b.author, b.status, b.comment)


@app.get("/books/{i}/objects/{o}")
def obj(i: str, o: str):
    return store.obj(i, o)


@app.get("/books/{i}/objects/{o}/image")
def obj_image(i: str, o: str):
    return FileResponse(store.obj_image(i, o), media_type="image/png")


class ObjEdit(Base):
    seen: str | None = None
    title: str | None = None
    text: str | None = None
    rows: list[list[str]] | None = None
    notes: list[str] | None = None
    bbox: list[float] | None = None
    delete: bool = False
    revert: bool = False


@app.put("/books/{i}/objects/{o}")
def obj_edit(i: str, o: str, b: ObjEdit):
    return store.edit_object(i, o, b.author, b.seen, b.comment, b.revert, b.delete, title=b.title, text=b.text, rows=b.rows, notes=b.notes, bbox=b.bbox)


class ObjNew(Base):
    type: str
    page: int
    bbox: list[float]
    title: str = ""


@app.post("/books/{i}/objects")
def obj_new(i: str, b: ObjNew):
    return store.add_object(i, b.author, b.type, b.page, b.bbox, b.title, b.comment)


class Boxes(Base):
    blocks: list[dict[str, Any]]
    type: str = "flowchart"
    seen: str | None = None


@app.get("/books/{i}/objects/{o}/blocks")
def fig_blocks(i: str, o: str):
    return dataset.figure_blocks(i, o)


@app.put("/books/{i}/objects/{o}/blocks")
def fig_save(i: str, o: str, b: Boxes):
    return dataset.figure_to_dataset(i, o, b.type, b.blocks, b.author)


@app.post("/books/{i}/objects/{o}/read")
def fig_read(i: str, o: str, b: Boxes):
    """Прочитать картинку моделью заново по этим рамкам. Ничего не сохраняет: текст попадает в поле правки, решает человек."""
    import figures_read
    ob = store.obj(i, o); png = store.obj_image(i, o).read_bytes()
    boxes = [[int(v) for v in x["box"]] for x in b.blocks if x.get("cls", "block") == "block"]
    try:
        r = figures_read.read_figure(png, llm.settings()["vision"], boxes=figures_read.reading_order(boxes) or None)
    except Exception as e:
        raise Bad(f"модель не ответила: {str(e)[:200]}", 502) from None
    return {"title": r.get("title") or ob["title"], "text": r.get("text") or "", "kind": r.get("kind")}


@app.get("/books/{i}/history")
def history(i: str, target: str | None = None):
    return store.history(i, target)


@app.post("/books/{i}/history/{h}/undo")
def undo(i: str, h: str, b: Base):
    if not b.author.strip():
        raise Bad("укажите имя: оно пишется в историю правок")
    return store.undo(i, h, b.author)


@app.get("/books/{i}/orphans")
def orphans(i: str):
    return store.orphans(i)


@app.delete("/books/{i}/orphans/{h}")
def orphan_drop(i: str, h: str, author: str = ""):
    return store.drop_orphan(i, h, author)


# ---------------------------------------------------------------- набор детектора
@app.get("/dataset")
def ds():
    return dataset.listing()


@app.get("/dataset/history")
def ds_history():
    return dataset.history()


@app.post("/dataset")
def ds_add(file: UploadFile = File(...), type: str = Form(...), author: str = Form("")):
    data = file.file.read(MAX_IMG + 1)
    if len(data) > MAX_IMG:
        raise Bad("файл больше 30 МБ", 413)
    return dataset.add(data, file.filename or "image", type, author)


@app.get("/dataset/{i}")
def ds_item(i: str):
    return dataset.item(i)


@app.get("/dataset/{i}/image")
def ds_image(i: str):
    return FileResponse(dataset.image(i), headers={"Cache-Control": "max-age=3600"})


@app.put("/dataset/{i}")
def ds_save(i: str, b: Boxes):
    return dataset.save(i, b.blocks, b.author, b.seen)


@app.delete("/dataset/{i}")
def ds_delete(i: str, author: str = ""):
    return dataset.delete(i, author)


@app.post("/dataset/{i}/detect")
def ds_detect(i: str):
    from PIL import Image
    return [{"box": x, "cls": "block"} for x in dataset.detect(Image.open(dataset.image(i)).convert("RGB"))]


@app.get("/models")
def models():
    return dataset.models()


class Train(Base):
    tag: str
    base: str
    epochs: int = 30


@app.post("/models/train")
def train(b: Train):
    return dataset.train(b.tag, b.base, b.epochs, b.author)


@app.post("/models/{tag}/evaluate")
def evaluate(tag: str, b: Base):
    return dataset.evaluate(tag, b.author)


# ---------------------------------------------------------------- поиск и метрики
@app.get("/search")
def do_search(q: str, variant: str = "dense_rerank", top: int = 10, book: str | None = None):
    if len(q.strip()) < 3:
        raise Bad("слишком короткий запрос")
    try:
        got, nodes = search.run(q.strip()[:1000], variant, max(1, min(top, 30)), [book] if book else None)
    except RuntimeError as e:
        raise Bad(str(e)[:300], 502) from None
    return {"items": [search.view(c, s) for c, s in got], "sections": nodes}


class Near(BaseModel):
    queries: list[str]
    n: int = 60


@app.post("/sections")
def near_sections(b: Near):
    """Ближайшие разделы к каждому запросу. Запросы в теле, а не в адресе: в них бывают слова пациента, адреса попадают в журнал."""
    return {"items": search.near_sections([q.strip()[:1000] for q in b.queries[:20]], max(1, min(b.n, 100)))}


class Inside(BaseModel):
    q: str
    sections: list[str] = []
    top: int = 10


class InsideMany(BaseModel):
    items: list[Inside]


@app.post("/search/sections")
def search_in_sections(b: InsideMany):
    return {"items": [search.in_sections(x.q.strip()[:1000], x.sections[:20], max(1, min(x.top, 60))) for x in b.items[:20]]}


@app.get("/metrics")
def get_metrics():
    return {"variants": search.VARIANTS, "queries": metrics.listing(), "runs": metrics.runs()}


class Queries(Base):
    items: list[dict[str, str]]


@app.post("/metrics/queries")
def q_add(b: Queries):
    return metrics.add(b.items[:500], b.author)


@app.get("/metrics/queries/{q}")
def q_get(q: str):
    return metrics.question(q)


@app.delete("/metrics/queries/{q}")
def q_del(q: str):
    return metrics.remove(q)


class Judge(Base):
    key: str
    rel: int | None = None


@app.put("/metrics/queries/{q}")
def q_judge(q: str, b: Judge):
    return metrics.judge(q, b.key, b.rel, b.author)


class Run(Base):
    step: str
    variants: list[str] = ["dense_rerank", "dense", "hybrid_rerank", "tree"]
    drafts: bool = False


@app.post("/metrics/run")
def m_run(b: Run):
    vs = [v for v in dict.fromkeys(b.variants) if v in search.VARIANTS]
    if not vs:
        raise Bad("выберите хотя бы один вариант поиска")
    if jobs.active("metrics"):
        raise Bad("расчёт уже идёт", 409)
    fn, title = {"pool": (lambda c: metrics.build_pool(c, vs), "Подбор фрагментов для разметки"), "suggest": (metrics.suggest, "Предварительные оценки модели"),
                 "evaluate": (lambda c: metrics.evaluate(c, vs, b.drafts), "Расчёт метрик поиска")}.get(b.step, (None, ""))
    if not fn:
        raise Bad("неизвестный шаг")
    return jobs.add("metrics", title, fn, b.author)


# ---------------------------------------------------------------- задачи и настройки
@app.get("/jobs")
def job_list():
    return jobs.listing()


@app.get("/jobs/{j}")
def job(j: str):
    r = jobs.get(j)
    if not r:
        raise HTTPException(404, "задача не найдена")
    return r


@app.post("/jobs/{j}/stop")
def job_stop(j: str):
    return {"ok": jobs.stop(j)}


@app.get("/settings")
def settings():
    return {"roles": llm.ROLES, "current": llm.settings(), "providers": llm.available()}


@app.put("/settings")
def settings_put(b: dict[str, str]):
    try:
        return {"current": llm.save(b)}
    except ValueError as e:
        raise Bad(str(e)) from None


@app.post("/settings/test")
def settings_test(b: dict[str, str]):
    """Проверка модели коротким запросом без данных книг и пациентов."""
    try:
        return {"ok": True, "answer": llm.ask("Ответь одним словом: работаешь?", provider=b.get("provider"), max_tokens=50, retries=1)[:100]}
    except Exception as e:
        return {"ok": False, "error": str(e)[:300]}


if __name__ == "__main__":
    import uvicorn
    jobs.start()
    uvicorn.run(app, host=os.environ.get("KB_HOST", "127.0.0.1"), port=int(os.environ.get("KB_PORT", "8010")), log_level="info")
