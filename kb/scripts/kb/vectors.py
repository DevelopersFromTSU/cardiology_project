"""Векторы и Qdrant: эмбеддер USER-bge-m3, реранкер bge-reranker-v2-m3, синхронизация книги с коллекцией.

Вектор хранится по хешу текста (work/kb/emb.npy), поэтому после правки одного чанка пересчитывается только он."""
import _env  # noqa: F401
import contextlib, glob, hashlib, json, os, subprocess, threading, uuid
from pathlib import Path

import numpy as np

import edits
from _env import KB

NS = uuid.UUID("5d7c3a52-0c1e-4b5f-9a63-5a8e1f0c7e11")
FIELDS = ("id", "section", "path", "type", "page", "page_end", "object", "part", "parts", "text", "search_text", "edited", "needs_review")
COLLECTION = os.environ.get("KB_COLLECTION", "rko_guidelines")
URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
EMB, RER, MAXLEN, DIM = "deepvk/USER-bge-m3", "BAAI/bge-reranker-v2-m3", 1024, 1024
GPU = threading.RLock()                    # видеокарта одна: модели и детектор работают по очереди
_m = {}
_timer = None
IDLE_SEC = int(os.environ.get("MODELS_IDLE_SEC") or 180)
_busy = None                               # чем видеокарта занята целиком (обучение, проверка модели)


def _path(name):
    hub = Path(os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface") / "hub"
    got = glob.glob(str(hub / f"models--{name.replace('/', '--')}" / "snapshots" / "*"))
    if not got:
        raise RuntimeError(f"не найдены веса {name} в {hub}: задайте HF_HOME в .env.kb")
    return got[0]


def _free_gb() -> float:
    """Свободная видеопамять. Через nvidia-smi: на Windows torch не видит, что память занята другой программой."""
    import torch
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        return float(r.stdout.split()[0]) / 1024
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return torch.cuda.mem_get_info()[0] / 2 ** 30


def _idle():
    """После простоя освобождает видеопамять для поиска сайта. На карте от 8 ГБ места хватает обоим, там модели остаются."""
    import torch
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 7.5 * 2 ** 30:
        unload()


def _load(what):
    global _timer
    if _timer:
        _timer.cancel()
    _timer = threading.Timer(IDLE_SEC, _idle)
    _timer.daemon = True
    _timer.start()
    if what not in _m:
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
        # память может занимать поиск сайта; при переполнении видеокарта не падает, а замирает на минуты — тогда лучше процессор
        dev = "cuda" if torch.cuda.is_available() and not _busy and _free_gb() > 1.6 else "cpu"
        p = _path(EMB if what == "emb" else RER)
        cls = AutoModel if what == "emb" else AutoModelForSequenceClassification
        _m[what] = (AutoTokenizer.from_pretrained(p), cls.from_pretrained(p, dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval(), dev)
    return _m[what]


def unload():
    """Освободить видеопамять перед обучением или детектором."""
    with GPU:
        _m.clear()
        import gc, torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@contextlib.contextmanager
def exclusive(why):
    """Видеокарта надолго отдана другой программе. Блокировку не держим: правки в это время считают векторы на процессоре."""
    global _busy
    with GPU:
        _busy = why; unload()
    try:
        yield
    finally:
        with GPU:
            _busy = None; unload()


def need_gpu(what):
    if _busy:
        raise RuntimeError(f"видеокарта занята ({_busy}): {what} можно будет запустить, когда задача закончится")


def encode(texts, bs=16):
    import torch
    with GPU, torch.no_grad():
        tok, model, dev = _load("emb")
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            b = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt").to(dev)
            out[idx] = torch.nn.functional.normalize(model(**b).last_hidden_state[:, 0].float(), dim=-1).cpu().numpy()
        return out


def rerank(query, texts, bs=8, wait=False):
    """wait — запрос черновика или чата: если видеокарта занята, считаем на процессоре (дольше), а не отказываем."""
    import torch
    if not wait:
        need_gpu("поиск с реранкером")
    with GPU, torch.no_grad():
        tok, model, dev = _load("rer")
        out = np.zeros(len(texts))
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))      # близкие по длине вместе: меньше пустого дополнения
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            b = tok([query] * len(idx), [texts[j] for j in idx], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt").to(dev)
            out[idx] = model(**b).logits.view(-1).float().cpu().numpy()
        return out


_q = {}


def query_vec(q):
    """Вектор вопроса — только в памяти: в запросах бывают слова пациента, на диск их не пишем."""
    if q not in _q:
        if len(_q) > 2000:
            _q.clear()
        _q[q] = encode([q])[0]
    return _q[q]


class Cache:
    """Векторы по хешу текста. Файл пишется через временный: при сбое старый остаётся целым."""
    lock, keys, M = threading.RLock(), None, None

    @classmethod
    def get(cls, texts, log=None):
        with cls.lock:
            if cls.keys is None:
                f = KB / "emb_keys.json"
                cls.keys = {k: i for i, k in enumerate(json.loads(f.read_text(encoding="utf-8")))} if f.exists() else {}
                cls.M = np.load(KB / "emb.npy") if f.exists() else np.zeros((0, DIM), dtype=np.float32)
                if len(cls.keys) != len(cls.M):               # прерванная запись: начинаем заново
                    cls.keys, cls.M = {}, np.zeros((0, DIM), dtype=np.float32)
            hs = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]
            new = {h: t for h, t in zip(hs, texts) if h not in cls.keys}
            if new:
                if log:
                    log(f"считаю векторы: {len(new)}")
                V = encode(list(new.values()))
                for h in new:
                    cls.keys[h] = len(cls.keys)
                cls.M = np.concatenate([cls.M, V])
                np.save(KB / "emb.tmp.npy", cls.M)
                os.replace(KB / "emb.tmp.npy", KB / "emb.npy")
                edits.write_json(KB / "emb_keys.json", list(cls.keys))
            return cls.M[[cls.keys[h] for h in hs]]


def client():
    if "q" not in _m_client:
        from qdrant_client import QdrantClient
        _m_client["q"] = QdrantClient(url=URL, timeout=30)
    return _m_client["q"]


_m_client = {}


def point_id(book, cid):
    return str(uuid.uuid5(NS, f"{book}/{cid}"))


def payload(book, c, q=None):
    p = {k: c[k] for k in FIELDS if k in c}
    p["book_title"] = book
    p["needs_review"] = bool(c.get("needs_review"))                # неуверенный чанк остаётся в поиске, но с пометкой
    if q and p["needs_review"]:
        p["review_reasons"] = [x["text"] for x in q["reasons"]] or [(q.get("review") or {}).get("comment") or "отмечен как неверный"]
    return p


def ensure(cl, recreate=False):
    from qdrant_client import models
    if recreate and cl.collection_exists(COLLECTION):
        cl.delete_collection(COLLECTION)
    if not cl.collection_exists(COLLECTION):
        cl.create_collection(COLLECTION, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE))
    have = cl.get_collection(COLLECTION).payload_schema
    for f in ("book_title", "type", "section"):
        if f not in have:
            cl.create_payload_index(COLLECTION, f, models.PayloadSchemaType.KEYWORD)
    if "needs_review" not in have:
        cl.create_payload_index(COLLECTION, "needs_review", models.PayloadSchemaType.BOOL)


def sync(book, chunks, quality=None, log=None):
    """Приводит точки книги в Qdrant к текущим чанкам: меняются только отличающиеся, лишние удаляются. -> {"updated", "deleted", "total"}"""
    from qdrant_client import models
    cl = client(); ensure(cl)
    q = quality or {}
    texts = [c.get("search_text", c["text"]) for c in chunks]
    want = {point_id(book, c["id"]): (i, payload(book, c, q.get(c["id"]))) for i, c in enumerate(chunks)}
    flt = models.Filter(must=[models.FieldCondition(key="book_title", match=models.MatchValue(value=book))])
    have, nxt = {}, None
    while True:
        pts, nxt = cl.scroll(COLLECTION, scroll_filter=flt, limit=1000, offset=nxt, with_payload=True)
        have.update({str(p.id): p.payload for p in pts})
        if nxt is None:
            break
    diff = [k for k, (_, p) in want.items() if have.get(k) != p]
    if diff:
        V = Cache.get([texts[want[k][0]] for k in diff], log)
        for i in range(0, len(diff), 256):
            cl.upsert(COLLECTION, [models.PointStruct(id=k, vector=V[i + j].tolist(), payload=want[k][1]) for j, k in enumerate(diff[i:i + 256])], wait=True)
    gone = [k for k in have if k not in want]
    if gone:
        cl.delete(COLLECTION, models.PointIdsList(points=gone), wait=True)
    if log:
        log(f"Qdrant: обновлено {len(diff)}, удалено {len(gone)}, всего у книги {len(want)}")
    return {"updated": len(diff), "deleted": len(gone), "total": len(want)}
