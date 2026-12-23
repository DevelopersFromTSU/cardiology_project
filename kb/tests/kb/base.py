"""Общее для тестов: копия одной книги, своя папка данных и своя коллекция Qdrant. Настоящие данные не меняются."""
import json, os, shutil, sys, tempfile, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TMP = Path(tempfile.mkdtemp(prefix="kbtest_"))
NAME = "Нарушения липидного обмена 2023 РКО"
os.environ.update(KB_HOME=str(TMP / "kb"), KB_BOOKS=str(TMP / "books"), KB_DATASET=str(TMP / "dataset"), KB_COLLECTION=f"kb_test_{os.getpid()}")
(TMP / "kb").mkdir(); (TMP / "books").mkdir()
SRC = next(d for d in (ROOT / "work/pipeline").iterdir() if unicodedata.normalize("NFC", d.name) == NAME)
D = TMP / "books" / NAME
shutil.copytree(SRC, D, ignore=shutil.ignore_patterns("edits.json", "history.jsonl", "summaries.json", "*cache*"))
for f in ("emb.npy", "emb_keys.json"):
    if (ROOT / "work/kb" / f).exists():
        shutil.copy(ROOT / "work/kb" / f, TMP / "kb" / f)
sys.path.insert(0, str(ROOT / "scripts/kb"))
import _env, store, vectors  # noqa: E402

I = store.bid(NAME)


def texts():
    return [c["text"] for c in store.read(D, "chunks.jsonl")]


def points():
    """{id чанка: payload} книги в тестовой коллекции."""
    return {p.payload["id"]: p.payload for p in vectors.client().scroll(vectors.COLLECTION, limit=2000, with_payload=True)[0]}


def cleanup():
    try:
        vectors.client().delete_collection(vectors.COLLECTION)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
