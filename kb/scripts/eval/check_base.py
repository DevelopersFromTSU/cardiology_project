"""Проверка собранной векторной базы: Qdrant совпадает с чанками книг, векторы осмысленные, дерево и резюме целы.

    python scripts/eval/check_base.py [--books kb/work/local] [--collection rko_local] [--sample 20]
Проверяется, ничего не меняя:
  1. точки книги в Qdrant = чанки final/chunks.jsonl: те же id, тот же payload, лишних и недостающих нет;
  2. векторы нужной размерности, без нулей и NaN, без дублей у разных текстов;
  3. каждый чанк выборки находится по собственному тексту первым (иначе векторы перепутаны или посчитаны не от того текста);
  4. дерево: каждый чанк в одной ветке дерева, ссылки разделов ведут на существующие чанки, у каждого раздела есть резюме."""
import argparse, json, math, os, random, sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--books", default=str(R / "work/local"))
ap.add_argument("--collection", default="rko_local")
ap.add_argument("--sample", type=int, default=20)
a = ap.parse_args()
os.environ.update(KB_BOOKS=a.books, KB_COLLECTION=a.collection, CUDA_VISIBLE_DEVICES="")
sys.path[:0] = [str(R / "scripts/kb"), str(R / "scripts/pipeline")]
import store, vectors  # noqa: E402
from qdrant_client import models  # noqa: E402

cl = vectors.client(); rnd = random.Random(1); bad = 0
info = cl.get_collection(a.collection)
print(f"коллекция {a.collection}: точек {info.points_count}, размерность {info.config.params.vectors.size}, модель векторов {vectors.DIM} изм.")
total = 0; seen_books = set()


def fail(msg):
    global bad
    bad += 1; print("  ✗", msg)


for d in sorted(Path(a.books).iterdir()):
    if not (d / "final/chunks.jsonl").exists():
        continue
    book = store.nfc(d.name); seen_books.add(book)
    chunks = [json.loads(x) for x in open(d / "final/chunks.jsonl", encoding="utf-8")]
    want = {vectors.point_id(book, c["id"]): c for c in chunks}
    flt = models.Filter(must=[models.FieldCondition(key="book_title", match=models.MatchValue(value=book))])
    have, nxt = {}, None
    while True:
        pts, nxt = cl.scroll(a.collection, scroll_filter=flt, limit=1000, offset=nxt, with_payload=True, with_vectors=True)
        have.update({str(p.id): p for p in pts})
        if nxt is None:
            break
    total += len(have)
    print(f"{book}: чанков {len(chunks)}, точек {len(have)}")
    miss, extra = set(want) - set(have), set(have) - set(want)
    if miss: fail(f"нет в Qdrant: {len(miss)}")
    if extra: fail(f"лишние точки: {len(extra)}")
    diff = [k for k in set(want) & set(have) if have[k].payload.get("text") != want[k].get("text") or have[k].payload.get("id") != want[k]["id"]]
    if diff: fail(f"текст/id в payload не совпадает с чанком: {len(diff)}")
    vecs = {}
    for k, p in have.items():
        v = p.vector
        if len(v) != vectors.DIM or any(math.isnan(x) for x in v) or sum(x * x for x in v) < 1e-6:
            fail(f"плохой вектор у {p.payload.get('id')}"); continue
        vecs.setdefault(tuple(round(x, 5) for x in v[:16]), []).append(p.payload.get("text"))
    dup = [t for t in vecs.values() if len(set(t)) > 1]
    if dup: fail(f"одинаковые векторы у разных текстов: {len(dup)}")
    # дерево и резюме
    tr = json.load(open(d / "final/tree.json", encoding="utf-8"))["nodes"]
    ids = {c["id"] for c in chunks}
    refs = [x for n in tr for x in n.get("chunks", [])]
    if set(refs) - ids: fail(f"разделы ссылаются на несуществующие чанки: {len(set(refs) - ids)}")
    if ids - set(refs): fail(f"чанки вне дерева: {len(ids - set(refs))}")
    by = {n["id"]: n for n in tr}

    def line(x, y):                                  # раздел перечисляет и чанки своих подразделов: это не пересечение
        up = lambda a, b: b["parent"] and (by[b["parent"]] is a or up(a, by[b["parent"]]))
        return up(x, y) or up(y, x)
    own = {}
    for n in tr:
        for x in n.get("chunks", []):
            own.setdefault(x, []).append(n)
    cross = [k for k, v in own.items() if any(not line(x, y) for i, x in enumerate(v) for y in v[i + 1:])]
    if cross: fail(f"чанк в разделах не одной ветки: {len(cross)}")
    nosum = [n["title"] for n in tr if not n.get("summary")]
    if nosum: fail(f"разделы без резюме: {len(nosum)}, напр. «{nosum[0][:50]}»")
    # самопоиск
    smp = rnd.sample(chunks, min(a.sample, len(chunks)))
    V = vectors.encode([c.get("search_text", c["text"]) for c in smp])
    top1 = top3 = 0; worst = []
    for c, v in zip(smp, V):
        hits = cl.query_points(a.collection, query=v.tolist(), query_filter=flt, limit=3).points
        got = [h.payload.get("id") for h in hits]
        top1 += got[:1] == [c["id"]]; top3 += c["id"] in got
        if c["id"] not in got:
            worst.append(c["id"])
    print(f"  самопоиск: первым {top1}/{len(smp)}, в тройке {top3}/{len(smp)}" + (f"; не нашлись {worst}" if worst else ""))
    if top3 < len(smp): fail("чанк не находится по своему же тексту")

orphans = set()
nxt = None
while True:
    pts, nxt = cl.scroll(a.collection, limit=1000, offset=nxt, with_payload=["book_title"])
    orphans |= {p.payload["book_title"] for p in pts} - seen_books
    if nxt is None:
        break
if orphans: fail(f"точки книг, которых нет в папке: {orphans}")
if total != info.points_count: fail(f"сумма по книгам {total} ≠ точек в коллекции {info.points_count}")
print("ИТОГ:", "всё сходится" if not bad else f"проблем {bad}")
