"""Поиск по всем книгам на золотом наборе: метрики каждого варианта для одной базы (папка книг + коллекция Qdrant).

    python scripts/eval/search_eval.py <папка книг> <коллекция> <метка> [варианты через запятую]
Оценки в golden.json сделаны по чанкам прежней базы; на новую они переносятся по тексту (metrics._resolve) — сколько
перенеслось, печатается. Учитываются и черновые оценки модели (by=llm), потому что оценок человека пока нет.
Выбор разделов в tree_llm — всегда ollama:qwen3.5:4b, чтобы разница была в базе, а не в модели выбора.
Итог — eval/runs/search_<метка>.json: средние, по вопросам, выбранные разделы."""
import json, os, sys, time
from pathlib import Path

R = Path(__file__).resolve().parents[2]
books_dir, coll, label = sys.argv[1:4]
variants = (sys.argv[4] if len(sys.argv) > 4 else "dense,dense_rerank,hybrid_rerank,tree,tree_llm").split(",")
os.environ.update(KB_BOOKS=books_dir, KB_COLLECTION=coll, KB_LLM_TEXT="ollama:qwen3.5:4b", CUDA_VISIBLE_DEVICES="")
sys.path[:0] = [str(R / "scripts/kb"), str(R / "scripts/pipeline")]
import metrics, search  # noqa: E402

G = metrics.load(); c = search.corpus()
qs, judged, moved = [], 0, 0
for q in G["queries"]:
    J = G["judgments"].get(q["id"], {})
    rel = {k: j["rel"] for k, j in metrics._resolve(J).items()}
    judged += sum(1 for j in J.values() if j["rel"] > 0); moved += sum(1 for v in rel.values() if v > 0)
    if any(rel.values()):
        qs.append((q, rel))
print(f"{label}: книг {len({x['book'] for x in c['chunks']})}, чанков {len(c['chunks'])}, разделов {len(c['nodes'])}, "
      f"с резюме {sum(1 for n in c['nodes'] if n['summary'])}; вопросов {len(qs)} из {len(G['queries'])}; "
      f"релевантных оценок перенеслось {moved} из {judged}", flush=True)
out = {"label": label, "books": books_dir, "collection": coll, "moved": [moved, judged], "per": {}, "mean": {}}
dst = R.parent / "eval/runs" / f"search_{label}.json"; dst.parent.mkdir(parents=True, exist_ok=True)
for v in variants:
    t = time.time(); rows = []
    search.prefetch([q["query"] for q, _ in qs], [v])
    for q, rel in qs:
        got, picked = search.run(q["query"], v, 10)
        m = metrics.score([x["key"] for x, _ in got], rel)
        rows.append((q["case"], m))
        out["per"].setdefault(v, {})[q["id"]] = {**m, "picked": [p["path"][-80:] for p in picked]}
    out["mean"][v] = {k: metrics.boot(rows, k) for k in metrics.NAMES} | {"unjudged": round(sum(m["unjudged"] for _, m in rows) / len(rows), 3), "sec": round(time.time() - t)}
    print(f"  {v:14} " + "  ".join(f"{k} {out['mean'][v][k]['mean']:.2f}" for k in metrics.NAMES) +
          f"  unjudged {out['mean'][v]['unjudged']:.2f}   ({out['mean'][v]['sec']} с)", flush=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
