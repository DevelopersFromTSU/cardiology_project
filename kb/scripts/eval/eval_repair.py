"""Что даёт исправление слов и пометка сомнительных вырезов (scripts/pipeline/text_repair.py) на data/reading/gold.json.
    python scripts/eval/eval_repair.py                              читает PP-OCRv5 одна
    python scripts/eval/eval_repair.py --main=paddlevl [--second=eslav]   читает PaddleOCR-VL, вторая перечитывает (--main=paddlevl:models/reading/v1 — дообученная)
--new — прочитать заново, -v — показать вырезы с правками и пометками. --gold2 — второй набор.
Правила отлаживались на первом наборе, поэтому честные цифры — на втором."""
import json, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/pipeline"), str(ROOT / "scripts/eval")]
import readers, text_repair as T
from eval_read import norm, score

TWO = "--gold2" in sys.argv; WORK = ROOT / "work/reading" / ("gold2" if TWO else "")      # второй набор: на нём правила не отлаживались
G = json.loads((ROOT / "data/reading" / ("gold2.json" if TWO else "gold.json")).read_text(encoding="utf-8")); WORK.mkdir(parents=True, exist_ok=True)
main = next((a[7:] for a in sys.argv if a.startswith("--main=")), "eslav")
cache = WORK / (re.sub(r"\W+", "_", main) + "_full.json")
if cache.exists() and "--new" not in sys.argv:
    F = json.loads(cache.read_text(encoding="utf-8"))
elif main != "eslav":
    conf = []; T0 = readers.paddlevl([Image.open(ROOT / "data/reading" / g["file"]) for g in G], main[9:] or None, conf=conf); F = [[t, c, 0] for t, c in zip(T0, conf)]
    cache.write_text(json.dumps(F, ensure_ascii=False), encoding="utf-8")
else:
    readers._eslav_load()

    def one(g):
        info = {}; t, c = readers.eslav_full(Image.open(ROOT / "data/reading" / g["file"]), info)
        return t, c, info.get("lost", 0)
    with ThreadPoolExecutor(3) as ex:
        F = list(ex.map(one, G))
    cache.write_text(json.dumps(F, ensure_ascii=False), encoding="utf-8")
second = next((json.loads(p.read_text(encoding="utf-8")) for p in [WORK / (a[9:] + ".json") for a in sys.argv if a.startswith("--second=")]), None)
R = [T.repair(t, c, second[i]["pred"] if second else None, lost) for i, (t, c, lost) in enumerate(F)]
A, B = score(G, [f[0] for f in F]), score(G, [r["text"] for r in R])
for name, ix in (("все", list(range(len(G)))), ("нечётные (подбор)", [i for i, g in enumerate(G) if g["n"] % 2]), ("чётные (проверка)", [i for i, g in enumerate(G) if not g["n"] % 2])):
    cer = lambda S: 100 * sum(S[i]["err"] for i in ix) / sum(S[i]["len"] for i in ix)
    bad = [i for i in ix if not B[i]["ok"]]; fl = [i for i in ix if R[i]["doubts"]]
    nf = sum(len(R[i]["fixes"]) for i in ix); worse = [i for i in ix if B[i]["err"] > A[i]["err"]]
    print(f"{name}: верно {sum(A[i]['ok'] for i in ix)} -> {sum(B[i]['ok'] for i in ix)} из {len(ix)}, CER {cer(A):.1f} -> {cer(B):.1f}%, правок {nf}, испорчено вырезов {len(worse)}; "
          f"помечено {len(fl)} ({100 * len(fl) / len(ix):.0f}%), из {len(bad)} ошибочных помечено {len(set(bad) & set(fl))}; без пометки ошибок {len(set(bad) - set(fl))} из {len(ix) - len(fl)}")
if "-v" in sys.argv:
    for i, g in enumerate(G):
        if R[i]["fixes"] or (not B[i]["ok"]) or R[i]["doubts"]:
            print(g["n"], "ВЕРНО " if B[i]["ok"] else "ОШИБКА", "ХУЖЕ" if B[i]["err"] > A[i]["err"] else "", "| " + R[i]["text"].replace("\n", "⏎")[:70], "| эталон:", g["text"].replace("\n", "⏎")[:60], "|", "; ".join(f"{f['was']}→{f['now']}" for f in R[i]["fixes"]), "| ?", "; ".join(f"{d['what']}: {d['why']}"[:45] for d in R[i]["doubts"][:3]))
