"""Проверка figures_five_steps.py на рисунках десяти книг: блоки сверяются с data/reading/gold.json и gold2.json по рамкам.
    python scripts/eval/eval_five_steps.py read      шаги 1–2 (видеокарта), ответы в work/reading/five_steps/read.json
    python scripts/eval/eval_five_steps.py strong    шаги 3–5 (сильная модель, 4 запроса сразу), по файлу на рисунок; готовые не повторяются
    python scripts/eval/eval_five_steps.py score     итог"""
import io, json, sys, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/pipeline"), str(ROOT / "scripts/eval")]
import figures_five_steps as S
from eval_read import norm
READ, RES = S.OUT / "read.json", S.OUT / "gold"
GOLD = {s: json.loads((ROOT / f"data/reading/{s}.json").read_text(encoding="utf-8")) for s in ("gold", "gold2")}


def pictures():
    """[(книга, рисунок, файл)] — все рисунки, на которых есть проверенные блоки."""
    need = {(g["book"], g["fig"]) for L in GOLD.values() for g in L}
    return [(d, f["id"], ROOT / "work/pipeline" / d / f["file"]) for d in sorted({b for b, _ in need})
            for f in json.loads((ROOT / "work/pipeline" / d / "figures.json").read_text(encoding="utf-8")) if (d, f["id"]) in need]


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    s = max(0, w) * max(0, h)
    return s / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - s)


def read():
    import torch
    P = pictures(); t = time.time(); cut = []
    for d, i, f in P:
        cut.append(S.step1(Image.open(f).convert("RGB")))
    n = sum(len(b) for b, _ in cut); print(f"шаг 1: рисунков {len(P)}, блоков {n}, {time.time() - t:.0f} с", flush=True)
    S.fr._detector.clear(); torch.cuda.empty_cache(); t = time.time()
    A, B = S.step2([c for _, cs in cut for c in cs]); print(f"шаг 2: {time.time() - t:.0f} с", flush=True); k, out = 0, []
    for (d, i, f), (boxes, _) in zip(P, cut):
        out.append({"book": d, "fig": i, "file": str(f.relative_to(ROOT)), "boxes": boxes, "read": [[*A[j], B[j]] for j in range(k, k + len(boxes))]}); k += len(boxes)
    READ.parent.mkdir(parents=True, exist_ok=True); READ.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


def compare(x):
    return [S.step3(*r) for r in x["read"]]


def strong(name="gemini"):
    RES.mkdir(parents=True, exist_ok=True); D = json.loads(READ.read_text(encoding="utf-8"))
    with ProcessPoolExecutor(4) as ex:                  # шаг 3: сверка со словами книг считается на процессоре
        for x, b in zip(D, ex.map(compare, D)):
            x["blocks"] = b

    def one(x):
        f = RES / f"{x['book'][:40]}_{x['fig']}.json"
        if f.exists():
            return 0
        png = (ROOT / x["file"]).read_bytes(); t = time.time()
        try:
            r = S.finish(png, x["boxes"], x["blocks"], name)
        except Exception as e:
            print(f"{f.stem}: ошибка {type(e).__name__}: {str(e)[:150]}", flush=True); return 1
        if not r["ok"]:
            print(f"{f.stem}: ответ не разобран", flush=True); return 1
        f.write_text(json.dumps({**r, "book": x["book"], "fig": x["fig"], "sec": round(time.time() - t, 1)}, ensure_ascii=False, indent=1), encoding="utf-8"); return 0
    with ThreadPoolExecutor(4) as ex:
        bad = sum(ex.map(one, D))
    print(f"готово рисунков {len(list(RES.glob('*.json')))}, не вышло {bad}")


def score():
    R = {(r["book"], r["fig"]): r for r in (json.loads(f.read_text(encoding="utf-8")) for f in RES.glob("*.json"))}
    for s, L in GOLD.items():
        c = dict(всего=len(L), нет_рамки=0, принято=0, принято_с_ошибкой=0, спорных=0, А_верно=0, Б_верно=0, итог_верно=0, помечено=0, ошибка_помечена=0, ошибка_без_пометки=0); show = []
        for g in L:
            r = R.get((g["book"], g["fig"])); m = max(r["blocks"], key=lambda b: iou(b["box"], g["box"]), default=None) if r else None
            if not m or iou(m["box"], g["box"]) < 0.8:
                c["нет_рамки"] += 1; continue
            t = norm(g["text"]); ok = norm(m["text"]) == t; dis = bool(m["doubts"])
            c["принято"] += not dis; c["принято_с_ошибкой"] += not dis and not ok; c["спорных"] += dis
            c["А_верно"] += norm(m["a"]) == t; c["Б_верно"] += norm(m["b"]) == t; c["итог_верно"] += ok
            c["помечено"] += bool(m["mark"]); c["ошибка_помечена"] += not ok and bool(m["mark"]); c["ошибка_без_пометки"] += not ok and not m["mark"]
            if not ok or norm(m["a"]) != t:
                show.append((g["n"], g["fig"], "верно " if ok else "НЕВЕРНО", "помечен" if m["mark"] else "без пометки", m["chosen"], g["text"], m["text"], m["a"], m["b"]))
        print(s, c)
        for x in show:
            print("   ", *x[:5], *(repr(v[:90]) for v in x[5:]))
    V = list(R.values()); B = [b for r in V for b in r["blocks"]]
    print(f"все рисунки: {len(V)}, блоков {len(B)}, спорных {sum(bool(b['doubts']) for b in B)}, помечено {sum(bool(b['mark']) for b in B)}, "
          f"выбор: не текст {sum(b['chosen'] == 'не текст' for b in B)}, А {sum(b['chosen'] == 'А' for b in B)}, Б {sum(b['chosen'] == 'Б' for b in B)}, ни один {sum(b['chosen'] == 'нет' for b in B)}, "
          f"рисунков без пометок {sum(not any(b['mark'] for b in r['blocks']) for r in V)}, не вошло в описание {sum(len(r['missing']) for r in V)}, добавлено {sum(len(r['added']) for r in V)}, "
          f"секунд на рисунок {sorted(r['sec'] for r in V)[len(V) // 2]}")


if __name__ == "__main__":
    {"read": read, "strong": strong, "score": score}[sys.argv[1]](*sys.argv[2:])
