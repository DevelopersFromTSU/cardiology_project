"""Все рисунки всех книг: рамки -> чтение двумя моделями -> оценка каждого блока.
    python scripts/reading/check_books.py read     дочитать рисунки, которых ещё нет в work/reading/books/read.json (видеокарта)
    python scripts/reading/check_books.py mark     оценки в work/reading/books/blocks.json
    ... read|mark new      то же для незнакомых книг: рисунки в work/reading/new_books/<книга>/, итог в work/reading/books_new/
Оценка: «хорошо» — дообученная модель прочитала так же, как записано в базе знаний (её читала Gemini, это независимое чтение);
«спорно» — чтения разошлись или блока в базе нет: такие смотрят глазами.
У незнакомых книг текста в базе нет, там «хорошо» — одинаково прочитали обе местные модели. verdict и kind вписывает человек (work/reading/books/verdicts.json)."""
import io, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/pipeline"), str(ROOT / "scripts/eval")]
import figures_five_steps as S
NEW = "new" in sys.argv[2:]; SRC = ROOT / ("work/reading/new_books" if NEW else "work/pipeline")
OUT = ROOT / ("work/reading/books_new" if NEW else "work/reading/books"); READ, BLOCKS = OUT / "read.json", OUT / "blocks.json"


def figures():
    return [(d.name, f) for d in sorted(SRC.iterdir()) for f in json.loads((d / "figures.json").read_text(encoding="utf-8")) if f.get("file")]


def read():
    import torch
    done = json.loads(READ.read_text(encoding="utf-8")) if READ.exists() else []; have = {(r["book"], r["fig"]) for r in done}
    P = [(b, f["id"], f"{SRC.relative_to(ROOT).as_posix()}/{b}/{f['file']}") for b, f in figures() if (b, f["id"]) not in have]
    if not P:
        return print("все рисунки уже прочитаны:", len(done))
    cut = [S.step1(Image.open(ROOT / p).convert("RGB")) for _, _, p in P]
    S.fr._detector.clear(); torch.cuda.empty_cache(); t = time.time(); OUT.mkdir(parents=True, exist_ok=True); n = 0
    while P:  # частями примерно по 400 блоков: остановленное чтение продолжается с того же места
        m = 1
        while m < len(P) and sum(len(c) for _, c in cut[:m + 1]) <= 400:
            m += 1
        A, B = S.step2([c for _, cs in cut[:m] for c in cs]); k = 0
        for (b, i, p), (boxes, _) in zip(P[:m], cut):
            done.append({"book": b, "fig": i, "file": p, "boxes": boxes, "read": [[*A[j], B[j]] for j in range(k, k + len(boxes))]}); k += len(boxes)
        P, cut, n = P[m:], cut[m:], n + k
        READ.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8"); print(f"рисунков {len(done)}, осталось {len(P)}, блоков {n}, {time.time() - t:.0f} с", flush=True)


def iou(a, b):
    s = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return s / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - s)


def one(x):
    r, base = x; out = []; bare = S.tr.bare
    for n, (box, (a, conf, b)) in enumerate(zip(r["boxes"], r["read"]), 1):
        s = S.step3(a, conf, b); m = max(base or [], key=lambda g: iou(g["box"], box), default=None)
        t = m["text"].replace(" / ", "\n") if m and iou(m["box"], box) >= 0.8 else None
        out.append({"book": r["book"], "fig": r["fig"], "file": r["file"], "id": n, "box": box, "paddle": s["a"], "raw": a, "qwen": s["b"], "base": t, "sure": round(min(conf or [1]), 3),
                    "doubts": s["doubts"], "agree": bare(s["a"]) == bare(s["b"]), "mark": "хорошо" if (ref := s["b"] if base is None else t) is not None and bare(ref) == bare(s["a"]) else "спорно"})
    return out


def mark():
    F = {(b, f["id"]): [x for x in f.get("blocks") or [] if x.get("box")] for b, f in figures()}; D = json.loads(READ.read_text(encoding="utf-8"))
    with ProcessPoolExecutor(4) as ex:
        R = [b for part in ex.map(one, [(r, None if NEW else F[(r["book"], r["fig"])]) for r in D]) for b in part]
    BLOCKS.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"рисунков {len(D)}, блоков {len(R)}, хорошо {sum(b['mark'] == 'хорошо' for b in R)}, спорно {sum(b['mark'] == 'спорно' for b in R)}")


if __name__ == "__main__":
    {"read": read, "mark": mark}[sys.argv[1]]()
