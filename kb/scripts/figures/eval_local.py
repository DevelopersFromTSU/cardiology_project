"""Оценка локального описания картинок (--vision cv) на 85 картинках 10 книг РКО (пункт 3.7 docs/PLAN_LOCAL.md).

Эталон — figures.json книг: тип и текст, сверенные человеком с картинкой (у всех 85 есть отметка в figures_checked.json).

    python scripts/figures/eval_local.py            # прогон (ответы кэшируются в work/eval_local/) и таблица
    python scripts/figures/eval_local.py --force    # заново
    python scripts/figures/eval_local.py --kind-gold   # тип берётся из эталона: качество разбора без ошибок типа

Меры по каждой картинке:
  тип     — совпал ли тип с эталоном;
  слова   — доля слов эталона (от 3 букв, без регистра, ё = е), которые есть в описании; точность — доля слов описания,
            которые есть в эталоне;
  числа   — доля чисел эталона, которые есть в описании; «лишние» — числа описания, которых в эталоне нет (кандидаты
            в ошибки чтения);
  связи блок-схем здесь не меряются: по тексту описаний они сопоставляются ненадёжно (одинаковые блоки «МНО<2,0»,
            составные блоки эталона, шум OCR); их меряет flow_gold.py eval по ручной разметке 15 схем;
  пометки — сколько сомнений («проверить») выдал разбор; время — секунд на картинку на CPU.
"""
import argparse
import glob
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figures_local  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/eval_local"
WORD = re.compile(r"[а-яa-z]{3,}")
NUM = re.compile(r"\d+(?:[.,]\d+)?")


# служебные слова, которыми разметчик описывал устройство картинки («Колонки (возраст слева направо)», «Текст на
# картинке, не вошедший в описание») — на самой картинке их нет
STOP = {"колонки", "колонка", "строки", "строка", "сверху", "снизу", "вниз", "вверх", "слева", "справа", "направо",
        "налево", "цвета", "цвет", "текст", "картинке", "картинка", "вошедший", "вошедшие", "описание", "описании",
        "блоки", "блок", "стрелка", "стрелки", "рисунок", "рисунке", "схема", "схеме", "ячейки", "ячейка"}


def words(t):
    return set(WORD.findall(t.lower().replace("ё", "е"))) - STOP


def numbers(t):
    return {n.replace(",", ".") for n in NUM.findall(t)}


def figures():
    for f in sorted(glob.glob(str(ROOT / "work/pipeline/*/figures.json"))):
        folder = Path(f).parent
        for o in json.load(open(f, encoding="utf-8")):
            yield folder, o


def run(force=False, kind_gold=False):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for folder, o in figures():
        png = folder / o["file"]
        key = OUT / f"{folder.name[:40]}_{png.stem}{'_kg' if kind_gold else ''}.json"
        if key.exists() and not force:
            r = json.loads(key.read_text(encoding="utf-8"))
        else:
            t0 = time.time()
            d = figures_local.describe(str(png), kind=o["kind"] if kind_gold else None)
            r = {"kind": d["kind"], "title": d["title"], "text": d["text"], "doubts": len(d["doubts"]),
                 "doubt_kinds": [x.get("kind", "edge") for x in d["doubts"]],
                 "seconds": round(time.time() - t0, 1)}
            key.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        gold = (o.get("title") or "") + "\n" + o["text"]
        mine = (r["title"] or "") + "\n" + r["text"]
        gw, mw, gn, mn = words(gold), words(mine), numbers(gold), numbers(mine)
        rows.append({"book": folder.name, "file": png.name, "gold_kind": o["kind"], "kind": r["kind"],
                     "w_rec": len(gw & mw) / max(1, len(gw)), "w_prec": len(gw & mw) / max(1, len(mw)),
                     "n_rec": len(gn & mn) / len(gn) if gn else None, "n_extra": len(mn - gn), "n_gold": len(gn),
                     "doubts": r["doubts"], "doubt_kinds": r.get("doubt_kinds", []), "seconds": r["seconds"]})
        print(f"{folder.name[:28]:28} {png.name:14} {o['kind']:11} -> {r['kind']:11} слова {rows[-1]['w_rec']:.2f} "
              f"числа {'-' if rows[-1]['n_rec'] is None else round(rows[-1]['n_rec'], 2)} "
              f"{r['seconds']} с", flush=True)
    report(rows)
    return rows


def report(rows):
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    by = defaultdict(list)
    for r in rows:
        by[r["gold_kind"]].append(r)
    print(f"\n{'тип':12} {'шт':>3} {'тип верен':>9} {'слова':>6} {'точн.':>6} {'числа':>6} {'лишних чисел':>13} {'пометок':>8} {'с/шт':>6}")
    for k, rs in sorted(by.items(), key=lambda t: -len(t[1])) + [("ВСЕГО", rows)]:
        nr = [r["n_rec"] for r in rs if r["n_rec"] is not None]
        print(f"{k:12} {len(rs):>3} {sum(r['kind'] == r['gold_kind'] for r in rs):>9} {mean([r['w_rec'] for r in rs]):>6.2f} "
              f"{mean([r['w_prec'] for r in rs]):>6.2f} {mean(nr):>6.2f} {sum(r['n_extra'] for r in rs):>13} "
              f"{sum(r['doubts'] for r in rs):>8} {mean([r['seconds'] for r in rs]):>6.1f}")
    from collections import Counter
    kinds = Counter(k for r in rows for k in r["doubt_kinds"])
    names = {"edge": "связь схемы", "cell": "число шкалы", "ocr": "OCR не уверен в числе", "loose": "блок без связей",
             "reading": "текст по порядку чтения"}
    flagged = Counter(k for r in rows for k in set(r["doubt_kinds"]))
    print("\nпометки: " + "; ".join(f"{names.get(k, k)} — {n} (картинок {flagged[k]})" for k, n in kinds.most_common()))
    print(f"картинок хотя бы с одной пометкой: {sum(1 for r in rows if r['doubt_kinds'])} из {len(rows)}")
    print("\nсвязи блок-схем: python scripts/figures/flow_gold.py eval (ручная разметка 15 схем)")
    wrong = [r for r in rows if r["kind"] != r["gold_kind"]]
    if wrong:
        print("тип не совпал: " + ", ".join(f"{r['book'][:12]} {r['file']} {r['gold_kind']}->{r['kind']}" for r in wrong))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--kind-gold", action="store_true")
    a = ap.parse_args()
    run(a.force, a.kind_gold)
