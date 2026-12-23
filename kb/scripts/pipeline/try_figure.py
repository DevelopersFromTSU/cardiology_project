"""Один рисунок через три прохода на выбранной модели, с показом каждого шага.
    python scripts/pipeline/try_figure.py <картинка.png> <vision> [--gt]      vision: qwen | local | openrouter:<модель>
--gt: рамки берутся из разметки (<имя>.blocks.json, класс block), а не от детектора (чтобы проверять модель, а не детектор).
Результат печатается и пишется в work/try_figure/<имя>__<модель>.json"""
import json, re, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/pipeline"))
import figures_read as fr

png_path, vision = Path(sys.argv[1]), sys.argv[2]
boxes = None
if "--gt" in sys.argv:
    j = json.loads(png_path.with_suffix(".blocks.json").read_text(encoding="utf-8"))
    boxes = fr.reading_order([[int(v) for v in b["box"]] for b in j["blocks"] if b.get("cls", "block") == "block"])
t0 = time.time()
r = fr.read_figure(png_path.read_bytes(), vision, boxes=boxes)
sec = time.time() - t0
print(f"блоков после детектора/разметки: {len(r['read'])}, после сверки: {len(r['blocks'])}, время {sec:.0f} с")
for k, (sec_, n_) in r["timing"].items():
    print(f"  проход {k}: {sec_} с, запросов {n_}")
print("СВЕРКА:", r["review"])
print("ТИП:", r["kind"], "| ЗАГОЛОВОК:", r["title"])
print("НЕ ВОШЛО В ОПИСАНИЕ:", r.get("missing"))
print("---- ОПИСАНИЕ ----\n" + r["text"])
out = ROOT / "work/try_figure"; out.mkdir(parents=True, exist_ok=True)
(out / f"{png_path.stem}__{re.sub(r'[^A-Za-z0-9]+', '_', vision)}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
