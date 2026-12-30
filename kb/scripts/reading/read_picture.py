"""Картинка -> рамки детектора -> текст местной моделью -> картинка с пометками. Без облака.
    python scripts/reading/read_picture.py <картинка.png> [ещё картинки] [--reader paddlevl:models/reading/v1]
Результат в work/reading/pictures/<имя>.png (зелёные рамки — прочитано уверенно, оранжевые с номером — проверить глазами), .json и .txt"""
import argparse, json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/pipeline")]
import figures_read, readers

ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--reader", default="paddlevl"); a = ap.parse_args()
out = ROOT / "work/reading/pictures"; out.mkdir(parents=True, exist_ok=True)
imgs = [Image.open(f).convert("RGB") for f in a.files]; boxes = [figures_read.detect(im) for im in imgs]
import torch
figures_read._detector.clear(); torch.cuda.empty_cache()              # детектор и модель чтения вместе в 4 ГБ помещаются впритык
for f, im, bs in zip(a.files, imgs, boxes):
    R = readers.read_checked([im.crop((max(0, b[0] - 3), max(0, b[1] - 3), b[2] + 3, b[3] + 3)) for b in bs], a.reader); k = max(1, 1400 / im.width); big = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    d = ImageDraw.Draw(big); ft = ImageFont.truetype("arialbd.ttf", 20)
    for i, (b, r) in enumerate(zip(bs, R), 1):
        q = [v * k for v in b]; c = (230, 110, 0) if r["doubts"] else (0, 150, 60); d.rectangle(q, outline=c, width=4 if r["doubts"] else 2)
        if r["doubts"]:
            w = d.textlength(str(i), font=ft); d.rectangle((q[0], q[1] - 24, q[0] + w + 8, q[1]), fill=c); d.text((q[0] + 4, q[1] - 24), str(i), fill="white", font=ft)
    n = Path(f).stem; big.save(out / f"{n}.png"); (out / f"{n}.json").write_text(json.dumps([{"id": i, "box": b, **r} for i, (b, r) in enumerate(zip(bs, R), 1)], ensure_ascii=False, indent=1), encoding="utf-8")
    bad = [(i, r) for i, r in enumerate(R, 1) if r["doubts"]]
    (out / f"{n}.txt").write_text("\n".join(f"{i}. {r['text']}" for i, r in enumerate(R, 1)) + "\n\nПРОВЕРИТЬ:\n" + "\n".join(f"{i}. {r['text']!r} — " + "; ".join(f"{x['what']}: {x['why']}" for x in r["doubts"]) for i, r in bad), encoding="utf-8")
    print(f"{n}: блоков {len(R)}, на проверку {len(bad)}, исправлено слов {sum(len(r['fixes']) for r in R)}")
    for i, r in bad:
        print(f"   {i}. {r['text']!r} — " + "; ".join(f"{x['what']!r}: {x['why']}" for x in r["doubts"]))
