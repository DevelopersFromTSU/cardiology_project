"""Дообучение RF-DETR. Запуск из корня проекта:
    python scripts/train/train_rfdetr.py [nano|small] [resolution] [тег] [эпох] [старт_с_тега]
Дообучение с v6 (веса models/v6, lr 5e-5), результат в models/v7:
    python scripts/train/train_rfdetr.py nano 512 v7 30 v6
С нуля (базовые веса COCO скачает библиотека, нужен интернет), результат в models/new1:
    python scripts/train/train_rfdetr.py nano 512 new1 60
Данные: work/rfdetr_ds (сначала scripts/data/export_coco.py и prep_rfdetr.py).
RTX 3050 4 ГБ: nano, batch 2, grad_accum 8. Если OOM - снизь resolution (512 -> 448) или batch до 1.
Можно прервать (Ctrl+C) или выключить ноутбук: чекпоинт пишется каждую эпоху.
Чтобы продолжить прерванное - запусти ту же команду снова: скрипт сам возьмёт last.ckpt из models/<тег>."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import MODELS, RFDETR_DS, ckpt
from rfdetr import RFDETRNano, RFDETRSmall
size = sys.argv[1] if len(sys.argv) > 1 else "nano"
res = int(sys.argv[2]) if len(sys.argv) > 2 else 512   # кратно 32
cls = {"nano": RFDETRNano, "small": RFDETRSmall}[size]
init = sys.argv[5] if len(sys.argv) > 5 else ""         # с чьих весов стартовать: models/<init>/checkpoint_best_total.pth
if init:
    w = ckpt(init)
    if not w.exists():
        sys.exit(f"нет весов {w}")
    print("Старт с весов:", w)
    model = cls(pretrain_weights=str(w), resolution=res, num_classes=1)
else:
    model = cls(resolution=res, num_classes=1)
ds = RFDETR_DS
tag = sys.argv[3] if len(sys.argv) > 3 else ""          # имя прогона: models/<tag>, старые не трогаются
epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 40
if not tag: sys.exit("укажите тег прогона, например v7")
out = MODELS / tag
kw = {}
# новая RF-DETR (Lightning) пишет last.ckpt, старая - checkpoint.pth
ck = next((out / n for n in ("last.ckpt", "checkpoint.pth") if (out / n).exists()), None)
if ck:
    kw["resume"] = str(ck)
    print("Продолжаю с чекпоинта:", ck)
elif out.exists() and any(out.iterdir()):
    sys.exit(f"Папка {out} не пустая, а чекпоинта для продолжения нет - дай прогону другое имя")
model.train(dataset_dir=str(ds), epochs=epochs, batch_size=2, grad_accum_steps=8, lr=(5e-5 if init else 1e-4),
            output_dir=str(out), num_workers=0, **kw)
