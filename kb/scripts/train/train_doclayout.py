"""Дообучение DocLayout-YOLO на нашей разметке (класс block). Запуск из корня проекта:
    python scripts/train/train_doclayout.py [тег] [эпох] [imgsz] [веса]      по умолчанию: dl1 60 1024; [веса] - .pt для старта (например models/dl2/weights/last.pt), иначе DocStructBench
Данные: work/yolo_ds (scripts/data/export_yolo.py). Результат: models/<тег>/weights/{best,last}.pt
Старт с весов DocStructBench (doclayout_yolo_docstructbench_imgsz1024.pt, ~41 МБ, Hugging Face juliozhao/DocLayout-YOLO-DocStructBench):
если файла нет в models/doclayout_base, он скачивается один раз (кэш без ссылок, в папку проекта на диске D).
Прерванное продолжается той же командой (берёт models/<тег>/weights/last.pt)."""
import os, sys
_SP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".venv", "Lib", "site-packages")
if os.path.isdir(_SP) and _SP not in sys.path: sys.path.insert(0, os.path.abspath(_SP))   # пакеты .venv без ручной PYTHONPATH
os.environ.setdefault("DISABLE_KERNEL_MAPPING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")   # старый код ultralytics грузит веса не по новым правилам torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import MODELS, YOLO_DS

tag = sys.argv[1] if len(sys.argv) > 1 else "dl1"
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 60
imgsz = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
from doclayout_yolo import YOLOv10
from doclayout_yolo.utils import SETTINGS
SETTINGS["wandb"] = False      # wandb не принимает путь с \ и : в имени проекта; ClearML не настроен. Логи остаются в TensorBoard и results.csv
SETTINGS["clearml"] = False
for _k in ("mlflow", "comet", "dvc", "neptune", "raytune", "hub"):   # сторонние логгеры не нужны; mlflow ругается на файловое хранилище
    if _k in SETTINGS: SETTINGS[_k] = False
import numpy as _np
if not hasattr(_np, "trapz"): _np.trapz = _np.trapezoid   # numpy 2.x убрал trapz, а метрики пакета (2024) его зовут
import doclayout_yolo.engine.trainer as _T
import doclayout_yolo.nn.tasks as _tasks
_tasks.BaseModel.fuse = lambda self, verbose=True: self   # слияние conv+bn ломает слой G2L_CRM (он берёт bn вручную)
_T.check_amp = lambda model: True   # проверка AMP качает yolov8n.pt по мёртвой ссылке; смешанная точность на RTX 3050 Ti работает

last = MODELS / tag / "weights" / "last.pt"
if last.exists():
    print("Продолжаю с", last)
    YOLOv10(str(last)).train(resume=True)
    sys.exit()
base_dir = MODELS / "doclayout_base"
base = base_dir / "doclayout_yolo_docstructbench_imgsz1024.pt"
if not base.exists():
    from huggingface_hub import hf_hub_download
    base_dir.mkdir(parents=True, exist_ok=True)
    hf_hub_download("juliozhao/DocLayout-YOLO-DocStructBench", "doclayout_yolo_docstructbench_imgsz1024.pt", local_dir=str(base_dir))
if len(sys.argv) > 4 and sys.argv[4] != '-':
    base = Path(sys.argv[4]).resolve()
TUNED = 'tuned' in sys.argv[5:]   # разогрев 1 эпоха, без мозаики, lr0 0.0002
ANNEAL = 'anneal' in sys.argv[5:]  # доводка: lr 0.0003 -> ~0 за все эпохи, без мозаики, короткий разогрев (для 5-8 эпох от недоученных весов)
print("Старт с весов:", base)
model = YOLOv10(str(base))
# 4 ГБ: batch 2. Текст не зеркалим (fliplr=0, flipud=0). AdamW с малым lr - мой выбор для батча 2 (в статье SGD 0.02-0.04 при батче 64).
model.train(data=str(YOLO_DS / "data.yaml"), epochs=epochs, imgsz=imgsz, batch=2, device=0, workers=0,
            optimizer="AdamW", lr0=0.0003 if ANNEAL else (0.0002 if TUNED else 0.0005),
            warmup_epochs=0.5 if ANNEAL else (1.0 if TUNED else 3.0), mosaic=0.0 if (TUNED or ANNEAL) else 1.0,
            close_mosaic=0 if ANNEAL else 10,
            fliplr=0.0, flipud=0.0, patience=0,
            project=str(MODELS), name=tag, exist_ok=False, plots=False)
