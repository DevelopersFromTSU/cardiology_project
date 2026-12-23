"""Все пути проекта в одном месте. Скрипты запускаются из любой папки."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]          # папка kb/
DATASET = Path(os.environ.get("KB_DATASET") or ROOT / "data" / "dataset")      # тестовая копия сервиса подменяет папку; внутри: <тип>/<имя>.png + <имя>.blocks.json, index.csv
TEST_IMAGES = ROOT / "data" / "test_images"         # картинки для ручной проверки (без разметки)
MODELS = ROOT / "models"                            # models/<тег>/checkpoint_best_total.pth
WORK = ROOT / "work"                                # всё генерируемое: coco, rfdetr_ds, предсказания
GEN = Path(os.environ.get("KB_HOME") or WORK)        # выгрузка набора для обучения: у тестовой копии своя
COCO = GEN / "coco"
RFDETR_DS = GEN / "rfdetr_ds"
YOLO_DS = WORK / "yolo_ds"                          # набор для DocLayout-YOLO (export_yolo.py)
DEFAULT_MODEL = "v7"

def ckpt(tag):
    """Путь к весам по тегу (v6) или по явному пути к .pth."""
    p = Path(tag)
    if p.suffix == ".pth": return p
    return MODELS / tag / "checkpoint_best_total.pth"

def num_classes(path):
    """Число классов головы в весах: 2 у старых моделей (v5, v6: block/label), 1 у новых."""
    import torch
    c = torch.load(path, map_location="cpu", weights_only=False)
    return c["model"]["class_embed.bias"].shape[0] - 1
