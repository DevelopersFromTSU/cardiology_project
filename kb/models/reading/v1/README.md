---
base_model: PaddlePaddle/PaddleOCR-VL-1.8
library_name: peft
tags: [lora]
---

# Чтение блоков рисунков: добавка LoRA к PaddleOCR-VL 1.8

Обучена на 6432 вырезах с точным текстом из книг РКО (`scripts/reading/make_train.py`), 25 минут на видеокарте 4 ГБ (`scripts/reading/train_paddlevl.py`).
На 197 проверочных вырезах без ошибок: 174 до обучения, 185 после. Подробно — `docs/PICTURES_AND_JOINTS.md`.

Включение: `KB_READER=paddlevl:models/reading/v1`.
