# База знаний: обработка книг, правка на сайте, обучение RF-DETR

PDF клинических рекомендаций превращаются в разделы, чанки, таблицы и описания картинок, а сервис отдаёт их сайту (раздел «База знаний»). Как это устроено внутри — [docs/PIPELINE.md](docs/PIPELINE.md).

## Запуск

Нужен запущенный Qdrant (порт 6333).

```bash
.\kb.ps1          # Windows, из папки kb
bash kb.sh        # Ubuntu
```

Сервис слушает `127.0.0.1:8010`. Авторизации нет: наружу порт не открывать.

## Первый запуск на новой машине

1. Веса моделей лежат в Git LFS: `git lfs install`, затем `git lfs pull`. Без этого вместо весов будут файлы по 130 байт.
2. Python 3.11–3.13 и библиотеки: `pip install fastapi uvicorn python-multipart qdrant-client torch transformers peft pymupdf numpy pillow openai rfdetr rapidocr-onnxruntime`. Окружение ищется в `kb/.venv`, затем в `.venv` проекта.
3. Модели поиска с Hugging Face: `deepvk/USER-bge-m3` и `BAAI/bge-reranker-v2-m3`. Папку с ними укажите в `.env.kb` (`HF_HOME`, образец `.env.kb.example`).
4. Ключ модели, которая читает картинки и пишет резюме: скопируйте `.env.gemini.example` в `.env.gemini` (или `.env.qwen.example` в `.env.qwen`) и впишите ключ. Без ключа работают просмотр, правка и поиск.
5. Загрузить книги в Qdrant: `python scripts/report/load_qdrant.py`. На видеокарте это несколько минут, на процессоре заметно дольше.

## Папки

```
kb.ps1, kb.sh     запуск сервиса
scripts/
  pipeline/       PDF -> разделы, таблицы, картинки, чанки, дерево, оценка чанков
  kb/             сервис для сайта: правки, поиск, метрики, набор RF-DETR
  report/         загрузка в Qdrant, поиск таблиц целиком, пробный отчёт по пациенту
  tables/         стыки таблиц между страницами и обучение модели для них
  data, synth, train, infer, eval, common     набор картинок и обучение RF-DETR
work/pipeline/    готовые книги, ручные правки и их история, резюме — НЕ УДАЛЯТЬ
work/kb/          вопросы и оценки для метрик поиска
data/dataset/     размеченные картинки: <тип>/<имя>.png + <имя>.blocks.json, список в index.csv
models/           v7 — детектор блоков, joints_lora_v7_real — стыки таблиц
rules/            правила разметки картинок
tests/kb/         python -m unittest discover -s tests/kb
```

Исходные PDF лежат в `../pipeline/data`. Книга, загруженная через сайт, хранит PDF в `work/kb/pdf`, эта папка в git не попадает: чтобы поделиться книгой, положите её PDF в `../pipeline/data`.

Правки с сайта меняют файлы в `work/pipeline/<книга>/` (`edits.json`, `history.jsonl`, `summaries.json`, `final/`). Чтобы их увидел коллега, их нужно закоммитить, а ему после `git pull` нажать «Обновить поиск» у этой книги.

## Чего нет в репозитории

Репозиторий открытый, поэтому в git не попадают: ключи (`.env.*`), сценарии и отчёты по пациентам (`work/report`), 28 рисунков из рекомендаций ESC (авторские права). Без рисунков ESC в проверочной части набора 22 картинки вместо 29, и F1 детектора нельзя сравнивать со значениями, посчитанными на полном наборе.

## Разметка картинок

`{"image": "<имя>.png", "size": [W, H], "type": "...", "blocks": [{"box": [x1, y1, x2, y2], "cls": "block|ignore", "rot": 0}]}`
Рамка плотно по тексту, один класс `block`. `ignore` — зона, которую модель не учит, а проверка не штрафует (например, поле кружков в матрицах риска). Типы: flowchart, table, score2, stepwise, infographic.

Добавлять картинки и обучать проще на сайте: «База знаний» → «Картинки для обучения». Вручную:

```bash
python scripts/data/export_coco.py                        # data/dataset -> work/coco
python scripts/data/prep_rfdetr.py                        # work/coco -> work/rfdetr_ds
python scripts/train/train_rfdetr.py nano 512 v8 30 v7    # дообучить с v7 -> models/v8
python scripts/eval/eval_by_type.py v8                    # качество по типам на проверочной части
```

Новая модель сохраняется в `models/<тег>` и в git сама не попадает: добавьте её папку в `kb/.gitignore` рядом с `v7`.
