# Бэкенд стенда (FastAPI)

LLM — YandexGPT, Qwen Cloud или локальная модель в контуре университета; переключается в `.env` переменной
`LLM_PROVIDER` = `yandex` | `qwen` | `local` (по умолчанию `yandex`).

Связывает React-фронтенд (`frontend/`) с RAG-пайплайном:

```
анкета (.docx/.pdf/.txt/.md)
  → извлечение фактов (LLM, промпт из прежнего app.py)
  → rewrite_patient_query (LLM) → hybrid_search (Qdrant + BGE-M3 + реранкер, 15–30 фрагментов)
  → черновик протокола (LLM): тезисы по разделам + номера фрагментов + дословные цитаты
  → проверка цитат: цитата должна реально находиться в указанном фрагменте
```

Чат (уточняющие вопросы и Q&A по рекомендациям): вопрос → `hybrid_search` (10 фрагментов) → ответ LLM
потоком (SSE) со ссылками `[n]`, где n — номер фрагмента (rank).

## Запуск

1. Поднять Qdrant: `cd pipeline && docker compose up -d`
2. Заполнить в `.env` (корень проекта) настройки выбранной модели — `LLM_PROVIDER` и ключи Яндекса или Qwen (см. ниже).
3. Из **корня проекта**, в своём `.venv`:
   ```
   uvicorn backend.main:app --port 8000
   ```
4. Во втором терминале: `cd frontend && npm run dev` → http://localhost:5173 (запросы `/api` проксируются на 8000).

Проверка, что сервер жив: http://localhost:8000/api/health, документация API: http://localhost:8000/docs

## Настройки (.env в корне проекта)

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `LLM_PROVIDER` | `yandex` | какая модель работает: `yandex` (YandexGPT), `qwen` (Qwen Cloud), `local` (сервер университета) |
| `LOCAL_LLM_BASE_URL` | — | адрес сервера модели университета, с `/v1` на конце |
| `LOCAL_LLM_API_KEY` | `none` | ключ сервера (если ключа нет — `none`) |
| `LOCAL_LLM_MODEL` | `qwen3.8-27b-q4km` | имя модели на сервере |
| `LOCAL_LLM_ENABLE_THINKING` | `false` | режим рассуждений Qwen3 (`<think>` из ответа вырезается) |
| `LOCAL_LLM_TIMEOUT` | `300` | таймаут запроса, с |
| `YANDEX_API_KEY` | — | API-ключ Yandex AI Studio |
| `YANDEX_FOLDER_ID` | — | ID каталога Yandex Cloud |
| `YANDEX_MODEL_URI` | `gpt://<каталог>/yandexgpt-lite/latest` | модель Яндекса (YandexGPT Lite 5) |
| `QWEN_API_KEY` (или `DASHSCOPE_API_KEY`) | — | ключ Qwen Cloud |
| `QWEN_BASE_URL` | `https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1` | адрес API |
| `QWEN_MODEL` | `qwen3.8-27b` | модель |
| `QWEN_ENABLE_THINKING` | `true` | режим рассуждений (медленнее; `false` — быстрее) |
| `RAG_DRAFT_TOP_K` / `RAG_CHAT_TOP_K` | `30` для Qwen Cloud, иначе `15` / `10` | сколько фрагментов КР брать (окно YandexGPT Lite — 32k токенов; у локальной модели — как настроен сервер) |
| `BACKEND_MAX_FILE_MB` | `20` | лимит файла |
| `BACKEND_DATA_DIR` | `backend/data` | где лежат SQLite и загруженные анкеты |
| `BACKEND_FAKE_RAG`, `BACKEND_FAKE_LLM` | выкл. | заглушки для проверки связки без Qdrant/ключа |

Проверить интерфейс без Qdrant и без ключа (PowerShell):
```
$env:BACKEND_FAKE_RAG="1"; $env:BACKEND_FAKE_LLM="1"; uvicorn backend.main:app --port 8000
```

## Устройство

| Файл | Что делает |
|---|---|
| `main.py` | эндпоинты (контракт — `frontend/ТЗ-правки.md`), SSE-чат, «Стоп» сохраняет частичный ответ |
| `processing.py` | фоновая обработка файлов в одном потоке (модели тяжёлые — анкеты пакета идут по очереди) |
| `drafting.py` | анкета → факты → поиск → черновик; проверка цитат |
| `prompts.py` | промпты (из прежнего Streamlit `app.py`, отчёт врача переведён в JSON-тезисы) |
| `llm.py`, `rag.py` | вызовы LLM (`pipeline/pipeline3_retrieve/llm_client.py` → `yandex_client.py` / `qwen_client.py` / `local_client.py`) и `retriever.py` |
| `parsing.py` | текст из .docx (включая таблицы), .pdf (текстовый слой), .txt/.md |
| `exporting.py` | экспорт в .docx/.txt |
| `storage.py` | SQLite: сессии, сообщения, черновики, разметка, пакеты |

Статусы проверки тезиса: «Подтверждён источником» — все цитаты найдены в своих фрагментах;
«Требует проверки» — у рекомендации нет источника, цитата не найдена или ссылка на несуществующий фрагмент;
«Без проверки по КР» — факт из анкеты (сверять не с чем).
«Перепроверить» у ответа в чате проверяет, что все ссылки `[n]` ведут на реально переданные фрагменты.

Если сервер остановили во время обработки, при следующем запуске такие файлы получают статус «Ошибка»
с кнопкой «Повторить».

Анкеты — персональные данные. Они хранятся локально в `backend/data/` (в git не попадают), но текст
уходит в облачную модель (Yandex Cloud или Qwen Cloud) — для пилота с ТКНЦ это нужно согласовать.
С `LLM_PROVIDER=local` текст анкет не покидает контур университета.

## Модели и провайдеры (выбор в интерфейсе)

Модель для всего стенда выбирается в шапке интерфейса; шестерёнка рядом открывает настройку провайдеров
(добавить, изменить ключ, адрес и список моделей, проверить модель, удалить). Поддерживаются YandexGPT, Qwen Cloud,
Google Gemini, GigaChat и свой OpenAI-совместимый сервер.

- Реестр лежит в `backend/data/providers.json` (в git не попадает, права 600). При первом запуске он
  заполняется из `.env`; после этого правки идут только через интерфейс, `.env` для моделей больше не читается.
- API: `GET /api/llm`, `POST/PUT/DELETE /api/llm/providers[/{id}]`, `PUT /api/llm/active`,
  `POST /api/llm/providers/{id}/test`. Ключи наружу не отдаются.
- Скрипты оценки (`python -m eval.run_eval`) на время прогона закрепляют выбранную пару, поэтому переключение
  в интерфейсе их не затрагивает; другую модель можно задать флагами `--provider` и `--model`.
