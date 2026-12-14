# Архитектура CardiologyV2

Система готовит для кардиолога **черновик предварительной записи** по анкете, которую пациент заполняет до приёма. Черновик опирается на клинические рекомендации (КР) Минздрава и РКО: у тезисов, взятых из КР, стоит дословная цитата с документом, разделом и страницей. Программа проверяет каждую цитату. Окончательное решение принимает врач.

Диаграммы написаны на Mermaid: GitHub, GitLab, PyCharm и VS Code с расширением показывают их картинками прямо в этом файле.

Состояние на 14.12.2026.

---

## 1. Общая схема

Система состоит из двух независимых частей:

- **Подготовка базы знаний** (офлайн, один раз на книгу): PDF клинических рекомендаций превращаются в фрагменты с векторами в базе Qdrant.
- **Стенд** (онлайн): анкета превращается в черновик записи. Стенд читает базу знаний, но не меняет её.

```mermaid
flowchart LR
    subgraph offline["Подготовка базы знаний (pipeline/)"]
        PDF["10 КР в PDF<br/>pipeline/data/"] --> P1["pipeline1_extract<br/>разбор страниц, таблиц,<br/>картинок (Gemini)"]
        P1 --> JSON["JSON по страницам<br/>pipeline/result/&lt;книга&gt;/"]
        JSON --> P2["pipeline2_vectorize<br/>нарезка на фрагменты,<br/>векторы BGE-M3"]
    end

    P2 --> Q[("Qdrant<br/>коллекция medical_docs<br/>dense + sparse векторы")]

    subgraph online["Стенд"]
        PAT(["Пациент"]) --> SURV["Анкета /survey<br/>(React)"]
        DOC(["Врач / исследователь"]) --> UI["Интерфейс стенда<br/>(React, frontend/)"]
        SURV --> API
        UI <--> API["Бэкенд FastAPI<br/>backend/"]
        API <--> DB[("SQLite<br/>backend/data/stand.sqlite3")]
        API --> RET["Поиск и реранкер<br/>pipeline3_retrieve/retriever.py"]
        API --> LLM["Клиенты LLM<br/>pipeline3_retrieve/*_client.py"]
    end

    RET --> Q
    LLM --> PROV["Модели: Ollama (локально),<br/>OpenRouter, YandexGPT, Qwen,<br/>Gemini, GigaChat"]

    subgraph evalbox["Оценка качества (eval/)"]
        EV["run_eval.py — прогон анкет<br/>rubric_batch.py — сверка с эталонами"]
    end
    EV --> API
```

---

## 2. Подготовка базы знаний

Запускается вручную по одной книге. Результат каждого шага лежит в файлах, поэтому шаги можно повторять по отдельности.

```mermaid
flowchart TD
    A["PDF книги"] --> B["parser.py: страница → блоки<br/>(Docling + PyMuPDF; зоны таблиц по линиям)"]
    B --> C{"Тип блока"}
    C -->|текст| D["abbreviations.py: расшифровка сокращений<br/>refiner.py: очистка текста (Gemini)"]
    C -->|картинка или таблица| E["vision.py: классификация<br/>(блок-схема / матрица / таблица)<br/>→ оцифровка в текст (Gemini)"]
    D --> F["refiner.py: тема и теги страницы"]
    E --> F
    F --> G["result/&lt;книга&gt;/page_N.json<br/>{page, topic, tags, refined_text}"]
    G -.->|"страница плохо разобралась"| H["smart_reparse_service.py:<br/>повторный разбор с контекстом<br/>соседних страниц"]
    H -.-> G
    G --> I["vectorizer.py: склейка страниц,<br/>нарезка по 1500 символов с перекрытием 250,<br/>префикс «Трактат | Стр | Тема»"]
    I --> J["BGE-M3: dense 1024 + sparse (лексические веса)"]
    J --> K[("Qdrant: medical_docs<br/>payload: book, pages, topic, text")]
```

Важно:
- Извлечение (pipeline1) работает через облачную модель Gemini. Стенд её для этого не использует.
- В `pipeline/result/` разобраны все 10 КР, но в коллекцию `medical_docs` попали не все. В выдаче поиска встречались 6 книг: ОКСбпST, ИБС, ХСН, АГ, ЖНР, Липиды. Есть также 347 фрагментов `unknown_book` — старая копия КР по АГ без названия книги. Проверка и удаление: `eval/unknown_book.py`.

---

## 3. Обработка анкеты: от файла до черновика

Анкета попадает в стенд одним из двух путей: пациент заполняет её на `/survey`, или исследователь загружает файл `.txt/.docx/.pdf`. Обработка идёт в фоне, в одном рабочем потоке: модели поиска тяжёлые, и параллельная работа на одной машине исчерпает память.

```mermaid
sequenceDiagram
    autonumber
    actor U as Врач / исследователь
    participant FE as Интерфейс (React)
    participant API as main.py (FastAPI)
    participant W as processing.py<br/>(фоновый поток)
    participant D as drafting.py
    participant L as LLM
    participant R as rag.py + retriever.py
    participant Q as Qdrant
    participant S as storage.py (SQLite)

    U->>FE: загружает анкету
    FE->>API: POST /api/sessions/{id}/files
    API->>S: файл и сессия
    API->>W: submit(session)
    FE-->>API: опрос статуса GET /api/sessions/{id}
    W->>W: parsing.py: текст из файла
    W->>D: build_draft(анкета)
    D->>L: шаг facts: FACTS_PROMPT → факты по 8 разделам
    D->>D: intents.py: цели поиска по правилам<br/>(красные флаги, маршрут, диагностика, безопасность, факторы риска)
    D->>R: search_intents(цели)
    R->>Q: гибридный поиск по каждой цели
    R->>R: реранкер bge-reranker-v2-m3, квоты по целям, дубли
    R-->>D: фрагменты КР с разделом и страницей
    D->>D: calc.py: ИМТ и пачка-лет (не доверяем модели)
    D->>L: шаг draft: DRAFT_PROMPT + анкета + факты + расчёты + фрагменты
    L-->>D: JSON {statements: [...]}
    alt ответ не JSON
        D->>L: draft_retry: «верни только JSON»
    end
    alt нет разделов 5–8 или тезисов меньше 18
        D->>L: draft_incomplete: «ответ неполный, верни все разделы»
    end
    D->>D: проверка цитат: дословно ли цитата есть во фрагменте<br/>(с числами — только точное совпадение)
    D-->>W: тезисы, фрагменты, токены, время, предупреждение
    W->>S: черновик, системное сообщение с метриками,<br/>полные запросы к модели (llm_calls)
    FE->>API: GET /draft, /messages, /llm-calls
    FE-->>U: черновик, источники, метрики, запросы
```

### Черновик

Восемь разделов, порядок задан в `prompts.py` (`DRAFT_SECTIONS`):

| № | Раздел | Источник КР |
|---|---|---|
| 1 | Жалобы | нет, факты из анкеты |
| 2 | Анамнез заболевания | нет |
| 3 | Анамнез жизни и факторы риска | нет (ИМТ и пачка-лет из `calc.py`) |
| 4 | Принимаемые препараты | только для предупреждений о безопасности |
| 5 | Предварительная клиническая оценка | да, для главной гипотезы |
| 6 | Тактика и план обследования | да |
| 7 | Что необходимо уточнить при очном осмотре | нет, вопросы врача |
| 8 | Предварительная формулировка для медицинской карты | нет |

У тезиса есть `kind`: `fact` (из анкеты) или `recommendation` (из КР, с цитатой). Статусы проверки (`verification`):
- `ok` — все цитаты найдены во фрагментах;
- `failed` — цитата не найдена или у рекомендации нет источника;
- `pending` — факт из анкеты, по КР не проверяется.

---

## 4. Поиск по базе знаний

```mermaid
flowchart TD
    A["Анкета"] --> B["intents.py: правила по ответам анкеты"]
    B --> C1["Красные флаги<br/>(новая или нарастающая боль,<br/>боль в покое, обмороки…)"]
    B --> C2["Маршрут<br/>(подозрение на ОКС,<br/>высокое давление)"]
    B --> C3["Диагностика<br/>(боль в груди, одышка)"]
    B --> C4["Безопасность<br/>(НПВП и др.)"]
    B --> C5["Факторы риска"]
    C1 & C2 & C3 & C4 & C5 --> D["Для каждой цели — свой запрос"]
    D --> E["BGE-M3: dense + sparse вектор запроса"]
    E --> F["Qdrant: два prefetch по RERANK_CANDIDATES<br/>+ слияние RRF"]
    F --> G["CrossEncoder bge-reranker-v2-m3:<br/>пары (запрос, фрагмент)"]
    G --> H["Квота фрагментов на цель,<br/>фильтр таблиц SCORE,<br/>удаление дублей"]
    H --> I["Номер раздела КР из текста (section_of)"]
    I --> J["Фрагменты в промпте, сгруппированные по целям<br/>=== КРАСНЫЕ ФЛАГИ: … ==="]

    B -.->|"клинических целей нет<br/>или RAG_QUERY_MODE=llm"| K["Старый путь: модель переписывает<br/>факты в один запрос (rewrite)"]
    K -.-> E
```

Узкое место: реранкер работает на процессоре. При `RERANK_CANDIDATES=80` поиск занимал около 900 с на анкету, при 30 — около 570 с.

---

## 5. Модули бэкенда

```mermaid
flowchart LR
    main["main.py<br/>HTTP API"] --> processing["processing.py<br/>фоновая обработка"]
    main --> storage["storage.py<br/>SQLite"]
    main --> exporting["exporting.py<br/>.docx/.txt"]
    main --> report["report.py<br/>отчёт .md/.json"]
    main --> providers["providers.py<br/>реестр моделей"]
    main --> rag
    main --> llm
    processing --> drafting["drafting.py<br/>конвейер черновика"]
    processing --> parsing["parsing.py<br/>текст из файлов"]
    drafting --> llm["llm.py<br/>вызов модели, журнал"]
    drafting --> rag["rag.py<br/>поиск"]
    drafting --> intents["intents.py<br/>цели поиска"]
    drafting --> calc["calc.py<br/>ИМТ, пачка-лет"]
    drafting --> prompts["prompts.py<br/>промпты"]
    rag --> retriever["pipeline3_retrieve/retriever.py<br/>BGE-M3 + реранкер + Qdrant"]
    llm --> llm_client["pipeline3_retrieve/llm_client.py"]
    llm --> providers
    llm_client --> clients["local_client (Ollama, OpenRouter)<br/>yandex / qwen / gemini / gigachat"]
    config["config.py<br/>.env"] -.-> main & processing & rag & llm
```

Чтобы при разработке не тратить время на модели, есть заглушки: `BACKEND_FAKE_LLM=1` (модель отвечает шаблоном) и `BACKEND_FAKE_RAG=1` (поиск возвращает выдуманные фрагменты). У фронтенда есть свой мок-режим (`npm run dev:mock`), в нём бэкенд не нужен.

---

## 6. Данные стенда (SQLite)

Почти всё хранится в JSON-колонках, поэтому новые поля добавляются без миграций.

```mermaid
erDiagram
    SESSIONS ||--o{ MESSAGES : "сообщения"
    SESSIONS ||--o| DRAFTS : "черновик"
    SESSIONS ||--o{ LLM_CALLS : "запросы к модели"
    BATCHES ||--o{ SESSIONS : "пакетная загрузка"

    SESSIONS {
        text id PK
        text title
        text status "created / processing / ready / error"
        text batch_id
        json files "файлы и их статусы"
        json ctx "тексты файлов, факты, поисковый запрос"
    }
    MESSAGES {
        text id PK
        text session_id FK
        text mode "draft / qa (чат)"
        json data "текст, usage, timing, chunkRefs, verification, warning"
    }
    DRAFTS {
        text session_id PK
        json statements "тезисы с цитатами, проверкой и разметкой врача"
    }
    LLM_CALLS {
        text id PK
        text session_id FK
        text run_id
        json data "шаг, модель, токены, finishReason, system, prompt, answer"
    }
    BATCHES {
        text id PK
        json session_ids
    }
```

Файлы анкет лежат в `backend/data/uploads/<сессия>/`. Реестр моделей и ключи — в `backend/data/providers.json` (права 600, в git не попадает).

---

## 7. HTTP API

| Метод и путь | Назначение |
|---|---|
| `GET/POST /api/sessions` | список и создание сессий |
| `GET/PATCH/DELETE /api/sessions/{id}` | сессия: чтение, переименование, удаление |
| `POST /api/sessions/{id}/files` | загрузка анкеты и дополнительных файлов, запуск обработки |
| `POST /api/sessions/{id}/files/{file}/retry` | повторная обработка |
| `POST /api/batches`, `GET /api/batches/{id}` | пакетная загрузка анкет |
| `GET /api/sessions/{id}/messages` | сообщения: системное с метриками и чат |
| `POST /api/sessions/{id}/chat` | вопрос по черновику или по КР, ответ потоком (SSE) |
| `POST /api/messages/{id}/verify` | перепроверка цитат ответа в чате |
| `GET /api/sessions/{id}/draft` | тезисы черновика |
| `POST …/statements/{st}/verify` | перепроверка цитаты тезиса |
| `POST …/statements/{st}/feedback` | разметка врача: верно / ошибка, теги, комментарий |
| `GET /api/sessions/{id}/llm-calls` | полные запросы к модели и её ответы |
| `GET /api/sessions/{id}/export?format=docx\|txt` | черновик для врача |
| `GET /api/sessions/{id}/report?parts=…&format=md\|json` | отчёт для анализа: черновик, источники, метрики, запросы |
| `GET /api/batches/{id}/export` | экспорт пакета |
| `GET /api/llm`, `PUT /api/llm/active` | провайдеры и выбор активной модели |
| `POST/PUT/DELETE /api/llm/providers…`, `POST …/test` | правка провайдеров, проверка связи |
| `GET /api/health` | состояние: модель, база, заглушки |

---

## 8. Интерфейс

```mermaid
flowchart TD
    App["App.tsx: маршруты"] --> SL["/ — SessionsList<br/>список сессий, загрузка"]
    App --> SV["/sessions/:id — SessionView"]
    App --> BV["/batches/:id — BatchView"]
    App --> SP["/survey — SurveyPage<br/>анкета для пациента"]

    SV --> H["AppHeader: модель (LlmSwitcher),<br/>режим Врач/Исследователь, масштаб"]
    SV --> L["Слева: SessionSidebar"]
    SV --> C["В центре: ChatPanel + ExportMenu"]
    SV --> R["Справа: RightPanel"]
    R --> T1["Черновик — DraftPanel, StatementItem"]
    R --> T2["Источники — SourcesPanel"]
    R --> T3["Метрики — MetricsPanel"]
    R --> T4["Запросы — LlmCallsPanel<br/>(только «Исследователь»)"]

    subgraph data["Данные"]
        Q["hooks/queries.ts (TanStack Query)"] --> TR["api/transport.ts"]
        TR --> HTTP["api/http.ts → бэкенд"]
        TR --> MOCK["api/mock/client.ts → демо-данные"]
    end
```

Режим «Врач» показывает только черновик и разметку. В режиме «Исследователь» также видны оценки реранкера, вкладка «Запросы» и выгрузка отчётов.

---

## 9. Оценка качества

```mermaid
flowchart LR
    A["Анкеты/anketa_*.txt<br/>варианты: обычная, _med, _lay, _bez_smp"] --> B["eval/run_eval.py<br/>--label прогон --only …"]
    B --> C["eval/runs/&lt;прогон&gt;/<br/>anketa.json — тезисы, фрагменты, время<br/>anketa.llm.md — полные запросы"]
    C --> D["eval/rubric_batch.py"]
    E["Анкеты/etalon/rubric_NN.json<br/>чек-листы по эталонам"] --> D
    D --> F["rubric.md: баллы, непройденные пункты<br/>anketa.draft.txt — черновик"]
    C --> G["eval/report.py — метрики без судьи<br/>eval/session_report.py — токены, время, стоимость"]
    H["eval/search_probe.py"] --> I["eval/probes/*.md:<br/>что находит поиск, без модели"]
```

Принципы оценки:
- Эталон (`Анкеты/etalon/etalon_NN.md`) содержит только то, что можно вывести из анкеты. Истории болезни (`ИБ/`) используются, чтобы проверить направление гипотезы и выбрать вопросы врачу.
- Чек-лист — набор регулярных выражений «должно быть / не должно быть», без LLM-судьи. Он проверяет главное (исключение ОКС, срочность, обследование, вопросы, запреты), но не клиническую точность формулировок.
- Пункт может зависеть от варианта анкеты (`if_anketa` / `unless_anketa`). Например, вопрос «чем закончился вызов скорой» требуется только там, где пациент про скорую написал.
- Промпт правится на одних анкетах (11), а проверяется на других (12, 03–05), чтобы не подгонять его под один случай.

---

## 10. Где что настраивается (`.env` в корне)

| Переменная | Что задаёт | По умолчанию |
|---|---|---|
| `QDRANT_URL`, `COLLECTION_NAME` | база знаний | `http://localhost:6333`, `medical_docs` |
| `RAG_QUERY_MODE` | `intents` (цели по правилам) или `llm` (запрос пишет модель) | `intents` |
| `RERANKER_MODEL`, `RERANKER_MAX_LENGTH`, `RERANK_CANDIDATES` | реранкер и число кандидатов | `BAAI/bge-reranker-v2-m3`, 512, 80 |
| `RAG_DRAFT_TOP_K`, `RAG_CHAT_TOP_K` | фрагментов для черновика и чата | 15, 10 |
| `LOCAL_LLM_BASE_URL`, `LOCAL_LLM_MODEL`, `LOCAL_LLM_API_KEY` | OpenAI-совместимый сервер (Ollama, OpenRouter) | — |
| `LOCAL_LLM_TIMEOUT`, `LOCAL_LLM_MAX_RETRIES` | таймаут и повторы | 300 с, 0 |
| `LOCAL_LLM_MAX_TOKENS_LOCAL` / `_REMOTE` | предел длины ответа | 4096 / 16000 |
| `LLM_LOG_PROMPTS` | сохранять полные тексты запросов | 1 |
| `DRAFT_COMPLETE_RETRY`, `DRAFT_MIN_STATEMENTS` | повтор неполного черновика, порог тезисов | 1, 18 |
| `BACKEND_FAKE_LLM`, `BACKEND_FAKE_RAG` | заглушки для разработки | 0 |

Провайдеры и активная модель обычно выбираются в интерфейсе (кнопка с шестерёнкой). `.env` нужен только для первого заполнения реестра.

---

## 11. Известные ограничения

- Поиск с реранкером на процессоре занимает 9–15 минут на анкету.
- Анкеты 01–10 восстановлены по историям болезни госпитализированных пациентов: часть ответов взята из записей после поступления (`Анкеты/proverka_anket.xlsx`). Это острые случаи, а не типичный плановый приём.
- Проверка цитат подтверждает, что цитата дословная, но не то, что она подтверждает тезис.
- Номера страниц и разделов КР в черновике берутся из разметки фрагментов и проверены не для всех книг.
- В `frontend/main.py` лежит старый прототип чата с ключом Gemini в коде. Он исключён из git, ключ нужно отозвать.
