import os
import re
import functools
import gc
import math
import subprocess
import threading
from pathlib import Path
from dotenv import load_dotenv
import torch
from qdrant_client import QdrantClient
from qdrant_client import models
from sentence_transformers import CrossEncoder
from FlagEmbedding import BGEM3FlagModel
import time

try:
    from .llm_client import llm_generate
except ImportError:  # запуск как скрипта / импорт без пакета
    from llm_client import llm_generate

# 1. Поиск .env в корне проекта
BASE_DIR = Path(__file__).resolve().parent
root_env = BASE_DIR.parent.parent / ".env"
env_path = root_env if root_env.exists() else BASE_DIR / ".env"
if not env_path.exists():
    env_path = BASE_DIR / ".env.txt"

if env_path.exists():
    with open(env_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            line = re.sub(r"^\s*", "", line)
            if "=" in line and not line.startswith("#"):
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                os.environ[key] = val

print(f"📁 Файл окружения: '{env_path}' (Существует? {env_path.exists()})")

qdrant = QdrantClient(url=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "medical_docs")

# 2. Ленивая инициализация моделей
# Реранкер многоязычный: прежний bge-reranker-base обучен на английском и китайском и на русских КР
# почти не различал фрагменты (проба 14.12: ни раздела о госпитализации при ОКС в выдаче).
# Сменить для сравнения: RERANKER_MODEL=<имя на Hugging Face> в .env.
DEFAULT_RERANKER = "BAAI/bge-reranker-v2-m3"
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES") or 80)
IDLE_SEC = int(os.getenv("MODELS_IDLE_SEC") or 180)
_lock = threading.RLock()
_timer = None
GPU_NEED_GB = 2.8   # две модели в половинной точности и место для расчёта
_model = None
_reranker = None
_device = None


def _free_gb() -> float:
    """Свободная видеопамять. Через nvidia-smi: на Windows torch не видит, что память занята другой программой."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        return float(r.stdout.split()[0]) / 1024
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return torch.cuda.mem_get_info()[0] / 2 ** 30


def _release():
    """После простоя освобождает видеопамять для базы знаний (kb/). На карте от 8 ГБ места хватает обоим, там модели остаются."""
    global _model, _reranker, _device
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory > 7.5 * 2 ** 30:
        return
    with _lock:
        _model = _reranker = _device = None
        gc.collect()
        torch.cuda.empty_cache()


def _release_when_idle(fn):
    @functools.wraps(fn)
    def wrap(*a, **k):
        global _timer
        with _lock:
            if _timer:
                _timer.cancel()
            try:
                return fn(*a, **k)
            finally:
                _timer = threading.Timer(IDLE_SEC, _release)
                _timer.daemon = True
                _timer.start()
    return wrap


def get_models():
    """Подгружает модели в память только по требованию и хранит их активными."""
    global _model, _reranker, _device
    if _device is None:
        # на видеокарту — только если обе модели поместятся: при переполнении памяти поиск не падает, а замирает на минуты
        _device = "cuda" if torch.cuda.is_available() and _free_gb() > GPU_NEED_GB else "cpu"
    if _model is None:
        print(f"⏳ [Lazy Load] Загрузка BGE-M3 в память ({_device})...")
        _model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=_device == "cuda", devices=_device)
    if _reranker is None:
        print("⏳ [Lazy Load] Загрузка реранкера Cross-Encoder...")
        name = (os.getenv("RERANKER_MODEL") or DEFAULT_RERANKER).strip()
        print(f"   реранкер: {name}")
        # max_length 512: фрагменты КР короче, а на процессоре длина входа определяет время
        _reranker = CrossEncoder(name, max_length=int(os.getenv("RERANKER_MAX_LENGTH") or 512), device=_device,
                                 model_kwargs={"dtype": torch.float16} if _device == "cuda" else None)
    return _model, _reranker


def logit_to_percentage(score: float) -> float:
    """Оценка реранкера в проценты 0–100.
    CrossEncoder из sentence-transformers для моделей с одним выходом уже применяет сигмоиду и отдаёт 0..1;
    раньше сигмоида применялась второй раз, и все оценки сжимались в 50–73 %. Сырой логит (вне 0..1)
    по-прежнему переводим сигмоидой."""
    s = float(score)
    probability = s if 0.0 <= s <= 1.0 else 1 / (1 + math.exp(-s))
    return round(probability * 100, 2)


def rewrite_patient_query(patient_text: str, max_retries: int = 20) -> str:
    SYSTEM_REWRITE_INSTRUCTION = """
    Ты помогаешь искать по 10 клиническим рекомендациям РКО по кардиологии (АГ, ИБС, ОКС, ХСН, нарушения ритма
    и проводимости, дислипидемии). Перепиши жалобы и данные пациента в поисковый запрос медицинскими терминами.

    ПРАВИЛА:
    - Описывай то, что есть у пациента: симптомы, их характер, давность и динамику, условия возникновения,
      важные числа (АД, ЧСС, возраст), принимаемые препараты.
    - Если симптомы новые, нарастают, возникают в покое или длятся долго — добавь слова о неотложных состояниях
      и показаниях к госпитализации.
    - НЕ ставь диагноз и функциональный класс, НЕ добавляй шкалы и группы препаратов, которых нет в данных.
    - Не используй общие слова «клинические рекомендации», «РКО», «пациент», «протокол».

    ФОРМАТ: одна строка, 15–30 слов, без пояснений.
    """

    attempt = 1
    while attempt <= max_retries:
        try:
            print(f"🔄 [Rewriter] Попытка генерации поискового запроса через LLM ({attempt}/{max_retries})...")
            result = llm_generate(
                prompt=patient_text,
                system=SYSTEM_REWRITE_INSTRUCTION,
                temperature=0.1,
            )
            clean_query = " ".join(result.text.split())
            if clean_query:
                print(
                    f"✅ [Rewriter] Поисковый запрос сформирован ({result.model}, "
                    f"{result.total_tokens} tok, {result.total_ms} мс): {clean_query}"
                )
                return clean_query
            print("⚠️ [Rewriter] LLM вернула пустой ответ")
        except ValueError:
            raise  # нет ключа — повторять бессмысленно
        except Exception as e:
            # Сеть, лимиты (429), сбои сервера — уходим на повтор, БЕЗ возврата заглушек
            print(f"⚠️ [Rewriter] Ошибка при обращении к LLM (попытка {attempt}): {e}")

        time.sleep(5)
        attempt += 1

    # Если после всех попыток ответа нет — прерываем выполнение явной ошибкой, а не мусорной строкой
    raise RuntimeError(f"❌ Фатальный сбой: нейросеть не ответила после {max_retries} попыток.")


@_release_when_idle
def hybrid_search(search_query: str, top_k: int = 30, expand_top_neighbors: int = 3):
    embed_model, rerank_model = get_models()

    outputs = embed_model.encode([search_query], return_dense=True, return_sparse=True)
    dense_query = outputs['dense_vecs'][0].tolist()
    sparse_dict = outputs['lexical_weights'][0]

    sparse_query = models.SparseVector(
        indices=[int(k) for k in sparse_dict.keys()],
        values=[float(v) for v in sparse_dict.values()]
    )

    # Найди мне топ-80 текстов по смыслу (Dense) И ОДНОВРЕМЕННО найди топ-80 текстов по точным словам (Sparse)
    response = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(query=dense_query, using="dense", limit=RERANK_CANDIDATES),
            models.Prefetch(query=sparse_query, using="sparse", limit=RERANK_CANDIDATES)
        ],
        query=models.RrfQuery(rrf=models.Rrf()),
        limit=RERANK_CANDIDATES,
        with_payload=True
    )

    candidate_list = response.points
    if not candidate_list:
        return []

    # 2. Ранжирование Cross-Encoder
    pairs = [[search_query, hit.payload.get('text', '')] for hit in candidate_list]
    rerank_scores = rerank_model.predict(pairs, batch_size=8 if _device == "cuda" else 32)
    scored_candidates = sorted(zip(candidate_list, rerank_scores), key=lambda x: x[1], reverse=True)

    # 3. Фильтрация дублей страниц + безопасная склейка контекста
    retrieved_texts = []
    page_counts = {}
    seen_chunk_keys = set()

    for hit, score in scored_candidates:
        payload = hit.payload
        page = payload.get('page', 'Неизвестно')
        book = payload.get('book', 'unknown_book')
        c_idx = payload.get('chunk_index')
        point_id = hit.id

        # Уникальный ключ страницы в рамках конкретной книги
        page_key = f"{book}_{page}"

        # Пропускаем, если с этой страницы уже взяли 2 чанка
        if page_counts.get(page_key, 0) >= 2:
            continue

        # Для топ-3 лидеров подтягиваем соседей (если есть chunk_index)
        if len(retrieved_texts) < expand_top_neighbors and c_idx is not None and book != "unknown_book":
            chunk_key = (book, c_idx)
            if chunk_key in seen_chunk_keys:
                continue

            neighbor_points, _ = qdrant.scroll(
                collection_name=COLLECTION_NAME,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(key="book", match=models.MatchValue(value=book)),
                        models.FieldCondition(
                            key="chunk_index",
                            range=models.Range(gte=max(1, c_idx - 1), lte=c_idx + 1)
                        )
                    ]
                ),
                limit=3,
                with_payload=True
            )

            neighbor_points.sort(key=lambda p: p.payload.get("chunk_index", 0))

            texts = []
            pages_set = set()
            for p in neighbor_points:
                n_c_idx = p.payload.get("chunk_index")
                seen_chunk_keys.add((book, n_c_idx))
                texts.append(p.payload.get("text", ""))
                pg = p.payload.get("page")
                if pg:
                    pages_set.add(str(pg))

            merged_text = "\n\n".join(texts).strip()
            pages_str = ", ".join(sorted(pages_set, key=lambda x: int(x) if x.isdigit() else 0)) if pages_set else str(
                page)

            page_counts[page_key] = page_counts.get(page_key, 0) + 1
            retrieved_texts.append({
                "text": merged_text or payload.get("text", ""),
                "page": pages_str,
                "score": logit_to_percentage(score),
                "book": book,
                "chunk_id": f"{book}:{c_idx}",
            })

        else:
            # Добавление одиночного чанка (для позиций от 4-й и далее или базы без индекса)
            unique_key = (book, c_idx) if c_idx is not None else point_id
            if unique_key not in seen_chunk_keys:
                seen_chunk_keys.add(unique_key)
                page_counts[page_key] = page_counts.get(page_key, 0) + 1
                retrieved_texts.append({
                    "text": payload.get("text", ""),
                    "page": str(page),
                    "score": logit_to_percentage(score),
                    "book": book,
                    "chunk_id": f"{book}:{c_idx}" if c_idx is not None else str(point_id),
                })

        # Прерываем цикл строго при достижении необходимого top_k
        if len(retrieved_texts) >= top_k:
            break

    return retrieved_texts
