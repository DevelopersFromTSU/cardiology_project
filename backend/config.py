"""Настройки бэкенда. Всё читается из .env в корне проекта (тот же файл, что у пайплайна)."""
import os
import re
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent


def _load_env() -> None:
    env_path = ROOT_DIR / ".env"
    if not env_path.exists():
        return
    with open(env_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = re.sub(r"^\s*", "", line.strip())
            if "=" in line and not line.startswith("#"):
                key, val = line.split("=", 1)
                key = key.strip()
                # переменные, заданные в окружении явно, не перетираем
                os.environ.setdefault(key, val.strip().strip('"').strip("'"))


_load_env()


def _bool(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None or v.strip() == "":
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


DATA_DIR = Path(os.getenv("BACKEND_DATA_DIR") or (BACKEND_DIR / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "stand.sqlite3"
DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_MB = int(os.getenv("BACKEND_MAX_FILE_MB", "20"))
# Поиск: chapters — новая база, разделы выбирает модель; vectors — новая база без выбора разделов;
# old — прежняя база medical_docs (pipeline3_retrieve/retriever.py).
KB_URL = (os.getenv("KB_URL") or "http://127.0.0.1:8010").rstrip("/")
RAG_SEARCH = (os.getenv("RAG_SEARCH") or "chapters").strip().lower()
if RAG_SEARCH not in ("chapters", "vectors", "old"):
    raise ValueError(f"RAG_SEARCH={RAG_SEARCH}: допустимо chapters, vectors или old")
# Выбирать ли разделы моделью и для черновика (для вопросов в чате — решает RAG_SEARCH)
DRAFT_CHAPTERS = RAG_SEARCH == "chapters" and _bool("RAG_DRAFT_CHAPTERS", True)
# Фрагменты новой базы короче: в среднем 700 знаков против 2000 у прежней вместе с соседними, которые она подклеивает.
# Чтобы модель видела столько же текста, их берётся втрое больше.
CHUNKS_X = 1 if RAG_SEARCH == "old" else 3
# сколько фрагментов КР брать для черновика и для ответа в чате.
# У YandexGPT Lite окно 32k токенов, у локальной модели окно задаёт сервер — по умолчанию 15 прежних фрагментов;
# у Qwen Cloud — 30.
_provider = (os.getenv("LLM_PROVIDER") or "yandex").strip().lower()
DRAFT_TOP_K = int(os.getenv("RAG_DRAFT_TOP_K") or (30 if _provider == "qwen" else 15) * CHUNKS_X)
CHAT_TOP_K = int(os.getenv("RAG_CHAT_TOP_K") or 10 * min(CHUNKS_X, 2))  # вопрос узкий: двадцати фрагментов хватает

# Заглушки для проверки связки без Qdrant/моделей/ключа (только для разработки)
FAKE_RAG = _bool("BACKEND_FAKE_RAG")
FAKE_LLM = _bool("BACKEND_FAKE_LLM")

ALLOWED_EXT = {".txt", ".md", ".docx", ".pdf"}
