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
# сколько фрагментов КР брать для черновика и для ответа в чате.
# У YandexGPT Lite окно 32k токенов, у локальной модели окно задаёт сервер — по умолчанию 15 фрагментов;
# у Qwen Cloud — 30.
_provider = (os.getenv("LLM_PROVIDER") or "yandex").strip().lower()
DRAFT_TOP_K = int(os.getenv("RAG_DRAFT_TOP_K") or ("30" if _provider == "qwen" else "15"))
CHAT_TOP_K = int(os.getenv("RAG_CHAT_TOP_K", "10"))

# Заглушки для проверки связки без Qdrant/моделей/ключа (только для разработки)
FAKE_RAG = _bool("BACKEND_FAKE_RAG")
FAKE_LLM = _bool("BACKEND_FAKE_LLM")

ALLOWED_EXT = {".txt", ".md", ".docx", ".pdf"}
