"""Окружение сервиса базы знаний. Импортируется первым во всех scripts/kb/*: пути к модулям, локальные настройки машины.

.env.kb в папке kb/ (образец — .env.kb.example; ключей моделей там нет): HF_HOME, HF_HUB_OFFLINE, QDRANT_URL, KB_PORT, KB_PDF_DIRS…"""
import os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KB = Path(os.environ.get("KB_HOME") or ROOT / "work/kb")               # KB_HOME, KB_BOOKS, KB_DATASET подменяют папки в тестах
BOOKS = Path(os.environ.get("KB_BOOKS") or ROOT / "work/local")                 # книги новой локальной сборки (build_all.py); старые — work/pipeline
DATASET = Path(os.environ.get("KB_DATASET") or ROOT / "data/dataset")


def _load():
    f = ROOT / ".env.kb"
    if f.exists():
        for line in f.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))
    # библиотеки из .venv (своего или общего с сайтом), если скрипт запущен другим python той же версии
    ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    venv = next((d for d in (ROOT / ".venv", ROOT.parent / ".venv") if d.is_dir()), ROOT / ".venv")
    for site in (venv / "Lib/site-packages", venv / "lib" / ver / "site-packages"):
        if site.is_dir() and str(site) not in sys.path:
            sys.path.insert(0, str(site))
            os.environ["PYTHONPATH"] = os.pathsep.join(x for x in (str(site), os.environ.get("PYTHONPATH", "")) if x)      # для дочерних процессов
    for p in ("scripts/kb", "scripts/pipeline", "scripts"):
        if str(ROOT / p) not in sys.path:
            sys.path.insert(0, str(ROOT / p))
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    KB.mkdir(parents=True, exist_ok=True)


_load()
