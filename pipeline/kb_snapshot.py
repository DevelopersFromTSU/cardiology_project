"""Выгрузить векторную базу в один файл-снимок или восстановить её из снимка.

    python -m pipeline.kb_snapshot export                 # -> kb_snapshots/medical_docs_<дата>.snapshot + .json
    python -m pipeline.kb_snapshot import <файл.snapshot>  # восстановить коллекцию из снимка
    python -m pipeline.kb_snapshot info                   # сколько фрагментов по книгам сейчас в базе

Снимок — штатный формат Qdrant: в нём векторы BGE-M3 (dense + sparse), тексты фрагментов и все поля.
Получателю не нужно заново разбирать PDF и считать векторы: достаточно запустить Qdrant
(bash start.sh или docker compose -f pipeline/docker-compose.yml up -d) и выполнить import.
Коллекция с тем же именем при импорте заменяется целиком.

Рядом со снимком пишется <имя>.json: число фрагментов по книгам, настройки коллекции и sha256 файла,
чтобы получатель мог проверить, что файл не повреждён и база совпадает.

Адрес Qdrant и имя коллекции берутся из .env (QDRANT_URL, COLLECTION_NAME) или по умолчанию
http://127.0.0.1:6333 и medical_docs. Ключ --collection задаёт другое имя.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "kb_snapshots"


def load_env():
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    url = os.getenv("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/")
    coll = os.getenv("COLLECTION_NAME", "medical_docs")
    return url, coll


def check(r: requests.Response, what: str):
    if not r.ok:
        sys.exit(f"{what}: HTTP {r.status_code} {r.text[:300]}")
    return r


def books(url: str, coll: str) -> Counter:
    c, offset = Counter(), None
    while True:
        body = {"limit": 1000, "with_payload": ["book"], "with_vector": False}
        if offset is not None:
            body["offset"] = offset
        res = check(requests.post(f"{url}/collections/{coll}/points/scroll", json=body, timeout=60),
                    "Чтение фрагментов").json()["result"]
        c.update((p.get("payload") or {}).get("book", "unknown_book") for p in res["points"])
        offset = res.get("next_page_offset")
        if offset is None:
            return c


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def print_books(c: Counter):
    for book, n in sorted(c.items()):
        print(f"  {n:5d}  {book}")
    print(f"  {sum(c.values()):5d}  всего, книг: {len(c)}")


def cmd_info(url, coll, _a):
    print(f"Коллекция {coll} на {url}:")
    print_books(books(url, coll))


def cmd_export(url, coll, a):
    info = check(requests.get(f"{url}/collections/{coll}", timeout=30), f"Коллекция {coll}").json()["result"]
    counts = books(url, coll)
    print(f"Создаю снимок {coll} ({sum(counts.values())} фрагментов)…")
    snap = check(requests.post(f"{url}/collections/{coll}/snapshots", params={"wait": "true"}, timeout=1800),
                 "Создание снимка").json()["result"]
    name = snap["name"]

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    path = out_dir / f"{coll}_{stamp}.snapshot"
    with requests.get(f"{url}/collections/{coll}/snapshots/{name}", stream=True, timeout=1800) as r:
        check(r, "Скачивание снимка")
        with open(path, "wb") as f:
            for block in r.iter_content(1 << 20):
                f.write(block)
    # копия на стороне Qdrant больше не нужна (лежит внутри qdrant_data/snapshots)
    requests.delete(f"{url}/collections/{coll}/snapshots/{name}", timeout=60)

    manifest = {
        "collection": coll,
        "created": datetime.now().isoformat(timespec="seconds"),
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "points": sum(counts.values()),
        "books": dict(sorted(counts.items())),
        "embeddings": "BAAI/bge-m3 (dense + sparse)",
        "qdrant_config": info.get("config"),
    }
    path.with_suffix(".json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Готово: {path} ({path.stat().st_size / 2**20:.1f} МБ)")
    print(f"Описание: {path.with_suffix('.json')}")
    print_books(counts)


def cmd_import(url, coll, a):
    path = Path(a.file)
    if not path.is_file():
        sys.exit(f"Нет файла {path}")
    manifest_path = path.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    if manifest:
        print("Проверяю sha256…")
        if sha256(path) != manifest["sha256"]:
            sys.exit("Файл снимка повреждён: sha256 не совпадает с описанием")
    exists = requests.get(f"{url}/collections/{coll}", timeout=30).ok
    if exists and not a.yes:
        if input(f"Коллекция {coll} уже есть на {url} и будет заменена целиком. Продолжить? (да/нет) ").strip().lower() != "да":
            sys.exit("Отменено")
    print(f"Загружаю {path.name} в коллекцию {coll}…")
    with open(path, "rb") as f:
        check(requests.post(f"{url}/collections/{coll}/snapshots/upload",
                            params={"priority": "snapshot", "wait": "true"},
                            files={"snapshot": (path.name, f, "application/octet-stream")}, timeout=3600),
              "Восстановление")
    counts = books(url, coll)
    print("Готово. Сейчас в базе:")
    print_books(counts)
    if manifest and dict(sorted(counts.items())) != manifest["books"]:
        print("ВНИМАНИЕ: число фрагментов по книгам не совпадает с описанием снимка")


def main():
    url, coll = load_env()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collection", default=coll)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")
    e = sub.add_parser("export")
    e.add_argument("--out", default=str(OUT_DIR))
    i = sub.add_parser("import")
    i.add_argument("file")
    i.add_argument("--yes", action="store_true", help="не спрашивать подтверждение")
    a = ap.parse_args()
    try:
        requests.get(f"{url}/collections", timeout=5).raise_for_status()
    except requests.RequestException:
        sys.exit(f"Qdrant не отвечает на {url}. Запустите его: bash start.sh или "
                 f"docker compose -f pipeline/docker-compose.yml up -d")
    {"info": cmd_info, "export": cmd_export, "import": cmd_import}[a.cmd](url, a.collection, a)


if __name__ == "__main__":
    main()
