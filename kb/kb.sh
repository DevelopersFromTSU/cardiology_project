#!/usr/bin/env bash
# Сервис базы знаний (Ubuntu/macOS). Запуск из любой папки: bash kb.sh   Остановка: Ctrl+C
# Python: KB_PYTHON, иначе .venv/bin/python (общее в корне проекта или своё в kb), иначе python3. Настройки машины — .env.kb (образец .env.kb.example). Qdrant должен быть запущен.
cd "$(dirname "$0")" || exit 1
PY="${KB_PYTHON:-}"
[ -n "$PY" ] || { PY=python3; for p in ../.venv/bin/python .venv/bin/python; do [ -x "$p" ] && PY="$p"; done; }
exec "$PY" scripts/kb/server.py
