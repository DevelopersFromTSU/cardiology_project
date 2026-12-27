#!/usr/bin/env bash
# Запуск всей системы одной командой (Linux/macOS). Запускать из любой папки:
#
#   bash start.sh                  Qdrant + бэкенд + интерфейс, откроет браузер. Остановка: Ctrl+C
#   bash start.sh check            прогон одной анкеты (anketa_01) и отчёт по сессии
#   bash start.sh check anketa_02  другая анкета;  check all — все анкеты
#   bash start.sh --fake           без Qdrant и без ключей (заглушки) — проверить, что всё поднимается
#   bash start.sh --install        создать .venv и поставить зависимости (один раз)
#   bash start.sh --stop           остановить Qdrant
#
# Флаги: --no-browser (не открывать браузер), --allow-cloud (для check: разрешить облачную модель).
# Модель выбирается в интерфейсе (шестерёнка в шапке); check использует ту, что выбрана там.
set -u
cd "$(dirname "$0")" || exit 1
ROOT="$(pwd)"

MODE=run; FAKE=0; BROWSER=1; INSTALL=0; STOP=0; ALLOW=""; ANKETA="anketa_01"; LABEL=""
while [ $# -gt 0 ]; do
  case "$1" in
    check) MODE=check; if [ $# -gt 1 ] && [[ "$2" != --* ]]; then ANKETA="$2"; shift; fi ;;
    --fake) FAKE=1 ;;
    --no-browser) BROWSER=0 ;;
    --install) INSTALL=1 ;;
    --stop) STOP=1 ;;
    --allow-cloud) ALLOW="--allow-cloud" ;;
    --label) LABEL="$2"; shift ;;
    -h|--help) sed -n 2,13p "$0"; exit 0 ;;
    *) echo "Неизвестный параметр: $1 (справка: bash start.sh --help)"; exit 2 ;;
  esac
  shift
done

say()  { printf '\033[1;36m▶ %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m! %s\033[0m\n' "$*"; }
die()  { printf '\033[1;31m✗ %s\033[0m\n' "$*"; exit 1; }
busy() { (echo > "/dev/tcp/127.0.0.1/$1") >/dev/null 2>&1; }

COMPOSE=""
if docker compose version >/dev/null 2>&1; then COMPOSE="docker compose"
elif command -v docker-compose >/dev/null 2>&1; then COMPOSE="docker-compose"; fi

if [ "$STOP" = 1 ]; then
  [ -n "$COMPOSE" ] || die "Docker не найден"
  $COMPOSE -f pipeline/docker-compose.yml stop && say "Qdrant остановлен (данные в qdrant_data/ целы)"
  exit 0
fi

if [ "$FAKE" = 1 ]; then
  export BACKEND_FAKE_RAG=1 BACKEND_FAKE_LLM=1
  warn "Режим заглушек: Qdrant и модель не используются"
elif [ "$INSTALL" = 0 ]; then
  [ -f .env ] || die "Нет файла .env в $ROOT (ключи и адреса моделей)"
fi

# --- Python ---------------------------------------------------------------------------------------
venv_ok() { [ -x .venv/bin/python ]; }
if [ "$INSTALL" = 1 ]; then
  if [ -d .venv ] && ! venv_ok; then
    warn ".venv создан на Windows (внутри Scripts/) и на Linux не работает. Переименовываю в .venv_windows"
    mv .venv .venv_windows || die "Не удалось переименовать .venv"
  fi
  # зависимости зафиксированы под Python 3.13 (на 3.14 часть пакетов не ставится)
  py_ok() { "$1" -c 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 13) else 1)' 2>/dev/null; }
  if [ -x .venv/bin/python ] && ! py_ok .venv/bin/python && [ -f .venv/requirements.linux.txt ]; then
    warn ".venv создан на неподходящем Python ($(.venv/bin/python -V 2>&1)), пересоздаю"
    rm -rf .venv
  fi
  if [ ! -d .venv ]; then
    BASEPY=""
    for c in python3.13 python3.12 python3.11; do command -v "$c" >/dev/null 2>&1 && { BASEPY="$c"; break; }; done
    [ -z "$BASEPY" ] && command -v python3 >/dev/null 2>&1 && py_ok python3 && BASEPY=python3
    UV="$(command -v uv 2>/dev/null || ls "$HOME/.local/bin/uv" 2>/dev/null || true)"
    if [ -n "$BASEPY" ]; then
      say "Создаю .venv ($BASEPY)"; "$BASEPY" -m venv .venv || die "Не удалось создать .venv (нужен пакет $BASEPY-venv)"
    elif [ -n "$UV" ]; then
      say "Создаю .venv через uv (Python 3.13 скачается сам)"; "$UV" venv --seed --python 3.13 .venv || die "uv не смог создать .venv"
    else
      die "Нужен Python 3.11–3.13, а в системе $(python3 -V 2>&1). Проще всего поставить uv и повторить:
    curl -LsSf https://astral.sh/uv/install.sh | sh
    затем откройте новый терминал и снова: bash start.sh --install
  (или установите python3.13 и python3.13-venv через apt)"
    fi
  fi
  # requirements.txt сохранён в UTF-16 и содержит пакеты, которые есть только на Windows
  python3 - <<'PY' > .venv/requirements.linux.txt || die "Не удалось прочитать requirements.txt"
import re
b = open("requirements.txt", "rb").read()
t = b.decode("utf-16") if b[:2] in (b"\xff\xfe", b"\xfe\xff") else b.decode("utf-8-sig")
for line in t.splitlines():
    if not re.match(r"(?i)\s*(pywin32|pypiwin32|win32_setctime)\b", line):
        print(line)
PY
  say "Ставлю зависимости (несколько минут и несколько ГБ: torch, модели поиска)"
  .venv/bin/python -m pip install --upgrade pip >/dev/null 2>&1
  .venv/bin/python -m pip install -r .venv/requirements.linux.txt || die "pip install не прошёл (см. сообщение выше)"
  .venv/bin/python -m pip install openai || die "Не удалось поставить openai (нужен для Gemini, GigaChat и своего сервера)"
  say "Готово. Дальше: bash start.sh"
  exit 0
fi
if venv_ok; then PY=.venv/bin/python
elif [ -d .venv ]; then die ".venv создан на Windows (внутри Scripts/) и на Linux не работает. Выполните: bash start.sh --install"
else PY=python3; warn ".venv не найден, использую системный python3 (создать окружение: bash start.sh --install)"; fi
MISSING="$("$PY" - <<'PY'
import importlib.util as u, os
need = ["fastapi", "uvicorn", "dotenv", "openai", "docx", "fitz", "httpx"]
if not os.environ.get("BACKEND_FAKE_RAG"):
    need += ["qdrant_client", "sentence_transformers", "FlagEmbedding"]
print(" ".join(m for m in need if u.find_spec(m) is None))
PY
)"
[ -z "$MISSING" ] || die "В окружении нет модулей: $MISSING. Выполните: bash start.sh --install"

# --- Qdrant ---------------------------------------------------------------------------------------
ensure_qdrant() {
  [ "$FAKE" = 1 ] && return 0
  local url="${QDRANT_URL:-http://127.0.0.1:6333}"
  if ! curl -sf "$url/collections" >/dev/null 2>&1; then
    [ -n "$COMPOSE" ] || die "Qdrant не отвечает на $url, а Docker не найден. Запустите Qdrant вручную."
    say "Запускаю Qdrant (Docker)"
    $COMPOSE -f pipeline/docker-compose.yml up -d || die "Не удалось запустить Qdrant"
    for _ in $(seq 1 60); do curl -sf "$url/collections" >/dev/null 2>&1 && break; sleep 1; done
    curl -sf "$url/collections" >/dev/null 2>&1 || die "Qdrant не ответил за 60 с: $COMPOSE -f pipeline/docker-compose.yml logs"
  fi
  local col=rko_guidelines
  if [ "${RAG_SEARCH:-}" = old ] || grep -qE '^RAG_SEARCH=["'"'"']?old' .env 2>/dev/null; then  # прежний поиск
    col="$(grep -E '^COLLECTION_NAME=' .env 2>/dev/null | tail -1 | cut -d= -f2- | tr -d '"'"'"'\r ')"
    col="${col:-medical_docs}"
  fi
  if curl -sf "$url/collections/$col" >/dev/null 2>&1; then say "Qdrant готов, коллекция «$col» на месте"
  else warn "Qdrant работает, но коллекции «$col» нет — поиск вернёт ошибку. Как загрузить базу — docs/TEAM.md, раздел 1"; fi
}

# --- Прогон одной анкеты + отчёт -------------------------------------------------------------------
if [ "$MODE" = check ]; then
  ensure_qdrant
  LABEL="${LABEL:-check_$(date +%Y%m%d_%H%M)}"
  if [ "$ANKETA" = all ]; then SEL=(); else SEL=(--only "$ANKETA"); fi
  say "Прогон «$LABEL»: $ANKETA (первая загрузка моделей поиска занимает минуты)"
  "$PY" -m eval.run_eval --label "$LABEL" ${SEL[@]+"${SEL[@]}"} $ALLOW || die "Прогон не завершился. Если модель облачная — добавьте --allow-cloud"
  say "Отчёт по сессии"
  if [ "$ANKETA" = all ]; then "$PY" -m eval.session_report "$LABEL"; else "$PY" -m eval.session_report "$LABEL" "$ANKETA"; fi
  "$PY" -m eval.report "$LABEL" >/dev/null 2>&1
  say "Файлы: eval/runs/$LABEL/ (session_report.md, summary.csv, anketa_*.json)"
  exit 0
fi

# --- Бэкенд + интерфейс ---------------------------------------------------------------------------
ensure_qdrant
mkdir -p logs
for p in 8000 5173; do busy "$p" && die "Порт $p уже занят (возможно, система уже запущена). Освободите его: fuser -k $p/tcp"; done

PIDS=()
cleanup() {
  trap - INT TERM EXIT
  echo
  say "Останавливаю бэкенд и интерфейс"
  for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill -TERM -- "-$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null; done
  wait 2>/dev/null
  say "Остановлено. Qdrant оставлен работать (остановить: bash start.sh --stop)"
}
trap cleanup INT TERM EXIT

say "Запускаю бэкенд (логи: logs/backend.log)"
setsid "$PY" -m uvicorn backend.main:app --port 8000 >logs/backend.log 2>&1 &
BACK=$!; PIDS+=("$BACK")
for _ in $(seq 1 120); do
  curl -sf http://127.0.0.1:8000/api/health >/dev/null 2>&1 && break
  kill -0 "$BACK" 2>/dev/null || { tail -n 20 logs/backend.log; die "Бэкенд упал при запуске"; }
  sleep 1
done
curl -sf http://127.0.0.1:8000/api/health >/dev/null 2>&1 || die "Бэкенд не ответил за 120 с, см. logs/backend.log"
say "Бэкенд работает: http://localhost:8000/api/health"

FRONT=""
for d in frontend web; do [ -f "$d/package.json" ] && { FRONT="$d"; break; }; done
if [ -z "$FRONT" ]; then warn "Папки интерфейса с package.json нет — запущен только бэкенд (API: http://localhost:8000/docs)"
elif ! command -v npm >/dev/null 2>&1; then warn "npm не найден — запущен только бэкенд"
else
  if [ ! -d "$FRONT/node_modules" ]; then say "Ставлю зависимости интерфейса (npm ci, один раз)"; (cd "$FRONT" && { npm ci || npm install; }) || die "npm не справился"; fi
  say "Запускаю интерфейс из $FRONT/ (логи: logs/frontend.log)"
  (cd "$FRONT" && exec setsid npm run dev -- --host 127.0.0.1 --port 5173 --strictPort >"$ROOT/logs/frontend.log" 2>&1) &
  FRONTPID=$!; PIDS+=("$FRONTPID")
  for _ in $(seq 1 60); do busy 5173 && break; kill -0 "$FRONTPID" 2>/dev/null || { tail -n 20 logs/frontend.log; die "Интерфейс упал при запуске"; }; sleep 1; done
  busy 5173 || die "Интерфейс не поднялся за 60 с, см. logs/frontend.log"
  say "Интерфейс: http://localhost:5173"
  if [ "$BROWSER" = 1 ] && command -v xdg-open >/dev/null 2>&1; then xdg-open http://localhost:5173 >/dev/null 2>&1 || true; fi
fi

echo
say "Система работает. Остановить: Ctrl+C"
wait "$BACK"
