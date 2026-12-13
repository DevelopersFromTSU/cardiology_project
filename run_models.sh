#!/usr/bin/env bash
# Серия прогонов: несколько моделей × 6 анкет, с подробными логами.
#   bash run_models.sh PROVIDER_ID [модель ...]
# Без списка моделей берутся три модели по умолчанию (см. ниже).
# Логи: logs/exp_<дата_время>/  (общий журнал, лог каждой модели, память по времени)
# Запускайте так, чтобы закрытие терминала не убило процесс:  nohup setsid bash run_models.sh ID &
cd "$(dirname "$0")" || exit 1
PROVIDER="${1:-}"; shift || true
MODELS=("$@"); [ ${#MODELS[@]} -eq 0 ] && MODELS=(qwen3.5:4b-16k qwen3.5:9b-16k gigachat-lightning-16k:latest)
ANKETAS=(anketa_11 anketa_11_med anketa_11_lay anketa_12 anketa_12_med anketa_12_lay)
PY=${PY:-.venv/bin/python}
[ -x "$PY" ] || { echo "Нет .venv — сначала bash start.sh --install"; exit 1; }
if [ -z "$PROVIDER" ]; then
  echo "Укажите id провайдера. Доступные (ключи не показываются):"; "$PY" - <<'PYEOF'
import json
d = json.load(open("backend/data/providers.json", encoding="utf-8"))
items = d.get("providers", d) if isinstance(d, dict) else d
if isinstance(items, dict):
    items = [{"id": k, **v} for k, v in items.items() if isinstance(v, dict)]
for p in items:
    if isinstance(p, dict):
        print("  ", p.get("id"), "—", p.get("name"), "| модели:", p.get("models"))
PYEOF
  exit 1
fi

STAMP="$(date +%Y%m%d_%H%M)"; LOG="logs/exp_$STAMP"; mkdir -p "$LOG"
J="$LOG/journal.log"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$J"; }

docker compose -p cardiology -f pipeline/docker-compose.yml up -d >>"$J" 2>&1
# память каждые 20 с — чтобы после сбоя было видно, что её съело
( while true; do { date '+%F %T'; free -m | sed -n '1,2p'; ps -eo rss,comm --sort=-rss | head -4; echo; } >>"$LOG/memory.log"; sleep 20; done ) &
MEMPID=$!; trap 'kill $MEMPID 2>/dev/null' EXIT

say "Старт серии. Провайдер: $PROVIDER. Модели: ${MODELS[*]}. Анкет: ${#ANKETAS[@]}"
{ echo "--- система"; uname -a; free -m; nvidia-smi 2>&1 | head -15; ollama ps; git rev-parse --short HEAD 2>&1; } >>"$LOG/system.txt" 2>&1

for M in "${MODELS[@]}"; do
  L="$(echo "$M" | tr ':/' '__')"
  say "=== $M (прогон $L) ==="
  ollama stop "$M" >/dev/null 2>&1; sleep 2
  S=$(date +%s)
  "$PY" -u -m eval.run_eval --label "$L" --provider "$PROVIDER" --model "$M" --only "${ANKETAS[@]}" \
      2>&1 | tee "$LOG/run_$L.log"
  RC=${PIPESTATUS[0]}
  say "run_eval завершился с кодом $RC за $(( $(date +%s) - S )) с"
  [ "$RC" -ne 0 ] && say "ОШИБКА: подробности в $LOG/run_$L.log (и память: $LOG/memory.log)"
  "$PY" -u -m eval.session_report "$L" >"$LOG/report_$L.log" 2>&1 || say "session_report не собрался, см. $LOG/report_$L.log"
  "$PY" -m eval.report "$L" >>"$LOG/report_$L.log" 2>&1
  { echo "--- после $M"; ollama ps; free -m | sed -n '1,2p'; } >>"$LOG/system.txt" 2>&1
  ollama stop "$M" >/dev/null 2>&1
done
say "Серия окончена. Результаты: eval/runs/<прогон>/, логи: $LOG/"
