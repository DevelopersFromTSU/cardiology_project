"""Журнал обработки по сессиям: что делает конвейер прямо сейчас (шаги, время, ошибки).

Обработка анкеты идёт в одном рабочем потоке (processing._run). Пока он работает с сессией, её id лежит
в ContextVar; обработчик logging забирает все записи этого потока и пишет их в logs/sessions/<id>.jsonl.
Фронтенд читает их через GET /api/sessions/{id}/logs?after=N (вкладка «Логи»).

Файл, а не память: журнал переживает перезапуск сервера и его можно открыть руками.
Шумные записи (запросы httpx, загрузка моделей с HuggingFace) отбрасываются, предупреждения и ошибки — нет.
"""
import contextlib
import contextvars
import json
import logging
import re
import threading
import time
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parents[1] / "logs" / "sessions"
MAX_LINES = 5000  # больше не отдаём за раз (обычный прогон — 30–60 строк)

_current: contextvars.ContextVar[str | None] = contextvars.ContextVar("session_log_id", default=None)
_lock = threading.Lock()
_seq: dict[str, int] = {}

_NOISY_LOGGERS = ("httpx", "httpcore", "urllib3", "huggingface_hub", "filelock", "sentence_transformers",
                  "FlagEmbedding", "transformers")
_NOISY_TEXT = re.compile(r"huggingface\.co|HTTP Request:")
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

log = logging.getLogger("pipeline")


def _path(session_id: str) -> Path:
    return LOG_DIR / f"{session_id}.jsonl"


def _next_seq(session_id: str) -> int:
    if session_id not in _seq:
        p = _path(session_id)
        _seq[session_id] = sum(1 for _ in p.open(encoding="utf-8")) if p.exists() else 0
    _seq[session_id] += 1
    return _seq[session_id]


def add(session_id: str, msg: str, level: str = "INFO", source: str = "pipeline") -> None:
    if not session_id or not _SAFE_ID.match(session_id):
        return
    with _lock:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        line = {"seq": _next_seq(session_id), "ts": time.time(), "level": level, "source": source, "msg": msg}
        with _path(session_id).open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


def get(session_id: str, after: int = 0) -> dict:
    """→ {"lines": [{seq, ts, level, source, msg}], "next": последний seq}"""
    lines: list[dict] = []
    last = after
    p = _path(session_id) if _SAFE_ID.match(session_id or "") else None
    if p and p.exists():
        with _lock, p.open(encoding="utf-8") as f:
            for raw in f:
                try:
                    rec = json.loads(raw)
                except ValueError:
                    continue
                if rec.get("seq", 0) > after:
                    lines.append(rec)
                    last = rec["seq"]
                    if len(lines) >= MAX_LINES:
                        break
    return {"lines": lines, "next": last}


def forget(session_id: str) -> None:
    """Удалить журнал сессии (при удалении сессии)."""
    if not _SAFE_ID.match(session_id or ""):
        return
    with _lock:
        _seq.pop(session_id, None)
        _path(session_id).unlink(missing_ok=True)


class _Handler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        sid = _current.get()
        if not sid:
            return
        try:
            msg = record.getMessage()
            if record.levelno < logging.WARNING and (
                record.name.startswith(_NOISY_LOGGERS) or _NOISY_TEXT.search(msg)
            ):
                return
            if record.exc_info and record.levelno >= logging.ERROR:
                msg += "\n" + logging.Formatter().formatException(record.exc_info)
            add(sid, msg[:8000], record.levelname, record.name)
        except Exception:  # журнал не должен ронять обработку
            pass


_installed = False


def install() -> None:
    """Подключить обработчик к корневому логгеру (один раз, при старте сервера)."""
    global _installed
    if not _installed:
        logging.getLogger().addHandler(_Handler(level=logging.INFO))
        _installed = True


@contextlib.contextmanager
def bind(session_id: str):
    """Всё, что логируется в этом потоке внутри блока, попадает в журнал сессии."""
    token = _current.set(session_id)
    try:
        yield
    finally:
        _current.reset(token)


def step(msg: str, *args) -> None:
    """Короткая строка о шаге конвейера (пишется и в общий лог сервера)."""
    log.info(msg, *args)


def warn(msg: str, *args) -> None:
    log.warning(msg, *args)


@contextlib.contextmanager
def timed(start_msg: str, done_msg: str = "готово"):
    """step(start_msg) … step(f"{done_msg} за X с")"""
    step(start_msg)
    t = time.perf_counter()
    yield
    step("%s за %.1f с", done_msg, time.perf_counter() - t)
