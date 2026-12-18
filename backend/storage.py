"""Хранилище стенда: SQLite, данные сессий/сообщений/черновиков в JSON-колонках."""
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone

from .config import DB_PATH

_lock = threading.RLock()
_conn = sqlite3.connect(DB_PATH, check_same_thread=False)
_conn.row_factory = sqlite3.Row
_conn.execute("PRAGMA journal_mode=WAL")
_conn.executescript(
    """
    CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        status TEXT NOT NULL,
        batch_id TEXT,
        files TEXT NOT NULL DEFAULT '[]',
        ctx TEXT NOT NULL DEFAULT '{}'
    );
    CREATE TABLE IF NOT EXISTS messages (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        mode TEXT NOT NULL,
        created_at TEXT NOT NULL,
        data TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS ix_messages_session ON messages(session_id, created_at);
    CREATE TABLE IF NOT EXISTS drafts (
        session_id TEXT PRIMARY KEY,
        statements TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS llm_calls (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        created_at TEXT NOT NULL,
        data TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS ix_llm_calls_session ON llm_calls(session_id, created_at);
    CREATE TABLE IF NOT EXISTS batches (
        id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL,
        session_ids TEXT NOT NULL
    );
    """
)
_conn.commit()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


# ---------- сессии ----------

def _row_to_session(r: sqlite3.Row) -> dict:
    return {
        "id": r["id"],
        "title": r["title"],
        "createdAt": r["created_at"],
        "updatedAt": r["updated_at"],
        "status": r["status"],
        "batchId": r["batch_id"],
        "files": json.loads(r["files"]),
        "_ctx": json.loads(r["ctx"]),
    }


def create_session(title: str, batch_id: str | None = None, files: list | None = None,
                   status: str = "created") -> dict:
    sid = new_id("ses")
    ts = now_iso()
    with _lock:
        _conn.execute(
            "INSERT INTO sessions(id,title,created_at,updated_at,status,batch_id,files,ctx) VALUES(?,?,?,?,?,?,?,?)",
            (sid, title, ts, ts, status, batch_id, json.dumps(files or [], ensure_ascii=False), "{}"),
        )
        _conn.commit()
    return get_session(sid)


def get_session(sid: str) -> dict | None:
    with _lock:
        r = _conn.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
    return _row_to_session(r) if r else None


def list_sessions() -> list[dict]:
    with _lock:
        rows = _conn.execute("SELECT * FROM sessions ORDER BY updated_at DESC").fetchall()
    return [_row_to_session(r) for r in rows]


def update_session(sid: str, **fields) -> None:
    """fields: title, status, files (list), ctx (dict), batch_id"""
    cols, vals = [], []
    for k, v in fields.items():
        if k in ("files", "ctx"):
            v = json.dumps(v, ensure_ascii=False)
        cols.append(f"{k}=?")
        vals.append(v)
    cols.append("updated_at=?")
    vals.append(now_iso())
    vals.append(sid)
    with _lock:
        _conn.execute(f"UPDATE sessions SET {', '.join(cols)} WHERE id=?", vals)
        _conn.commit()


def touch_session(sid: str) -> None:
    update_session(sid)


def mutate_session(sid: str, fn) -> dict | None:
    """Атомарно: прочитать сессию, изменить функцией fn(session) и сохранить files/status/ctx/title."""
    with _lock:
        s = get_session(sid)
        if not s:
            return None
        fn(s)
        update_session(sid, title=s["title"], status=s["status"], files=s["files"], ctx=s["_ctx"])
        return get_session(sid)


def delete_session(sid: str) -> None:
    with _lock:
        _conn.execute("DELETE FROM sessions WHERE id=?", (sid,))
        _conn.execute("DELETE FROM messages WHERE session_id=?", (sid,))
        _conn.execute("DELETE FROM drafts WHERE session_id=?", (sid,))
        _conn.execute("DELETE FROM llm_calls WHERE session_id=?", (sid,))
        _conn.commit()


# ---------- сообщения ----------

def save_message(msg: dict) -> None:
    with _lock:
        _conn.execute(
            "INSERT OR REPLACE INTO messages(id,session_id,mode,created_at,data) VALUES(?,?,?,?,?)",
            (msg["id"], msg["sessionId"], msg["mode"], msg["createdAt"], json.dumps(msg, ensure_ascii=False)),
        )
        _conn.commit()


def get_message(mid: str) -> dict | None:
    with _lock:
        r = _conn.execute("SELECT data FROM messages WHERE id=?", (mid,)).fetchone()
    return json.loads(r["data"]) if r else None


def list_messages(sid: str, mode: str | None = None) -> list[dict]:
    with _lock:
        if mode:
            rows = _conn.execute(
                "SELECT data FROM messages WHERE session_id=? AND mode=? ORDER BY created_at, rowid", (sid, mode)
            ).fetchall()
        else:
            rows = _conn.execute(
                "SELECT data FROM messages WHERE session_id=? ORDER BY created_at, rowid", (sid,)
            ).fetchall()
    return [json.loads(r["data"]) for r in rows]


# ---------- черновики ----------

def get_draft(sid: str) -> list[dict]:
    with _lock:
        r = _conn.execute("SELECT statements FROM drafts WHERE session_id=?", (sid,)).fetchone()
    return json.loads(r["statements"]) if r else []


def save_draft(sid: str, statements: list[dict]) -> None:
    with _lock:
        _conn.execute(
            "INSERT OR REPLACE INTO drafts(session_id, statements) VALUES(?,?)",
            (sid, json.dumps(statements, ensure_ascii=False)),
        )
        _conn.commit()


# ---------- полные запросы к модели (режим «Исследователь») ----------

def save_llm_calls(sid: str, run_id: str, run_label: str, calls: list[dict]) -> None:
    if not calls:
        return
    ts = now_iso()
    with _lock:
        for i, c in enumerate(calls):
            data = {**c, "runId": run_id, "runLabel": run_label}
            _conn.execute(
                "INSERT INTO llm_calls(id, session_id, run_id, created_at, data) VALUES(?,?,?,?,?)",
                (new_id("call"), sid, run_id, f"{ts}#{i:03d}", json.dumps(data, ensure_ascii=False)),
            )
        _conn.commit()


def list_llm_calls(sid: str) -> list[dict]:
    with _lock:
        rows = _conn.execute(
            "SELECT id, data FROM llm_calls WHERE session_id=? ORDER BY created_at, rowid", (sid,)
        ).fetchall()
    return [{"id": r["id"], **json.loads(r["data"])} for r in rows]


# ---------- пакеты ----------

def create_batch(session_ids: list[str]) -> str:
    bid = new_id("batch")
    with _lock:
        _conn.execute(
            "INSERT INTO batches(id, created_at, session_ids) VALUES(?,?,?)",
            (bid, now_iso(), json.dumps(session_ids)),
        )
        _conn.commit()
    return bid


def get_batch(bid: str) -> dict | None:
    with _lock:
        r = _conn.execute("SELECT * FROM batches WHERE id=?", (bid,)).fetchone()
    return {"id": r["id"], "createdAt": r["created_at"], "sessionIds": json.loads(r["session_ids"])} if r else None
