"""Долгие задачи по одной: обработка книги, резюме, обучение детектора, расчёт метрик. Журнал — work/kb/jobs/<id>.log, состояние — <id>.json."""
import _env
import json, os, queue, signal, subprocess, sys, threading, time, traceback, uuid

import edits
from _env import KB, ROOT

DIR = KB / "jobs"
_q, _run, _stop = queue.Queue(), {}, set()


class Stopped(Exception):
    pass


def _save(j):
    edits.write_json(DIR / f"{j['id']}.json", j)


def get(jid, tail=200):
    p = DIR / f"{jid}.json"
    if not jid.isalnum() or not p.exists():
        return None
    j = json.loads(p.read_text(encoding="utf-8")); f = DIR / f"{jid}.log"
    j["log"] = f.read_text(encoding="utf-8", errors="replace").splitlines()[-tail:] if f.exists() else []
    return j


def listing(n=30):
    fs = sorted(DIR.glob("*.json"), key=lambda p: -p.stat().st_mtime)[:n] if DIR.exists() else []
    return sorted((json.loads(p.read_text(encoding="utf-8")) for p in fs), key=lambda j: j["created"], reverse=True)


def active(kind=None, ref=None):
    return [j for j in listing(100) if j["status"] in ("queued", "running") and (not kind or j["kind"] == kind) and (not ref or j["ref"] == ref)]


def add(kind, title, fn, author="", ref=None):
    """fn(ctx) — сама задача; ctx.log(text), ctx.cmd([...]) — дочерний процесс, ctx.progress(сделано, всего), ctx.check() — не остановили ли."""
    j = {"id": uuid.uuid4().hex[:10], "kind": kind, "title": title, "author": author, "ref": ref, "status": "queued", "created": time.time(), "started": None, "finished": None,
         "done": 0, "total": 0, "error": None, "result": None}
    DIR.mkdir(parents=True, exist_ok=True); _save(j)
    _q.put((j, fn))
    return j


def stop(jid):
    j = get(jid)
    if not j or j["status"] not in ("queued", "running"):
        return False
    _stop.add(jid)
    p = _run.get(jid)
    if p and p.poll() is None:                       # вместе с дочерними: обучение само запускает процессы
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
        else:
            os.killpg(p.pid, signal.SIGTERM)
    return True


class Ctx:
    def __init__(self, j):
        self.j, self.f = j, open(DIR / f"{j['id']}.log", "a", encoding="utf-8", buffering=1)

    def log(self, text):
        self.f.write(f"[{time.strftime('%H:%M:%S')}] {text}\n")

    def check(self):
        if self.j["id"] in _stop:
            raise Stopped()

    def progress(self, done, total):
        self.j.update(done=done, total=total); _save(self.j); self.check()

    def cmd(self, args):
        self.check(); self.log("запуск: " + " ".join(os.path.basename(str(a)) if i == 1 else str(a) for i, a in enumerate(args[1:], 1)))
        kw = {} if os.name == "nt" else {"start_new_session": True}
        p = subprocess.Popen([str(a) for a in args], cwd=ROOT, stdout=self.f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env={**os.environ, "PYTHONUNBUFFERED": "1"}, **kw)
        _run[self.j["id"]] = p
        code = p.wait(); _run.pop(self.j["id"], None); self.check()
        if code:
            raise RuntimeError(f"шаг завершился с ошибкой (код {code}), подробности в журнале")


def _worker():
    while True:
        j, fn = _q.get(); c = Ctx(j)
        try:
            c.check()
            j.update(status="running", started=time.time()); _save(j)
            j["result"] = fn(c); j["status"] = "done"
        except Stopped:
            j["status"] = "stopped"; c.log("остановлено")
        except BaseException as e:
            j.update(status="error", error=str(e)[:400] or type(e).__name__); c.log(traceback.format_exc())
        j["finished"] = time.time(); _save(j); c.f.close(); _stop.discard(j["id"])


def start():
    """При старте сервиса: незаконченные задачи прошлого запуска помечаются прерванными."""
    for j in listing(1000):
        if j["status"] in ("queued", "running"):
            j.update(status="error", error="прервано: сервис перезапустили", finished=time.time()); _save(j)
    threading.Thread(target=_worker, daemon=True).start()


PY = sys.executable
