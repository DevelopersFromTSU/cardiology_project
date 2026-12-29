"""Локальная модель через Ollama на этой машине (CPU): провайдер «ollama:<модель>» в llm.py, например ollama:qwen3.5:4b.

Родной API Ollama (/api/generate), а не OpenAI-совместимый: только в нём задаётся размер окна (num_ctx) и выключаются
рассуждения (think). Окно по умолчанию 16384 токена — хватает на раздел резюме (до 14 000 знаков текста).
Настройка: OLLAMA_HOST (по умолчанию http://localhost:11434), KB_OLLAMA_CTX (размер окна)."""
import base64, http.client, json, os, re, time, urllib.error, urllib.request

HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
CTX = int(os.environ.get("KB_OLLAMA_CTX") or 16384)


def ready():
    try:
        urllib.request.urlopen(HOST + "/api/tags", timeout=3).read()
        return True
    except Exception:
        return False


def wait_ready(limit=180):
    """Ждать, пока служба поднимется: после нехватки памяти systemd перезапускает Ollama за несколько секунд."""
    end = time.time() + limit
    while time.time() < end:
        if ready():
            return True
        time.sleep(5)
    return False


def unload_others(keep):
    """Выгрузить из памяти все модели Ollama, кроме keep. Вернуть имена выгруженных."""
    try:
        loaded = json.loads(urllib.request.urlopen(HOST + "/api/ps", timeout=5).read()).get("models") or []
    except Exception:
        return []
    want = {keep, keep + ":latest"}
    gone = []
    for m in loaded:
        name = m.get("name") or m.get("model")
        if not name or name in want:
            continue
        try:
            req = urllib.request.Request(HOST + "/api/generate", json.dumps({"model": name, "keep_alive": 0}).encode(), {"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=60).read()
            gone.append(name)
        except Exception:
            pass
    return gone


def ask(model, prompt, images=(), temperature=0.0, max_tokens=2048, json_mode=False, retries=4, timeout=1800):
    body = {"model": model, "prompt": prompt, "stream": False, "think": False,
            "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": CTX}}
    if images:
        body["images"] = [base64.b64encode(im).decode() for im in images]
    if json_mode:
        body["format"] = "json"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(HOST + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
            data = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
            return re.sub(r"<think>.*?</think>", "", data.get("response") or "", flags=re.S).strip()
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")[:300]
            if e.code == 400 and "think" in msg and "think" in body:       # модель без режима рассуждений
                body.pop("think"); continue
            if e.code >= 500 and attempt < retries - 1:
                time.sleep(3 * 2 ** attempt); continue
            raise RuntimeError(f"Ollama HTTP {e.code}: {msg}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as e:
            if attempt < retries - 1:                  # обрыв посреди ответа (RemoteDisconnected) — чаще всего Ollama убита за память
                time.sleep(3 * 2 ** attempt); wait_ready(); continue
            raise RuntimeError(f"Ollama недоступна на {HOST} ({getattr(e, 'reason', e)}): запущена ли служба ollama?") from None
    raise RuntimeError("Ollama не ответила")
