"""Локальная модель через Ollama на этой машине (CPU): провайдер «ollama:<модель>» в llm.py, например ollama:qwen3.5:4b.

Родной API Ollama (/api/generate), а не OpenAI-совместимый: только в нём задаётся размер окна (num_ctx) и выключаются
рассуждения (think). Окно по умолчанию 16384 токена — хватает на раздел резюме (до 14 000 знаков текста).
Настройка: OLLAMA_HOST (по умолчанию http://localhost:11434), KB_OLLAMA_CTX (размер окна)."""
import base64, json, os, re, time, urllib.error, urllib.request

HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
CTX = int(os.environ.get("KB_OLLAMA_CTX") or 16384)


def ready():
    try:
        urllib.request.urlopen(HOST + "/api/tags", timeout=3).read()
        return True
    except Exception:
        return False


def ask(model, prompt, images=(), temperature=0.0, max_tokens=2048, json_mode=False, retries=3, timeout=1800):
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
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries - 1:
                time.sleep(3 * 2 ** attempt); continue
            raise RuntimeError(f"Ollama недоступна на {HOST} ({getattr(e, 'reason', e)}): запущена ли служба ollama?") from None
    raise RuntimeError("Ollama не ответила")
