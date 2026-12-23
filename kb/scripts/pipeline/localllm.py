"""Клиент локальной модели в контуре университета (OpenAI-совместимый /v1/chat/completions).
Настройки: переменные среды или файл .env.local-llm в корне проекта (в git не попадает). Ключ только в заголовке."""
import base64, json, os, re, time, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEYS = ("LOCAL_LLM_BASE_URL", "LOCAL_LLM_API_KEY", "LOCAL_LLM_MODEL", "LOCAL_LLM_ENABLE_THINKING")


def _env():
    cfg = {}
    f = ROOT / ".env.local-llm"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip().strip('"')
    return {k: os.environ.get(k, cfg.get(k, "")) for k in KEYS}


def ask(prompt, images=(), temperature=0.0, max_tokens=2048, json_mode=False, retries=3, timeout=600):
    env = _env()
    content = [{"type": "text", "text": prompt}] + [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(im).decode()}} for im in images]
    body = {"model": env["LOCAL_LLM_MODEL"], "messages": [{"role": "user", "content": content if images else prompt}],
            "temperature": temperature, "max_tokens": max_tokens, "stream": False,
            "chat_template_kwargs": {"enable_thinking": env["LOCAL_LLM_ENABLE_THINKING"].lower() == "true"}}
    if env["LOCAL_LLM_ENABLE_THINKING"].lower() != "true":
        body["reasoning_effort"] = "none"                          # Ollama (/v1): без рассуждений
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(env["LOCAL_LLM_BASE_URL"], json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + env["LOCAL_LLM_API_KEY"]})
    for attempt in range(retries):
        try:
            data = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
            if os.environ.get("LOCAL_LLM_DEBUG"):
                print(json.dumps(data, ensure_ascii=False)[:1500])
            return re.sub(r"<think>.*?</think>", "", data["choices"][0]["message"]["content"] or "", flags=re.S).strip()
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")[:300]
            if e.code in (429, 500, 502, 503) and attempt < retries - 1:
                time.sleep(3 * 2 ** attempt); continue
            raise RuntimeError(f"local LLM HTTP {e.code}: {msg.replace(env['LOCAL_LLM_API_KEY'], '***')}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries - 1:
                time.sleep(3 * 2 ** attempt); continue
            raise RuntimeError(f"local LLM недоступна ({getattr(e, 'reason', e)}). Нужен доступ к сети университета (VPN)?") from None


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "image":               # проверка зрения: python localllm.py image [файл.png]
        f = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "tests/ocr_eval/images/easy_02.png"
        print("ОТВЕТ:", ask("Перепиши весь текст с картинки дословно, каждый блок с новой строки.", [f.read_bytes()], max_tokens=800))
    else:
        os.environ["LOCAL_LLM_DEBUG"] = "1"                        # показать ответ сервера целиком (ключ в него не входит)
        print("ОТВЕТ:", repr(ask("Напиши привет", max_tokens=300)))
