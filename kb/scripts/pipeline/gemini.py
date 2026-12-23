"""Клиент Gemini (REST). Ключ и модель берутся из переменных среды или из файла .env.gemini в корне проекта (в git не попадает).
Ключ передаётся только заголовком, в адрес и в вывод не попадает."""
import base64, json, os, re, time, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env():
    cfg = {}
    f = ROOT / ".env.gemini"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip()
    return {k: os.environ.get(k, cfg.get(k, "")) for k in ("GEMINI_API_KEY", "GEMINI_MODEL")}


THINK = {}      # модель -> уровень рассуждений, который она приняла: иначе каждый запрос начинался бы с отказа 400


def ask(prompt, images=(), model=None, temperature=0.0, max_tokens=2048, json_mode=False, retries=6):
    """prompt — текст; images — список PNG (bytes). Возвращает текст ответа."""
    env = _env()
    model = model or env["GEMINI_MODEL"] or "gemini-3.5-flash-lite"
    parts = [{"text": prompt}] + [{"inline_data": {"mime_type": "image/png", "data": base64.b64encode(im).decode()}} for im in images]
    think = THINK.get(model, os.environ.get("GEMINI_THINKING_LEVEL", "minimal"))      # рассуждения съедают лимит вывода; для чтения текста их сводим к минимуму: minimal -> при отказе low -> без параметра ("" - не передавать)
    gen = {"temperature": temperature, "maxOutputTokens": max_tokens, **({"responseMimeType": "application/json"} if json_mode else {})}
    if think:
        gen["thinkingConfig"] = {"thinkingLevel": think}
    body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": gen}
    # запрос при повторе строится заново: заголовки отправленного запроса несут Content-Length старого тела, и сервер ждал бы недостающие байты
    make = lambda b: urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                                            json.dumps(b).encode(), {"Content-Type": "application/json", "x-goog-api-key": env["GEMINI_API_KEY"]})
    req = make(body)
    attempt = 0         # считаем только сбои сети и сервера; подстройка лимита и рассуждений попыток не тратит
    while True:
        try:
            data = json.loads(urllib.request.urlopen(req, timeout=120).read())
            cand = data["candidates"][0]
            if cand.get("finishReason") == "MAX_TOKENS" and body["generationConfig"]["maxOutputTokens"] < 32000:
                body["generationConfig"]["maxOutputTokens"] *= 3          # ответ оборвался на лимите: повтор с большим
                req = make(body)
                continue
            THINK[model] = gen.get("thinkingConfig", {}).get("thinkingLevel", "")
            return "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if not p.get("thought"))
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")[:300]
            if e.code == 400 and "thinkingConfig" in body["generationConfig"] and ("thinking" in msg.lower()):
                if body["generationConfig"]["thinkingConfig"].get("thinkingLevel") != "low":
                    body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": "low"}   # minimal есть не у всех моделей: low - самый экономный из доступных
                else:
                    del body["generationConfig"]["thinkingConfig"]        # модель не принимает параметр рассуждений совсем
                req = make(body)
                continue
            attempt += 1
            if e.code in (429, 500, 503) and attempt < retries:
                time.sleep(2 ** (attempt - 1) * 3); continue
            raise RuntimeError(f"Gemini HTTP {e.code}: {re.sub(r'AQ[.][A-Za-z0-9_-]+', '***', msg)}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            attempt += 1
            if attempt < retries:
                time.sleep(2 ** (attempt - 1) * 3); continue
            raise


if __name__ == "__main__":
    print(ask("Ответь одним словом: работаешь?"))
