"""Клиент Qwen в облаке Alibaba (DashScope, OpenAI Responses API).
Настройки — переменные среды или файл .env.qwen в корне проекта (в git не попадает; ключ вписывает сам пользователь):
    DASHSCOPE_API_KEY=...                                                   (обязательно)
    QWEN_MODEL=qwen3.8-27b                                                  (по умолчанию)
    QWEN_BASE_URL=https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1   (по умолчанию)
    QWEN_ENABLE_THINKING=false                                              (рассуждения; на схемах можно включить: true)
Ключ идёт только в заголовок запроса, в вывод и в сообщения об ошибках не попадает.
Проверка:  python scripts/pipeline/qwen_cloud.py            (текстовый запрос)
           python scripts/pipeline/qwen_cloud.py image файл.png   (запрос с картинкой)"""
import base64, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URL = "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen3.8-27b"


def _env():
    cfg = {}
    f = ROOT / ".env.qwen"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip().strip('"')
    keys = ("DASHSCOPE_API_KEY", "QWEN_MODEL", "QWEN_BASE_URL", "QWEN_ENABLE_THINKING")
    e = {k: os.environ.get(k) or cfg.get(k, "") for k in keys}
    e["QWEN_MODEL"] = e["QWEN_MODEL"] or DEFAULT_MODEL
    e["QWEN_BASE_URL"] = e["QWEN_BASE_URL"] or DEFAULT_URL
    return e


def have_key():
    return bool(_env()["DASHSCOPE_API_KEY"])


_client = {}
USAGE = {"calls": 0, "in": 0, "out": 0}   # токены за текущий запуск (печатается в конце build_book)


def _get_client(env):
    if "c" not in _client:
        from openai import OpenAI
        _client["c"] = OpenAI(api_key=env["DASHSCOPE_API_KEY"], base_url=env["QWEN_BASE_URL"], timeout=300, max_retries=0)
    return _client["c"]


def _text(resp):
    t = getattr(resp, "output_text", None)
    if t:
        return t
    out = []
    for item in resp.output:
        if item.type == "message":
            out += [c.text for c in item.content if getattr(c, "type", "") in ("output_text", "text")]
    return "".join(out)


def ask(prompt, images=(), temperature=0.0, max_tokens=4000, json_mode=False, retries=4, thinking=None):
    """prompt — текст; images — список PNG (bytes). Возвращает текст ответа.
    json_mode только добавляет в запрос просьбу про JSON: формат ответа разбирает вызывающий (figures_read.jparse)."""
    env = _env()
    if not env["DASHSCOPE_API_KEY"]:
        raise RuntimeError("не задан DASHSCOPE_API_KEY (переменная среды или файл .env.qwen в корне проекта)")
    import openai
    client = _get_client(env)
    think = (env["QWEN_ENABLE_THINKING"].lower() == "true") if thinking is None else thinking
    content = [{"type": "input_text", "text": prompt + ("\n\nОтвет — только один JSON-объект, без пояснений и без markdown." if json_mode else "")}]
    content += [{"type": "input_image", "image_url": "data:image/png;base64," + base64.b64encode(im).decode()} for im in images]
    for attempt in range(retries):
        try:
            resp = client.responses.create(model=env["QWEN_MODEL"], input=[{"role": "user", "content": content}],
                                           temperature=temperature, max_output_tokens=max_tokens,
                                           extra_body={"enable_thinking": think})
            u = getattr(resp, "usage", None)
            if u:                                                   # учёт расхода: сколько токенов ушло за прогон
                USAGE["calls"] += 1
                USAGE["in"] += getattr(u, "input_tokens", 0) or 0
                USAGE["out"] += getattr(u, "output_tokens", 0) or 0
            return _text(resp).strip()
        except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as e:
            if attempt < retries - 1:
                time.sleep(3 * 2 ** attempt); continue
            raise RuntimeError(f"Qwen недоступен: {type(e).__name__}") from None
        except openai.APIStatusError as e:
            raise RuntimeError(f"Qwen HTTP {e.status_code}: {str(e.message)[:300].replace(env['DASHSCOPE_API_KEY'], '***')}") from None


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "image":
        f = Path(sys.argv[2])
        print("ОТВЕТ:", ask("Перепиши весь текст с картинки дословно, каждый блок с новой строки.", [f.read_bytes()], max_tokens=800))
    else:
        print("ОТВЕТ:", ask("Что больше: 9.9 или 9.11? Ответь одним предложением.", max_tokens=200))
