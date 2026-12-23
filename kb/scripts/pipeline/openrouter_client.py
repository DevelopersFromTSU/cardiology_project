"""Клиент OpenRouter (OpenAI chat/completions) для vision-моделей: figures_read --vision openrouter:<модель>.
Ключ: переменная OPENROUTER_API_KEY или строка OPENROUTER_API_KEY=... в файле .env в корне проекта (как в restore_llm.py);
значение нигде не печатается. Рассуждения выключаются (для чтения текста они не нужны); если модель такого параметра не принимает - повтор без него."""
import base64, os, re, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
USAGE = {"calls": 0, "in": 0, "out": 0}


def _key():
    k = os.environ.get("OPENROUTER_API_KEY", "")
    if not k and (ROOT / ".env").exists():
        for line in (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                n, v = line.split("=", 1)
                if n.strip() == "OPENROUTER_API_KEY":
                    k = v.strip().strip('"')
    return k


def have_key():
    return bool(_key())


def ask(model, prompt, images=(), temperature=0.0, max_tokens=4000, retries=5, think=False):
    import openai
    key = _key()
    if not key:
        raise RuntimeError("нет OPENROUTER_API_KEY (переменная среды или файл .env в корне проекта)")
    client = openai.OpenAI(api_key=key, base_url="https://openrouter.ai/api/v1", timeout=300, max_retries=0)
    content = [{"type": "text", "text": prompt}] + [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(im).decode()}} for im in images]
    extra = {} if think else {"reasoning": {"enabled": False}}
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": content}], temperature=temperature,
                                               max_tokens=max_tokens, extra_body=extra)
            if r.usage:
                USAGE["calls"] += 1; USAGE["in"] += r.usage.prompt_tokens or 0; USAGE["out"] += r.usage.completion_tokens or 0
            msg = r.choices[0].message.content if r.choices else None
            if not msg:
                raise RuntimeError("пустой ответ модели")
            return re.sub(r"<think>.*?</think>", "", msg, flags=re.S).strip()
        except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as e:
            if attempt < retries - 1:
                time.sleep(5 * 3 ** attempt); continue                     # 5, 15, 45, 135 с: общий лимит бесплатных моделей
            raise RuntimeError(f"OpenRouter: {type(e).__name__} после {retries} попыток") from None
        except openai.APIStatusError as e:
            if e.status_code == 400 and extra:
                extra = {}; continue                                       # модель не принимает параметр reasoning
            raise RuntimeError(f"OpenRouter HTTP {e.status_code}: {str(e.message)[:200]}") from None
