"""Единая точка вызова моделей с переключением. Кто чем занимается, задаёт work/kb/settings.json:
    {"vision": "gemini", "text": "gemini", "joints": "gemini"}
Роли: vision — чтение картинок; joints — стыки таблиц между страницами; text — резюме разделов, выбор разделов, оценка ответов.
Провайдеры: gemini | qwen (облако Alibaba) | local (университет, только текст) | openrouter:<модель>.
Ключи лежат в .env.* в корне проекта, сюда и в ответы интерфейса не попадают."""
import json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = Path(os.environ.get("KB_HOME") or ROOT / "work/kb") / "settings.json"
DEFAULT = {"vision": "gemini", "text": "gemini", "joints": "gemini", "detector": "v7"}      # detector — тег весов RF-DETR в models/
ROLES = {"vision": "Чтение картинок", "joints": "Стыки таблиц", "text": "Резюме, выбор разделов, оценка"}


def settings():
    try:
        return {**DEFAULT, **json.loads(SETTINGS.read_text(encoding="utf-8"))}
    except (OSError, ValueError):
        return dict(DEFAULT)


def check(role, provider):
    """Текст ошибки, если провайдер для роли не годится, иначе None."""
    if role not in ROLES:
        return f"неизвестная роль «{role}»"
    if provider not in ("gemini", "qwen", "local") and not (provider.startswith("openrouter:") and len(provider) > 11):
        return f"неизвестная модель «{provider}»"
    if role == "vision" and provider == "local":
        return "модель университета не видит картинок"
    return None


def save(new):
    s = settings()
    for role, prov in new.items():
        if role == "detector":
            err = None if (ROOT / "models" / prov / "checkpoint_best_total.pth").exists() and "/" not in prov and "\\" not in prov else f"нет весов models/{prov}"
        else:
            err = check(role, prov)
        if err:
            raise ValueError(err)
        s[role] = prov
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    return s


def available():
    """[{id, title, ready, model, vision}] — без значений ключей."""
    import gemini, localllm, openrouter_client, qwen_cloud
    g, q, l = gemini._env(), qwen_cloud._env(), localllm._env()
    return [{"id": "gemini", "title": "Gemini", "ready": bool(g["GEMINI_API_KEY"]), "model": g["GEMINI_MODEL"], "vision": True},
            {"id": "qwen", "title": "Qwen (облако Alibaba)", "ready": bool(q["DASHSCOPE_API_KEY"]), "model": q["QWEN_MODEL"], "vision": True},
            {"id": "local", "title": "Qwen (университет, нужен VPN)", "ready": bool(l["LOCAL_LLM_BASE_URL"]), "model": l["LOCAL_LLM_MODEL"], "vision": False},
            {"id": "openrouter:", "title": "OpenRouter", "ready": openrouter_client.have_key(), "model": "", "vision": True}]


def ask(prompt, images=(), role="text", provider=None, max_tokens=4000, json_mode=False, retries=3):
    p = provider or os.environ.get(f"KB_LLM_{role.upper()}") or settings()[role]
    err = check(role, p)
    if err:
        raise RuntimeError(err)
    if images and p == "local":
        raise RuntimeError("модель университета не видит картинок")
    if p.startswith("openrouter:"):
        from openrouter_client import ask as f
        return f(p[11:], prompt + ("\n\nОтвет — только один JSON-объект." if json_mode else ""), images, max_tokens=max_tokens, retries=retries)
    mod = {"gemini": "gemini", "qwen": "qwen_cloud", "local": "localllm"}[p]
    return __import__(mod).ask(prompt, images, max_tokens=max_tokens, json_mode=json_mode, retries=retries)


def ask_json(prompt, **kw):
    t = ask(prompt, json_mode=True, **kw)
    try:
        return json.loads(t[t.index("{"):t.rindex("}") + 1])
    except ValueError:
        raise RuntimeError("модель вернула не JSON") from None
