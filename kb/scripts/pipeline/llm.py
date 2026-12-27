"""Единая точка вызова моделей с переключением. Кто чем занимается, задаёт work/kb/settings.json:
    {"vision": "cv", "text": "ollama:qwen3.5:4b", "joints": "rule"}
Роли: vision — чтение картинок; joints — стыки таблиц между страницами; text — резюме разделов, выбор разделов, оценка ответов.
Провайдеры: ollama:<модель> (Ollama на этой машине, CPU) | gemini | qwen (облако Alibaba) | local (университет, только текст) |
openrouter:<модель>. Для картинок есть ещё cv (OCR + OpenCV, тип картинки — qwen3.5:4b в Ollama), для стыков таблиц — rule (код).
По умолчанию всё локально: книги никуда не уходят.
Ключи лежат в .env.* в корне проекта, сюда и в ответы интерфейса не попадают."""
import json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = Path(os.environ.get("KB_HOME") or ROOT / "work/kb") / "settings.json"
DEFAULT = {"vision": "cv", "text": "ollama:qwen3.5:4b", "joints": "rule", "detector": "v7"}      # detector — тег весов RF-DETR в models/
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
    if role == "vision" and provider == "cv" or role == "joints" and provider == "rule":
        return None
    if provider not in ("gemini", "qwen", "local") and not (provider.startswith(("openrouter:", "ollama:")) and len(provider.split(":", 1)[1]) > 0):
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
    import ollama_llm
    return [{"id": "ollama:qwen3.5:4b", "title": "Ollama на этой машине (qwen3.5:4b, CPU)", "ready": ollama_llm.ready(), "model": "qwen3.5:4b", "vision": True},
            {"id": "gemini", "title": "Gemini", "ready": bool(g["GEMINI_API_KEY"]), "model": g["GEMINI_MODEL"], "vision": True},
            {"id": "qwen", "title": "Qwen (облако Alibaba)", "ready": bool(q["DASHSCOPE_API_KEY"]), "model": q["QWEN_MODEL"], "vision": True},
            {"id": "local", "title": "Qwen (университет, нужен VPN)", "ready": bool(l["LOCAL_LLM_BASE_URL"]), "model": l["LOCAL_LLM_MODEL"], "vision": False},
            {"id": "openrouter:", "title": "OpenRouter", "ready": openrouter_client.have_key(), "model": "", "vision": True}]


def provider(role):
    """Кто сейчас выполняет роль: переменная KB_LLM_<РОЛЬ> (так build_all.py ставит локальную модель) или настройки сайта."""
    return os.environ.get(f"KB_LLM_{role.upper()}") or settings()[role]


def ask(prompt, images=(), role="text", provider=None, max_tokens=4000, json_mode=False, retries=3):
    p = provider or globals()["provider"](role)
    err = check(role, p)
    if err:
        raise RuntimeError(err)
    if images and p == "local":
        raise RuntimeError("модель университета не видит картинок")
    if p.startswith("ollama:"):
        from ollama_llm import ask as f
        return f(p[7:], prompt, images, max_tokens=max_tokens, json_mode=json_mode, retries=retries)
    if p in ("cv", "rule"):
        raise RuntimeError(f"«{p}» — разбор кодом, а не модель: для роли {role} выберите модель")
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
