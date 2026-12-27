"""Реестр LLM-провайдеров стенда. Хранится в backend/data/providers.json и правится из интерфейса.

Один провайдер = один тип (kind) + адрес/ключ + список моделей. Активна одна пара «провайдер + модель»
на весь стенд (глобальный выбор). При первом запуске реестр заполняется из .env (YANDEX_*, QWEN_*,
LOCAL_LLM_*, GEMINI_*, GIGACHAT_*), дальше источник правды — файл.

Клиенты в pipeline/pipeline3_retrieve читают настройки из переменных окружения, поэтому apply_active()
перед каждым обращением к модели выставляет их из реестра и сбрасывает закешированные клиенты, если
конфигурация изменилась. Ключи наружу (в API) не отдаются — только признак «ключ есть» и последние символы.
"""
import json
import os
import subprocess
import sys
import threading
import uuid

from .config import DATA_DIR, FAKE_LLM, ROOT_DIR

PATH = DATA_DIR / "providers.json"
_lock = threading.RLock()

KINDS: dict[str, dict] = {
    "yandex": {"label": "YandexGPT", "cloud": True, "env": "yandex"},
    "qwen": {"label": "Qwen Cloud", "cloud": True, "env": "qwen"},
    "gemini": {"label": "Google Gemini", "cloud": True, "env": "gemini"},
    "gigachat": {"label": "GigaChat", "cloud": True, "env": "gigachat"},
    "openai": {"label": "Свой сервер (OpenAI-совместимый)", "cloud": False, "env": "local"},
}

# все переменные, которыми управляет реестр: перед применением выбранного провайдера они очищаются,
# чтобы остатки из .env другого провайдера не подмешивались
MANAGED_ENV = (
    "LLM_PROVIDER",
    "YANDEX_API_KEY", "YANDEX_FOLDER_ID", "YANDEX_MODEL_URI", "YANDEX_BASE_URL",
    "QWEN_API_KEY", "DASHSCOPE_API_KEY", "QWEN_BASE_URL", "QWEN_MODEL",
    "LOCAL_LLM_BASE_URL", "LOCAL_LLM_API_KEY", "LOCAL_LLM_MODEL",
    "GEMINI_API_KEY", "GEMINI_BASE_URL", "GEMINI_MODEL",
    "GIGACHAT_CREDENTIALS", "GIGACHAT_SCOPE", "GIGACHAT_BASE_URL", "GIGACHAT_MODEL",
    "GIGACHAT_CA_BUNDLE", "GIGACHAT_VERIFY_SSL",
)

_applied_sig: str | None = None
_pinned: tuple[str, str] | None = None  # (providerId, model): для скриптов оценки, чтобы выбор в UI не менял прогон


# ---------- хранение ----------

def _clean_models(models) -> list[str]:
    out: list[str] = []
    for m in models or []:
        m = str(m).strip()
        if m and m not in out:
            out.append(m)
    return out


def _slug(kind: str, taken: set[str]) -> str:
    if kind not in taken:
        return kind
    while True:
        pid = f"{kind}-{uuid.uuid4().hex[:4]}"
        if pid not in taken:
            return pid


def _new(kind: str, **kw) -> dict:
    return {
        "id": kw.pop("id", kind),
        "name": kw.pop("name", KINDS[kind]["label"]),
        "kind": kind,
        "apiKey": "",
        "baseUrl": "",
        "folderId": "",
        "scope": "",
        "caBundle": "",
        "verifySsl": True,
        "cloud": KINDS[kind]["cloud"],
        "models": [],
        **kw,
    }


def _seed_from_env() -> dict:
    e = os.environ.get
    providers: list[dict] = []
    if e("YANDEX_API_KEY"):
        folder = (e("YANDEX_FOLDER_ID") or "").strip()
        uri = (e("YANDEX_MODEL_URI") or "").strip()
        model = uri.removeprefix(f"gpt://{folder}/") if uri else "yandexgpt-lite/latest"
        providers.append(_new("yandex", apiKey=e("YANDEX_API_KEY", "").strip(), folderId=folder,
                              baseUrl=e("YANDEX_BASE_URL", "").strip(), models=[model]))
    if e("QWEN_API_KEY") or e("DASHSCOPE_API_KEY"):
        providers.append(_new("qwen", apiKey=(e("QWEN_API_KEY") or e("DASHSCOPE_API_KEY") or "").strip(),
                              baseUrl=e("QWEN_BASE_URL", "").strip(), models=[e("QWEN_MODEL") or "qwen3.8-27b"]))
    if e("LOCAL_LLM_BASE_URL"):
        providers.append(_new("openai", id="local", name="Университетская (локальная)",
                              apiKey=(e("LOCAL_LLM_API_KEY") or "").strip().replace("none", ""),
                              baseUrl=e("LOCAL_LLM_BASE_URL", "").strip(),
                              models=[e("LOCAL_LLM_MODEL") or "qwen3.8-27b-q4km"]))
    if e("GEMINI_API_KEY") or e("GOOGLE_API_KEY"):
        providers.append(_new("gemini", apiKey=(e("GEMINI_API_KEY") or e("GOOGLE_API_KEY") or "").strip(),
                              models=_clean_models([e("GEMINI_MODEL")])))
    if e("GIGACHAT_CREDENTIALS"):
        providers.append(_new("gigachat", apiKey=e("GIGACHAT_CREDENTIALS", "").strip(),
                              scope=e("GIGACHAT_SCOPE", "").strip(), models=_clean_models([e("GIGACHAT_MODEL")])))

    wanted = {"yandex": "yandex", "qwen": "qwen", "local": "openai"}.get((e("LLM_PROVIDER") or "yandex").strip().lower())
    active = None
    for p in providers:
        if p["kind"] == wanted and p["models"]:
            active = {"providerId": p["id"], "model": p["models"][0]}
            break
    if active is None:
        for p in providers:
            if p["models"]:
                active = {"providerId": p["id"], "model": p["models"][0]}
                break
    return {"active": active, "providers": providers}


def _load() -> dict:
    with _lock:
        if not PATH.exists():
            data = _seed_from_env()
            _save(data)
            return data
        return json.loads(PATH.read_text(encoding="utf-8"))


def _save(data: dict) -> None:
    with _lock:
        PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)  # в файле лежат ключи
        except OSError:
            pass
        os.replace(tmp, PATH)


def _find(data: dict, provider_id: str) -> dict:
    for p in data["providers"]:
        if p["id"] == provider_id:
            return p
    raise KeyError(provider_id)


def _fix_active(data: dict) -> None:
    """Активная пара должна существовать; иначе берём первую доступную модель."""
    a = data.get("active")
    if a:
        try:
            if a["model"] in _find(data, a["providerId"])["models"]:
                return
        except KeyError:
            pass
    data["active"] = None
    for p in data["providers"]:
        if p["models"]:
            data["active"] = {"providerId": p["id"], "model": p["models"][0]}
            return


# ---------- публичный вид и правки ----------

def _public(p: dict) -> dict:
    key = p.get("apiKey") or ""
    return {
        "id": p["id"], "name": p["name"], "kind": p["kind"], "cloud": bool(p.get("cloud")),
        "baseUrl": p.get("baseUrl", ""), "folderId": p.get("folderId", ""), "scope": p.get("scope", ""),
        "caBundle": p.get("caBundle", ""), "verifySsl": bool(p.get("verifySsl", True)),
        "models": list(p.get("models") or []),
        "hasKey": bool(key),
        "keyHint": ("••••" + key[-4:]) if len(key) >= 12 else ("••••" if key else ""),
    }


def state() -> dict:
    with _lock:
        data = _load()
        return {"active": data.get("active"), "providers": [_public(p) for p in data["providers"]]}


def _validate(data: dict, p: dict) -> None:
    if not p["name"].strip():
        raise ValueError("Укажите название провайдера")
    if p["kind"] == "openai" and not p["baseUrl"].strip():
        raise ValueError("Для своего сервера нужен адрес (например http://10.0.0.5:8000/v1)")
    if p["kind"] == "yandex" and not p["folderId"].strip():
        raise ValueError("Для YandexGPT нужен ID каталога")
    for other in data["providers"]:
        if other["id"] != p["id"] and other["name"].strip().lower() == p["name"].strip().lower():
            raise ValueError("Провайдер с таким названием уже есть")


def _apply_fields(p: dict, body: dict) -> None:
    for k in ("name", "baseUrl", "folderId", "scope", "caBundle"):
        if k in body and body[k] is not None:
            p[k] = str(body[k]).strip()
    if body.get("verifySsl") is not None:
        p["verifySsl"] = bool(body["verifySsl"])
    if body.get("cloud") is not None and p["kind"] == "openai":
        p["cloud"] = bool(body["cloud"])
    if body.get("clearKey"):
        p["apiKey"] = ""
    elif (body.get("apiKey") or "").strip():  # пустое поле = «не менять»
        p["apiKey"] = body["apiKey"].strip()
    if body.get("models") is not None:
        p["models"] = _clean_models(body["models"])


def create(body: dict) -> dict:
    kind = body.get("kind")
    if kind not in KINDS:
        raise ValueError("Неизвестный тип провайдера")
    with _lock:
        data = _load()
        p = _new(kind, id=_slug(kind, {x["id"] for x in data["providers"]}))
        p["name"] = ""
        _apply_fields(p, body)
        _validate(data, p)
        data["providers"].append(p)
        _fix_active(data)
        _save(data)
    return state()


def update(provider_id: str, body: dict) -> dict:
    with _lock:
        data = _load()
        p = _find(data, provider_id)
        draft = dict(p)
        _apply_fields(draft, body)
        _validate(data, draft)
        p.update(draft)
        _fix_active(data)
        _save(data)
    return state()


def delete(provider_id: str) -> dict:
    with _lock:
        data = _load()
        _find(data, provider_id)
        data["providers"] = [p for p in data["providers"] if p["id"] != provider_id]
        _fix_active(data)
        _save(data)
    return state()


def set_active(provider_id: str, model: str) -> dict:
    with _lock:
        data = _load()
        p = _find(data, provider_id)
        if model not in p["models"]:
            raise ValueError("Такой модели нет в списке провайдера")
        data["active"] = {"providerId": provider_id, "model": model}
        _save(data)
    return state()


# ---------- применение к клиентам ----------

def _yandex_uri(p: dict, model: str) -> str:
    return model if "://" in model else f"gpt://{p['folderId']}/{model}"


def env_for(p: dict, model: str) -> dict[str, str]:
    """Переменные окружения, которые читают клиенты из pipeline/pipeline3_retrieve."""
    env = {"LLM_PROVIDER": KINDS[p["kind"]]["env"]}
    key, base = p.get("apiKey") or "", p.get("baseUrl") or ""
    kind = p["kind"]
    if kind == "yandex":
        env.update(YANDEX_API_KEY=key, YANDEX_FOLDER_ID=p["folderId"], YANDEX_MODEL_URI=_yandex_uri(p, model))
        if base:
            env["YANDEX_BASE_URL"] = base
    elif kind == "qwen":
        env.update(QWEN_API_KEY=key, QWEN_MODEL=model)
        if base:
            env["QWEN_BASE_URL"] = base
    elif kind == "openai":
        env.update(LOCAL_LLM_BASE_URL=base, LOCAL_LLM_API_KEY=key or "none", LOCAL_LLM_MODEL=model)
    elif kind == "gemini":
        env.update(GEMINI_API_KEY=key, GEMINI_MODEL=model)
        if base:
            env["GEMINI_BASE_URL"] = base
    elif kind == "gigachat":
        env.update(GIGACHAT_CREDENTIALS=key, GIGACHAT_MODEL=model, GIGACHAT_VERIFY_SSL="true" if p.get("verifySsl", True) else "false")
        for k, v in (("GIGACHAT_SCOPE", p.get("scope")), ("GIGACHAT_BASE_URL", base), ("GIGACHAT_CA_BUNDLE", p.get("caBundle"))):
            if v:
                env[k] = v
    return {k: v for k, v in env.items() if v != ""}


def pin(provider_id: str | None = None, model: str | None = None) -> tuple[str, str]:
    """Закрепить пару на время работы процесса (прогоны оценки). Без аргументов — текущая активная."""
    global _pinned
    with _lock:
        data = _load()
        if provider_id is None:
            a = data.get("active")
            if not a:
                raise ValueError("Не выбрана модель: откройте стенд и выберите провайдера и модель")
            provider_id, model = a["providerId"], a["model"]
        p = _find(data, provider_id)
        model = model or (p["models"][0] if p["models"] else "")
        if model not in p["models"]:
            raise ValueError(f"Модели «{model}» нет у провайдера «{p['name']}»")
        _pinned = (provider_id, model)
        return _pinned


def active() -> tuple[dict | None, str | None]:
    with _lock:
        data = _load()
        a = {"providerId": _pinned[0], "model": _pinned[1]} if _pinned else data.get("active")
        if not a:
            return None, None
        try:
            return _find(data, a["providerId"]), a["model"]
        except KeyError:
            return None, None


def _reset_clients() -> None:
    from pipeline.pipeline3_retrieve import (gemini_client, gigachat_client, local_client, qwen_client,  # noqa: WPS433
                                             yandex_client)
    for m in (yandex_client, qwen_client, local_client, gemini_client, gigachat_client):
        m._client = None
    gigachat_client._token = None


def apply_active() -> None:
    """Выставляет окружение под выбранную пару. Вызывается перед каждым обращением к модели:
    retriever при импорте перечитывает .env и перетирает переменные, поэтому одного раза мало."""
    global _applied_sig
    if FAKE_LLM:
        return
    with _lock:
        p, model = active()
        if not p:
            return  # в интерфейсе ничего не выбрано — работает прежняя схема из .env
        env = env_for(p, model)
        # уже выставлено — не трогаем: иначе вызов в соседнем потоке на миг увидит модель из .env вместо выбранной
        if any(os.environ.get(k) != env.get(k) for k in {*MANAGED_ENV, *env}):
            for k in MANAGED_ENV:
                os.environ.pop(k, None)
            os.environ.update(env)
        sig = json.dumps(env, sort_keys=True)
        if sig != _applied_sig:
            _reset_clients()
            _applied_sig = sig


def active_info() -> dict | None:
    p, model = active()
    if not p:
        return None
    return {"providerId": p["id"], "providerName": p["name"], "kind": p["kind"], "cloud": bool(p.get("cloud")), "model": model}


# ---------- проверка ----------

def test(provider_id: str, model: str | None = None, timeout: int = 60) -> dict:
    """Отдельный процесс с окружением проверяемого провайдера: не трогает рабочую конфигурацию,
    а зависший сервер или неверный адрес обрывается по таймауту."""
    with _lock:
        data = _load()
        p = _find(data, provider_id)
    model = (model or (p["models"][0] if p["models"] else "")).strip()
    if not model:
        return {"ok": False, "error": "У провайдера нет моделей"}
    if FAKE_LLM:
        return {"ok": True, "ms": 1, "text": "ок (заглушка)", "model": model}
    env = {k: v for k, v in os.environ.items() if k not in MANAGED_ENV}
    env.update(env_for(p, model))
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        r = subprocess.run([sys.executable, "-m", "backend.probe"], cwd=str(ROOT_DIR), env=env, capture_output=True,
                           text=True, encoding="utf-8", timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"Нет ответа за {timeout} с: проверьте адрес и доступность сервера", "model": model}
    last = (r.stdout.strip().splitlines() or [""])[-1]
    try:
        res = json.loads(last)
    except json.JSONDecodeError:
        tail = (r.stderr.strip().splitlines() or ["пустой ответ"])[-1]
        return {"ok": False, "error": _mask(tail, p), "model": model}
    res["model"] = model
    if res.get("error"):
        res["error"] = _mask(res["error"], p)
    return res


def _mask(text: str, p: dict) -> str:
    key = p.get("apiKey") or ""
    return (text.replace(key, "***") if key else text)[:400]

