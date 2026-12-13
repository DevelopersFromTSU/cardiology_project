"""
Клиент GigaChat (Сбер). Авторизация по OAuth: ключ авторизации → токен на ~30 минут, затем обычный
OpenAI-совместимый чат на https://gigachat.devices.sberbank.ru/api/v1.

Настройки (в стенде задаются в интерфейсе, иначе — из .env):
    GIGACHAT_CREDENTIALS  — «Ключ авторизации» из личного кабинета (строка в Base64)
    GIGACHAT_SCOPE        — GIGACHAT_API_PERS (физлица, по умолчанию), GIGACHAT_API_B2B или GIGACHAT_API_CORP
    GIGACHAT_MODEL        — например GigaChat-2-Pro
    GIGACHAT_BASE_URL     — по умолчанию https://gigachat.devices.sberbank.ru/api/v1
    GIGACHAT_OAUTH_URL    — по умолчанию https://ngw.devices.sberbank.ru:9443/api/v2/oauth
    GIGACHAT_CA_BUNDLE    — путь к сертификату Минцифры (русский корневой), если системное хранилище его не знает
    GIGACHAT_VERIFY_SSL   — false отключает проверку сертификата (только для отладки)
"""
import os
import threading
import time
import uuid

import httpx
from openai import OpenAI

try:
    from . import openai_compat as oc
except ImportError:
    import openai_compat as oc

DEFAULT_BASE_URL = "https://gigachat.devices.sberbank.ru/api/v1"
DEFAULT_OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
DEFAULT_SCOPE = "GIGACHAT_API_PERS"

_client = None
_token: dict | None = None  # {"value", "expires": секунды epoch, "client"}
_lock = threading.Lock()


def model_name() -> str:
    m = (os.getenv("GIGACHAT_MODEL") or "").strip()
    if not m:
        raise ValueError("Не задана модель GigaChat")
    return m


def _verify():
    if (os.getenv("GIGACHAT_VERIFY_SSL") or "true").strip().lower() in ("0", "false", "no", "off"):
        return False
    return (os.getenv("GIGACHAT_CA_BUNDLE") or "").strip() or True


def _fetch_token() -> dict:
    creds = (os.getenv("GIGACHAT_CREDENTIALS") or "").strip()
    if not creds:
        raise ValueError("Не задан ключ авторизации GigaChat (GIGACHAT_CREDENTIALS)")
    r = httpx.post(
        (os.getenv("GIGACHAT_OAUTH_URL") or DEFAULT_OAUTH_URL).strip(),
        headers={"Authorization": f"Basic {creds}", "RqUID": str(uuid.uuid4()),
                 "Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
        data={"scope": (os.getenv("GIGACHAT_SCOPE") or DEFAULT_SCOPE).strip()},
        verify=_verify(), timeout=30,
    )
    if r.status_code != 200:
        raise RuntimeError(f"GigaChat OAuth: HTTP {r.status_code} {r.text[:200]}")
    j = r.json()
    expires_ms = j.get("expires_at") or 0
    return {"value": j["access_token"], "expires": expires_ms / 1000 if expires_ms else time.time() + 25 * 60}


def get_gigachat_client() -> OpenAI:
    """Клиент с живым токеном; при истечении (запас 60 с) получаем новый."""
    global _client, _token
    with _lock:
        if _token is None or _token["expires"] - time.time() < 60 or _client is None:
            _token = _fetch_token()
            _client = OpenAI(api_key=_token["value"], timeout=120, max_retries=1,
                             base_url=(os.getenv("GIGACHAT_BASE_URL") or DEFAULT_BASE_URL).strip(),
                             http_client=httpx.Client(verify=_verify(), timeout=120))
        return _client


def gigachat_generate(prompt: str, system: str | None = None, temperature: float | None = None,
                      model: str | None = None, **_ignored):
    return oc.generate(get_gigachat_client(), model or model_name(), prompt, system, temperature)


def gigachat_stream(prompt: str, system: str | None = None, temperature: float | None = None,
                    model: str | None = None, **_ignored):
    return oc.stream(get_gigachat_client(), model or model_name(), prompt, system, temperature)
