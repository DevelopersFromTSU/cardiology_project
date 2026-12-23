"""LLM-судья для того, что нельзя проверить кодом: приписанные факты, верность тезиса цитате, пункты чек-листа.

Судья видит анкету и черновик, поэтому облачная модель — только с --allow-cloud. Эталоны (чек-листы) уходят
только судье; в промпты конвейера они не попадают. Ответы запоминаются в eval/runs/_judge.json (ключ — хеш запроса)."""
import hashlib
import json
from pathlib import Path

from backend import llm

CACHE = Path(__file__).resolve().parent / "runs" / "_judge.json"
RULES = ('Ты проверяешь работу другой программы. Отвечай только по приведённому тексту, без медицинских догадок. '
         'Верни строго один JSON-объект: {"items": [{"n": номер, "v": "ответ", "why": "до 12 слов"}]} — по одному элементу на каждый номер.')
FACTS = RULES + """
Дана АНКЕТА пациента и пронумерованные ФАКТЫ, которые программа из неё извлекла. Для каждого факта ответь:
"ok" — факт следует из анкеты (пересказ медицинскими словами допустим; «данных нет» о том, чего в анкете нет, — тоже ok);
"extra" — этого в анкете нет, факт приписан;
"negation" — перепутано отрицание: пациент ответил «нет», а записано «есть», или наоборот;
"wrong" — искажено: другое число, срок, препарат, сторона, обстоятельства."""
FAITH = RULES + """
Даны пронумерованные ТЕЗИСЫ черновика, у каждого — цитаты из клинических рекомендаций. Подтверждают ли цитаты тезис?
"yes" — всё, что в тезисе взято из рекомендаций, прямо сказано в цитатах (данные самого пациента цитатой подтверждать не нужно);
"part" — подтверждена только часть;
"no" — цитата о другом или говорит иначе."""
ITEMS = RULES + """
Дан ЧЕРНОВИК записи врача и пронумерованные ПУНКТЫ. Для каждого пункта ответь, выполнен ли он по смыслу, даже если слова другие:
"yes" — выполнен; "no" — не выполнен; "unsure" — нельзя сказать однозначно."""


def _cache() -> dict:
    return json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}


def ask(system: str, prompt: str, n: int, allowed: tuple[str, ...], tag: str) -> list[dict | None]:
    """Ответы судьи по номерам 1…n; None — судья номер пропустил или ответил не из списка."""
    key = hashlib.sha1("\0".join((tag, system, prompt)).encode("utf-8")).hexdigest()
    cache = _cache()
    if key not in cache:
        for t in (0.0, 0.2):
            try:
                items = llm.parse_json_object(llm.generate(prompt, system, temperature=t)["text"]).get("items")
                cache[key] = [{"n": int(x["n"]), "v": str(x["v"]), "why": str(x.get("why", ""))} for x in items]
                break
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
        else:
            return [None] * n
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE.with_suffix(".tmp")
        tmp.write_text(json.dumps({**_cache(), key: cache[key]}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(CACHE)
    by = {x["n"]: x for x in cache[key] if x["v"] in allowed}
    return [by.get(i) for i in range(1, n + 1)]


def facts(anketa: str, lines: list[str], tag: str) -> list[dict | None]:
    body = "\n".join(f"{i}. {x}" for i, x in enumerate(lines, 1))
    return ask(FACTS, f"АНКЕТА:\n{anketa}\n\nФАКТЫ:\n{body}", len(lines), ("ok", "extra", "negation", "wrong"), tag)


def faith(statements: list[dict], tag: str) -> list[dict | None]:
    body = "\n\n".join(f"{i}. ТЕЗИС: {s['text']}\n" + "\n".join(f"ЦИТАТА: «{c['quote']}»" for c in s["citations"])
                       for i, s in enumerate(statements, 1))
    return ask(FAITH, body, len(statements), ("yes", "part", "no"), tag)


def items(draft: str, checks: list[dict], tag: str) -> list[dict | None]:
    body = "\n".join(f"{i}. {c['desc']}" for i, c in enumerate(checks, 1))
    return ask(ITEMS, f"ЧЕРНОВИК:\n{draft}\n\nПУНКТЫ:\n{body}", len(checks), ("yes", "no", "unsure"), tag)
