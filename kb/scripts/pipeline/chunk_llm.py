"""Деление текста раздела на смысловые чанки моделью: модель возвращает только границы групп, текст вырезает код.

llm_chunks(text, split_units, cache) -> список кусков текста или None (тогда вызывающий делит правилами).
Проверка: группы идут подряд, без пропусков и перекрытий, весь текст сохранён дословно."""
import hashlib, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

WINDOW = 90          # единиц в одном запросе (длинный раздел идёт окнами)
MAX_CHARS = 1800     # группа длиннее этого делится дальше правилами

PROMPT = """Ниже текст раздела клинических рекомендаций, разбитый на пронумерованные единицы (строки списков и предложения).
Сгруппируй подряд идущие единицы в смысловые чанки для поиска по тексту: одна тема, один законченный пункт.
Правила: пункт рекомендации вместе с уровнем доказательности («ЕОК/ЕОАГ …», «УУР …, УДД …») и его пояснением держи в одном чанке; не отрывай продолжение фразы от её начала; соседние короткие пункты одной темы объединяй; размер чанка обычно 300-1200 знаков, больше {mx} не делай.
Ничего не переписывай и не пропускай: каждая единица входит ровно в одну группу, группы идут по порядку.
Ответь только JSON: {{"groups": [[первая, последняя], ...]}}, например {{"groups": [[1, 3], [4, 4], [5, 9]]}}.

Единицы:
{units}"""


def _valid(groups, n):
    if not groups or groups[0][0] != 1 or groups[-1][1] != n:
        return False
    return all(a <= b for a, b in groups) and all(groups[i][1] + 1 == groups[i + 1][0] for i in range(len(groups) - 1))


def llm_chunks(text, split_units, cache=None, ask=None):
    units = split_units(text)
    if len(units) < 4:
        return None
    key = hashlib.sha1(text.encode("utf-8")).hexdigest()
    if cache is not None and key in cache:
        groups_all = cache[key]
    else:
        if ask is None:
            from gemini import ask
        groups_all = []
        for w0 in range(0, len(units), WINDOW):
            part = units[w0:w0 + WINDOW]
            body = "\n".join(f"[{i}] {u}" for i, u in enumerate(part, 1))
            try:
                raw = ask(PROMPT.format(mx=MAX_CHARS, units=body), max_tokens=3000, json_mode=True)
                groups = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))["groups"]
                groups = [[int(a), int(b)] for a, b in groups]
            except Exception:
                return None
            if not _valid(groups, len(part)):
                return None
            groups_all += [[a + w0, b + w0] for a, b in groups]
        if cache is not None:
            cache[key] = groups_all
    return ["\n".join(units[a - 1:b]) for a, b in groups_all]
